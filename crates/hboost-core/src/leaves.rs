//! The values of the leaves of a finished tree, and their lines.

use crate::booster::Model;
use crate::grower::{split_inputs, Column, Grown, Line, Reach, Table};
use crate::targets::Targets;
use rayon::prelude::*;

/// The values of a leaf, and its line with slopes.
pub(crate) type LeafFit = (Vec<f32>, Option<(Line, Vec<f32>)>);

/// Rows that a line needs.
pub(crate) const MIN_LINE_ROWS: usize = 5;

/// Outputs of a leaf that are fitted together.
const LANES: usize = 8;

/// What some outputs of a row still lack, and their weights.
type Lack<const L: usize> = ([f32; L], [f32; L]);

/// A line without its slopes, and how far along it every row of the leaf is, NaN if it does not apply.
struct Placed {
    line: Line,
    z: Vec<f32>,
}

/// The line that gains the most, if any gains something.
pub(crate) fn best_line(gains: impl Iterator<Item = f64>) -> Option<usize> {
    let gains = gains.enumerate().filter(|(_, gain)| *gain > 0.0);
    let best = gains.reduce(|a, b| if b.1 > a.1 { b } else { a });
    best.map(|(line, _)| line)
}

/// How many parts of the work on a leaf stay together in one thread: all of them if it is small.
fn alone(n_rows: usize) -> usize {
    match n_rows < 4096 {
        true => usize::MAX,
        false => 1,
    }
}

/// What the CPU and the GPU share.
impl Model {
    /// The inputs that a leaf split on `inputs` may follow a line in: every one of them once, or
    /// each of its open ends, with whether that is the upper one.
    pub(crate) fn line_inputs(&self, inputs: Vec<Reach>) -> Vec<(Reach, Option<bool>)> {
        let linear = self.params.linear_leaves;
        let ends = |i: Reach| match linear {
            true => vec![(i, None)],
            false => [(false, i.open_below), (true, i.open_above)]
                .into_iter()
                .filter(|end| end.1)
                .map(|end| (i, Some(end.0)))
                .collect(),
        };
        inputs
            .into_iter()
            .filter(|i| !matches!(i.col, Column::Step | Column::Forecast { .. }))
            .flat_map(ends)
            .collect()
    }

    /// A line in `input` without its range. With `edge` it only covers the outermost bin on that side.
    pub(crate) fn open_line(&self, input: Reach, edge: Option<bool>) -> Option<Line> {
        let mut line = Line {
            col: input.col,
            from: f32::MIN,
            above: true,
            range: (f32::MIN, f32::MAX),
            middle: 0.0,
        };
        if let Some(above) = edge {
            line.above = above;
            line.from = self.outermost(input.col, above)?;
        }
        Some(line)
    }

    /// How many of the `n` rows that a line covers it stays flat for at either end.
    pub(crate) fn trimmed(&self, n: usize) -> usize {
        (n as f64 * self.params.line_trim) as usize
    }

    /// Makes a line in `input` reach from the value `low` to `high`. In an outermost bin it may leave
    /// that range, by as much as that reaches into the bin.
    pub(crate) fn stretch(&self, line: &mut Line, input: Reach, low: f32, high: f32) {
        let beyond = |v: f32, above: bool, open: bool| {
            let from = self.outermost(input.col, above);
            let from = from.filter(|&e| self.params.extrapolate && open && (v > e) == above);
            from.map_or(v, |e| v + (v - e))
        };
        line.range = (
            beyond(low, false, input.open_below),
            beyond(high, true, input.open_above),
        );
    }

    /// Makes a line cross the leaf's constant value at `middle`.
    pub(crate) fn center(&self, line: &mut Line, edge: Option<bool>, middle: f32) {
        line.middle = middle;
        // The rest of the leaf stays constant, so a line that starts at the bin's edge must not
        // step back there.
        let sign = self.sign(line.col);
        match edge {
            Some(true) if sign != 0 => line.range.0 = line.middle,
            Some(false) if sign != 0 => line.range.1 = line.middle,
            _ => {}
        }
    }

    /// The line of a leaf in `input`, given the values of its rows, before a slope is fitted.
    fn place_line(&self, input: Reach, edge: Option<bool>, values: &[f32]) -> Option<Line> {
        let mut line = self.open_line(input, edge)?;
        let covered = || values.iter().copied().filter(|&v| line.applies(v));
        let n = covered().count();
        if n < MIN_LINE_ROWS {
            return None;
        }
        // The line reaches the most extreme rows that are not trimmed.
        let (low, high) = match self.trimmed(n) {
            0 => (
                covered().fold(f32::MAX, f32::min),
                covered().fold(f32::MIN, f32::max),
            ),
            trimmed => {
                let mut covered: Vec<f32> = covered().collect();
                let mut nth = |i| *covered.select_nth_unstable_by(i, f32::total_cmp).1;
                (nth(trimmed), nth(n - 1 - trimmed))
            }
        };
        self.stretch(&mut line, input, low, high);
        Some(line)
    }

    /// How much of a leaf's best constant is left by `lambda_l2`, given the weight of its rows.
    pub(crate) fn shrink(&self, h: f64) -> f64 {
        if h > 0.0 {
            h / (h + self.params.lambda_l2)
        } else {
            0.0
        }
    }

    /// The slope that a leaf gets along `col` and its gain, given the best slope, the loss that it
    /// removes and the weight of the rows.
    pub(crate) fn settle(&self, col: Column, (slope, gain, h): (f64, f64, f64)) -> (f64, f64) {
        let slope = slope * self.shrink(h);
        match self.sign(col) as f64 * slope < 0.0 {
            true => (0.0, 0.0),
            false => (slope, gain),
        }
    }
}

/// Fits the values and lines of the leaves of one tree.
pub(crate) struct LeafFitter<'a> {
    model: &'a Model,
    table: &'a Table,
    targets: &'a Targets<'a>,
    stage: usize,
    bag: &'a [f32],
    pred: &'a [f32],
    /// For classes, what `point` returns for every row and output.
    class_steps: Vec<(f32, f32)>,
    l1: f64,
}

impl<'a> LeafFitter<'a> {
    pub fn new(
        model: &'a Model,
        table: &'a Table,
        targets: &'a Targets<'a>,
        stage: usize,
        bag: &'a [f32],
        pred: &'a [f32],
    ) -> Self {
        let objective = &model.params.objective;
        let nq = targets.nq;
        let mut class_steps = vec![];
        if objective.is_classes() {
            // A Newton step: the loss is close to a squared error with the second derivative as
            // weight.
            let step = |r: usize, t: usize, terms: &mut [(f32, f32)]| {
                let y = targets.train.y[targets.y_at(r, stage, t)];
                if y.is_nan() {
                    return terms.fill((f32::NAN, 0.0));
                }
                let scores = &pred[targets.pred_at(r, stage, t)..][..nq];
                objective.class_terms(scores, y, terms);
                let w = targets.weight(stage, bag, r, t);
                terms.iter_mut().for_each(|t| *t = (-t.0 / t.1, w * t.1));
            };
            class_steps = vec![(0.0, 0.0); table.n_rows() * targets.dims];
            let y_dims = targets.y_dims();
            class_steps
                .par_chunks_mut(nq)
                .with_min_len(256)
                .enumerate()
                .for_each(|(i, terms)| step(i / y_dims, i % y_dims, terms));
        }
        Self {
            model,
            table,
            targets,
            stage,
            bag,
            pred,
            class_steps,
            l1: objective.l1_penalty(model.params.lambda_l1),
        }
    }

    /// What the outputs from `first` on still lack in every row, and their weights. After the last
    /// output there are zeros. A missing target is NaN for quantiles, and otherwise has no weight.
    fn gather<const L: usize>(&self, rows: &[u32], first: usize) -> Vec<Lack<L>> {
        let targets = self.targets;
        let quantiles = self.is_quantile();
        let blank = |(v, w): (f32, f32)| match v.is_nan() && !quantiles {
            true => (0.0, 0.0),
            false => (v, w),
        };
        let mut out = vec![([0.0; L], [0.0; L]); rows.len()];
        if !self.class_steps.is_empty() {
            for (&r, (lack, weight)) in rows.iter().zip(&mut out) {
                let steps = &self.class_steps[r as usize * targets.dims..][..targets.dims];
                for (l, &step) in steps[first..].iter().take(L).enumerate() {
                    (lack[l], weight[l]) = blank(step);
                }
            }
            return out;
        }
        let outputs = &targets.outputs[self.stage][first..];
        let outputs = &outputs[..outputs.len().min(L)];
        let width = self.model.row_outputs();
        let y_width = width / targets.nq;
        for (&r, (lack, weight)) in rows.iter().zip(&mut out) {
            let r = r as usize;
            let y = &targets.train.y[r * y_width..][..y_width];
            let pred = &self.pred[r * width..][..width];
            let given = targets.weights.as_ref().map(|w| &w[r * y_width..]);
            let bag = (!self.bag.is_empty()).then(|| self.bag[r / targets.steps]);
            for (l, &(t, o)) in outputs.iter().enumerate() {
                let w = given.map_or(1.0, |w| w[t]) * bag.unwrap_or(1.0);
                (lack[l], weight[l]) = blank((y[t] - pred[o], w));
            }
        }
        out
    }

    fn is_quantile(&self) -> bool {
        self.model.params.objective.quantile(0).is_some()
    }

    /// The constants of the outputs from `first` on that fit these residuals best.
    fn levels<const L: usize>(
        &self,
        first: usize,
        points: impl Iterator<Item = Lack<L>> + Clone,
    ) -> [f32; L] {
        let objective = &self.model.params.objective;
        let best = match self.is_quantile() {
            true => std::array::from_fn(|l| {
                let of_output = points.clone().map(|(v, w)| (v[l], w[l]));
                let mut res: Vec<(f32, f32)> = of_output.filter(|p| !p.0.is_nan()).collect();
                objective.leaf_value(first + l, &mut res, self.l1)
            }),
            false => objective.leaf_values(points, self.l1),
        };
        best.map(|(v, h)| (v * self.model.shrink(h)) as f32)
    }

    /// The slopes of the outputs from `first` on along a line, around `values`, and their gains.
    fn slopes<const L: usize>(
        &self,
        first: usize,
        lacks: &[Lack<L>],
        placed: &Placed,
        values: &[f32; L],
    ) -> [(f64, f64); L] {
        let objective = &self.model.params.objective;
        let points = lacks.iter().zip(&placed.z).filter(|p| !p.1.is_nan());
        let found = match self.is_quantile() {
            true => std::array::from_fn(|l| {
                let of_output = points
                    .clone()
                    .map(|((v, w), &z)| (v[l] - values[l], z, w[l]));
                let points: Vec<_> = of_output.filter(|p| !p.0.is_nan()).collect();
                objective.quantile_slope(first + l, &points)
            }),
            false => objective.slopes(
                points.map(|((v, w), &z)| (std::array::from_fn(|l| v[l] - values[l]), z, *w)),
            ),
        };
        found.map(|found| self.model.settle(placed.line.col, found))
    }

    /// A line in `input` for a leaf with these rows, before its slopes are fitted. `weights` are
    /// those of the rows, or empty if all are equal.
    fn place(
        &self,
        rows: &[u32],
        weights: &[f32],
        input: Reach,
        edge: Option<bool>,
    ) -> Option<Placed> {
        let mut z = self.table.values(input.col, rows);
        let mut line = self.model.place_line(input, edge, &z)?;
        let (mut sum, mut total) = (0.0, 0.0);
        for (i, z) in z.iter_mut().enumerate() {
            if !line.applies(*z) {
                *z = f32::NAN;
                continue;
            }
            *z = z.max(line.range.0).min(line.range.1);
            let w = weights.get(i).map_or(1.0, |&w| w as f64);
            sum += w * *z as f64;
            total += w;
        }
        self.model.center(&mut line, edge, (sum / total) as f32);
        Some(Placed { line, z })
    }

    /// The weights of whole rows in a line's middle; empty if all are equal.
    fn row_weights(&self, rows: &[u32]) -> Vec<f32> {
        let targets = self.targets;
        if targets.train.weight.is_none() && self.bag.is_empty() {
            return vec![];
        }
        let weight = |&r: &u32| {
            let r = r as usize;
            let given = targets.train.weight;
            let given = given.map_or(1.0, |w| targets.row_weight(w, r, self.stage));
            match self.bag.is_empty() {
                true => given,
                false => given * self.bag[r / targets.steps],
            }
        };
        rows.iter().map(weight).collect()
    }

    /// Runs `f` with the first output of every block of them, and puts what it returns for each
    /// output in a row. Large leaves take several threads.
    fn by_block<T: Send>(
        &self,
        n_rows: usize,
        one: impl Fn(usize) -> Vec<T> + Sync,
        several: impl Fn(usize) -> Vec<T> + Sync,
    ) -> Vec<T> {
        let dims = self.targets.dims;
        let block = |first: usize| {
            let mut out = match dims - first {
                1 => one(first),
                _ => several(first),
            };
            out.truncate(dims - first);
            out
        };
        let firsts = (0..dims.div_ceil(LANES)).into_par_iter().map(|b| b * LANES);
        let blocks: Vec<Vec<T>> = firsts.with_min_len(alone(n_rows)).map(block).collect();
        blocks.into_iter().flatten().collect()
    }

    /// The values of some outputs, and the slope and gain of each along every line.
    fn fit_block<const L: usize>(
        &self,
        rows: &[u32],
        placed: &[Placed],
        first: usize,
    ) -> Vec<(f32, Vec<(f64, f64)>)> {
        let lacks = self.gather::<L>(rows, first);
        let values = self.levels(first, lacks.iter().copied());
        let along = placed.par_iter().with_min_len(alone(rows.len()));
        let slopes: Vec<[(f64, f64); L]> = along
            .map(|placed| self.slopes(first, &lacks, placed, &values))
            .collect();
        let of_output = |l: usize| (values[l], slopes.iter().map(|s| s[l]).collect());
        (0..L).map(of_output).collect()
    }

    /// The values of some outputs once the leaf is tilted.
    fn fit_tilted<const L: usize>(
        &self,
        rows: &[u32],
        (line, slopes): (&Placed, &[f32]),
        first: usize,
    ) -> Vec<f32> {
        let lacks = self.gather::<L>(rows, first);
        let slopes: [f32; L] = std::array::from_fn(|l| *slopes.get(first + l).unwrap_or(&0.0));
        let tilted = lacks.iter().zip(&line.z).map(|(&(v, w), &z)| {
            let along = match z.is_nan() {
                true => 0.0,
                false => z - line.line.middle,
            };
            (std::array::from_fn(|l| v[l] - slopes[l] * along), w)
        });
        self.levels(first, tilted).to_vec()
    }

    /// The values of the leaf with `rows`, which was split on `inputs`, and its best line.
    fn fit(&self, rows: &[u32], inputs: Vec<Reach>) -> LeafFit {
        let linear = self.model.params.linear_leaves;
        let ends = self.model.line_inputs(inputs);
        let weights = match ends.is_empty() {
            true => vec![],
            false => self.row_weights(rows),
        };
        let mut placed: Vec<Placed> = ends
            .into_par_iter()
            .with_min_len(alone(rows.len()))
            .filter_map(|(input, edge)| self.place(rows, &weights, input, edge))
            .collect();
        let fitted = self.by_block(
            rows.len(),
            |first| self.fit_block::<1>(rows, &placed, first),
            |first| self.fit_block::<LANES>(rows, &placed, first),
        );
        let gain = |line: usize| fitted.iter().map(|f| f.1[line].1).sum::<f64>();
        let best = best_line((0..placed.len()).map(gain));
        let mut values: Vec<f32> = fitted.iter().map(|f| f.0).collect();
        let Some(best) = best else {
            return (values, None);
        };
        let slopes: Vec<f32> = fitted.iter().map(|f| f.1[best].0 as f32).collect();
        let best = placed.swap_remove(best);
        if linear {
            // A median or quantile moves once the leaf is tilted.
            values = self.by_block(
                rows.len(),
                |first| self.fit_tilted::<1>(rows, (&best, &slopes), first),
                |first| self.fit_tilted::<LANES>(rows, (&best, &slopes), first),
            );
        }
        (values, Some((best.line, slopes)))
    }

    pub fn fit_all(&self, grown: &Grown) -> Vec<LeafFit> {
        let params = &self.model.params;
        let inputs = match params.extrapolate || params.linear_leaves {
            true => split_inputs(&grown.nodes),
            false => vec![vec![]; grown.leaves.len()],
        };
        grown
            .leaves
            .par_iter()
            .zip(inputs)
            .map(|(rows, inputs)| self.fit(rows, inputs))
            .collect()
    }
}
