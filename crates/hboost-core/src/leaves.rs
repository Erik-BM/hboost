//! The values of the leaves of a finished tree, and their lines.

use crate::booster::Model;
use crate::grower::{split_inputs, Column, Grown, Line, Reach, Table};
use crate::objective::towards_zero;
use crate::targets::Targets;
use rayon::prelude::*;

/// The values of a leaf, and its line with slopes.
pub(crate) type LeafFit = (Vec<f32>, Option<(Line, Vec<f32>)>);

/// Rows that a line needs.
const MIN_LINE_ROWS: usize = 5;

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
    /// Fits one output after the other. A quantile has to; otherwise adding up all of them row by row
    /// gives the same sums sooner, if there are several.
    by_output: bool,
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
            by_output: targets.dims == 1 || objective.quantile(0).is_some(),
            l1: objective.l1_penalty(model.params.lambda_l1),
        }
    }

    /// What output `d` of row `r` still lacks, and its weight.
    #[inline]
    fn point(&self, r: usize, d: usize) -> (f32, f32) {
        let targets = self.targets;
        if !self.class_steps.is_empty() {
            return self.class_steps[r * targets.dims + d];
        }
        let (nq, width) = (targets.nq, self.model.row_outputs());
        let (t, o) = targets.outputs[self.stage][d];
        let y = targets.train.y[r * (width / nq) + t];
        let w = targets.weight(self.stage, self.bag, r, d / nq);
        (y - self.pred[r * width + o], w)
    }

    fn shrink(&self, h: f64) -> f64 {
        if h > 0.0 {
            h / (h + self.model.params.lambda_l2)
        } else {
            0.0
        }
    }

    /// The constant of every output that fits `rows` best, once the leaf is tilted by the slopes
    /// that go with how far each row is along the line.
    fn levels(&self, rows: &[u32], tilt: Option<(&[f32], &[f32])>) -> Vec<f32> {
        let (objective, dims) = (&self.model.params.objective, self.targets.dims);
        if self.by_output {
            let level = |d: usize| {
                let point = |(i, &r): (usize, &u32)| {
                    let (v, w) = self.point(r as usize, d);
                    (
                        v - tilt.map_or(0.0, |(along, slopes)| slopes[d] * along[i]),
                        w,
                    )
                };
                let points = rows.iter().enumerate().map(point);
                let mut points: Vec<(f32, f32)> = points.filter(|p| !p.0.is_nan()).collect();
                let (v, h) = objective.leaf_value(d, &mut points, self.l1);
                (v * self.shrink(h)) as f32
            };
            return (0..dims).map(level).collect();
        }
        let bound = objective.bound();
        let (mut sums, mut totals) = (vec![0.0; dims], vec![0.0; dims]);
        self.each_row(rows.iter().copied(), |i, lacks, weights| {
            if let Some((along, slopes)) = tilt {
                (0..dims).for_each(|d| lacks[d] -= slopes[d] * along[i]);
            }
            for d in 0..dims {
                sums[d] += lacks[d].clamp(-bound, bound) as f64 * weights[d] as f64;
                totals[d] += weights[d] as f64;
            }
        });
        let level = |(sum, total): (f64, f64)| {
            if total <= 0.0 {
                return 0.0;
            }
            let v = sum / total;
            let v = match self.l1 > 0.0 {
                true => towards_zero(v, self.l1 / total),
                false => v,
            };
            (v * self.shrink(total)) as f32
        };
        sums.into_iter().zip(totals).map(level).collect()
    }

    /// The slope of every output over the rows and inputs in `z`, around `values`, and its gain.
    fn slopes(&self, z: &[(u32, f32)], values: &[f32]) -> Vec<(f64, f64)> {
        let (objective, dims) = (&self.model.params.objective, self.targets.dims);
        if self.by_output {
            let slope = |d: usize| {
                let point = |&(r, z): &(u32, f32)| {
                    let (v, w) = self.point(r as usize, d);
                    (v - values[d], z, w)
                };
                let points: Vec<_> = z.iter().map(point).filter(|p| !p.0.is_nan()).collect();
                let (b, gain, h) = objective.slope(d, &points);
                (b * self.shrink(h), gain)
            };
            return (0..dims).map(slope).collect();
        }
        // Lines and residuals are centred, so an offset that the rows share does not tilt the line.
        let (bound, rows) = (objective.bound(), || z.iter().map(|z| z.0));
        let zeros = || vec![0.0; dims];
        let (mut totals, mut levels, mut middles) = (zeros(), zeros(), zeros());
        self.each_row(rows(), |i, lacks, weights| {
            for d in 0..dims {
                let (v, w) = (lacks[d] - values[d], weights[d] as f64);
                totals[d] += w;
                levels[d] += v.clamp(-bound, bound) as f64 * w;
                middles[d] += z[i].1 as f64 * w;
            }
        });
        let mean = |sums: &[f64]| -> Vec<f32> {
            let of = sums.iter().zip(&totals);
            of.map(|(sum, total)| (sum / total) as f32).collect()
        };
        let (levels, middles) = (mean(&levels), mean(&middles));
        let (mut pulls, mut squares) = (zeros(), zeros());
        self.each_row(rows(), |i, lacks, weights| {
            for d in 0..dims {
                let v = lacks[d] - values[d] - levels[d];
                let (z, w) = (z[i].1 - middles[d], weights[d]);
                pulls[d] -= (w * z * (0.0 - v).clamp(-bound, bound)) as f64;
                squares[d] += (w * z * z) as f64;
            }
        });
        let slope = |d: usize| match totals[d] > 0.0 && squares[d] > 0.0 {
            true => {
                let b = pulls[d] / squares[d];
                (b * self.shrink(totals[d]), b * pulls[d])
            }
            false => (0.0, 0.0),
        };
        (0..dims).map(slope).collect()
    }

    /// Calls `add` for every row with its place, what every output still lacks there and the weights
    /// of the outputs, 0 where the target is missing. Adding up all outputs of a row before the next
    /// one reads the memory in order, which one output after the other does not.
    #[inline]
    fn each_row(
        &self,
        rows: impl Iterator<Item = u32>,
        mut add: impl FnMut(usize, &mut [f32], &mut [f32]),
    ) {
        let dims = self.targets.dims;
        let (mut lacks, mut weights) = (vec![0.0; dims], vec![0.0; dims]);
        for (i, r) in rows.enumerate() {
            self.read_row(r as usize, &mut lacks, &mut weights);
            for (v, w) in lacks.iter_mut().zip(&mut weights) {
                (*v, *w) = if v.is_nan() { (0.0, 0.0) } else { (*v, *w) };
            }
            add(i, &mut lacks, &mut weights);
        }
    }

    /// `point` for all outputs of row `r`.
    #[inline]
    fn read_row(&self, r: usize, lacks: &mut [f32], weights: &mut [f32]) {
        let (targets, dims) = (self.targets, lacks.len());
        let outputs = &targets.outputs[self.stage];
        // Without classes or quantiles, every output has a target of its own. Those of a chain are not
        // next to each other.
        let together = outputs[dims - 1].0 - outputs[0].0 == dims - 1;
        if !self.class_steps.is_empty() || !together {
            for (d, (v, w)) in lacks.iter_mut().zip(weights).enumerate() {
                (*v, *w) = self.point(r, d);
            }
            return;
        }
        let from = r * self.model.row_outputs() + outputs[0].0;
        let (y, pred) = (&targets.train.y[from..][..dims], &self.pred[from..][..dims]);
        for (v, (y, p)) in lacks.iter_mut().zip(y.iter().zip(pred)) {
            *v = y - p;
        }
        match &targets.weights {
            Some(given) => weights.copy_from_slice(&given[from..][..dims]),
            None => weights.fill(1.0),
        }
        if !self.bag.is_empty() {
            let bag = self.bag[r / targets.steps];
            weights.iter_mut().for_each(|w| *w *= bag);
        }
    }

    /// The line of a leaf in `input`, given the values of its rows, before a slope is fitted. In
    /// an outermost bin it may leave the training range, by as much as that reaches into the bin.
    /// With `edge` the line only covers the outermost bin on that side.
    fn place_line(&self, input: Reach, edge: Option<bool>, values: &[f32]) -> Option<Line> {
        let mut line = Line {
            col: input.col,
            from: f32::MIN,
            above: true,
            range: (f32::MIN, f32::MAX),
            middle: 0.0,
        };
        if let Some(above) = edge {
            line.above = above;
            line.from = self.model.outermost(input.col, above)?;
        }
        let covered = || values.iter().copied().filter(|&v| line.applies(v));
        let n = covered().count();
        if n < MIN_LINE_ROWS {
            return None;
        }
        // The line reaches the most extreme rows that are not trimmed.
        let (low, high) = match (n as f64 * self.model.params.line_trim) as usize {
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
        let beyond = |v: f32, above: bool, open: bool| {
            let from = self.model.outermost(input.col, above);
            let from = from.filter(|&e| self.model.params.extrapolate && open && (v > e) == above);
            from.map_or(v, |e| v + (v - e))
        };
        line.range = (
            beyond(low, false, input.open_below),
            beyond(high, true, input.open_above),
        );
        Some(line)
    }

    /// The line in `input` for a leaf with these rows and constants: its gain, itself and its
    /// slopes, if it gains anything.
    fn line(
        &self,
        rows: &[u32],
        constants: &[f32],
        input: Reach,
        edge: Option<bool>,
    ) -> Option<(f64, Line, Vec<f32>)> {
        let targets = self.targets;
        let values = self.table.values(input.col, rows);
        let mut line = self.place_line(input, edge, &values)?;
        let z: Vec<(u32, f32)> = rows
            .iter()
            .copied()
            .zip(values)
            .filter(|&(_, v)| line.applies(v))
            .map(|(r, v)| (r, v.max(line.range.0).min(line.range.1)))
            .collect();
        let (mut sum, mut total) = (0.0, 0.0);
        for &(r, v) in &z {
            let r = r as usize;
            let given = targets
                .train
                .weight
                .map_or(1.0, |w| targets.row_weight(w, r, self.stage));
            let w = match self.bag.is_empty() {
                true => given as f64,
                false => (given * self.bag[r / targets.steps]) as f64,
            };
            sum += w * v as f64;
            total += w;
        }
        line.middle = (sum / total) as f32;
        let sign = self.model.sign(input.col) as f64;
        // The rest of the leaf stays constant, so a line that starts at the bin's edge must not
        // step back there.
        match edge {
            Some(true) if sign != 0.0 => line.range.0 = line.middle,
            Some(false) if sign != 0.0 => line.range.1 = line.middle,
            _ => {}
        }
        let allowed = |(b, gain)| match sign * b < 0.0 {
            true => (0.0, 0.0),
            false => (b, gain),
        };
        let fitted: Vec<(f64, f64)> = (self.slopes(&z, constants).into_iter())
            .map(allowed)
            .collect();
        let gain: f64 = fitted.iter().map(|f| f.1).sum();
        let slopes: Vec<f32> = fitted.iter().map(|f| f.0 as f32).collect();
        (gain > 0.0).then_some((gain, line, slopes))
    }

    /// The values of the leaf with `rows`, which was split on `inputs`, and its best line.
    fn fit(&self, rows: &[u32], inputs: Vec<Reach>) -> LeafFit {
        let linear = self.model.params.linear_leaves;
        let mut values = self.levels(rows, None);
        // Every input once, or each of its open ends.
        let ends = |i: Reach| match linear {
            true => vec![(i, None)],
            false => [(false, i.open_below), (true, i.open_above)]
                .into_iter()
                .filter(|end| end.1)
                .map(|end| (i, Some(end.0)))
                .collect(),
        };
        let best = inputs
            .into_iter()
            .filter(|i| !matches!(i.col, Column::Step | Column::Forecast { .. }))
            .flat_map(ends)
            .filter_map(|(input, edge)| self.line(rows, &values, input, edge))
            .reduce(|a, b| if b.0 > a.0 { b } else { a });
        // A median or quantile moves once the leaf is tilted.
        if let (true, Some((_, line, slopes))) = (linear, &best) {
            let mut along = self.table.values(line.col, rows);
            (along.iter_mut()).for_each(|v| *v = line.along(*v).unwrap_or(0.0));
            values = self.levels(rows, Some((&along, slopes)));
        }
        (values, best.map(|(_, line, slopes)| (line, slopes)))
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
