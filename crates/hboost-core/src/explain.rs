//! What every input contributes to a forecast: the exact Shapley values of the trees.
//!
//! An input that is left out is averaged: a tree then follows both branches of its splits, weighted by
//! the training rows that went each way. A leaf therefore counts by a product with one factor per
//! input on its path, which is what makes the values fast to compute.
//!
//! The forecast step is no input but part of the question, so it is always known. Otherwise an input
//! that only matters for some steps would share its credit there with the step, and get some for others.

use crate::data::Windows;
use crate::grower::{Column, Line, Node, Slot, Table, Tree};
use crate::params::Strategy;
use crate::{ensure, Model, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::ops::Range;

/// For every window, step, target and quantile or class, `base` and all `values` add up to `forecast`,
/// except for what `gap_sign` cuts off. Classes have scores instead of probabilities.
#[derive(Debug, Clone)]
pub struct Explanation {
    /// The forecast before the trees know any input but the step.
    pub base: Vec<f32>,
    /// One value per group of inputs, on an axis after those of `base`.
    pub values: Vec<f32>,
    pub forecast: Vec<f32>,
}

/// An input on the path to a leaf.
struct Input {
    group: usize,
    /// The share of the training rows that pass its splits.
    share: f64,
    /// Its splits, and whether the path goes left there.
    splits: Vec<(usize, bool)>,
}

struct Path {
    /// Without the step.
    inputs: Vec<Input>,
    /// The splits on the step.
    steps: Vec<(usize, bool)>,
    /// The line of the leaf and which of `inputs` it reads.
    line: Option<(usize, Slot, Line)>,
}

/// A tree prepared for explaining rows of one table.
struct Prepared<'a> {
    tree: &'a Tree,
    slots: Vec<Slot>,
    paths: Vec<Path>,
}

/// The weight of the training rows that reach `child`.
fn weight(tree: &Tree, nodes: &[f64], child: i32) -> f64 {
    match child {
        0.. => nodes[child as usize],
        _ => tree.weights[!child as usize] as f64,
    }
}

/// The weight at every node.
fn node_weights(tree: &Tree) -> Vec<f64> {
    let mut nodes = vec![0.0; tree.nodes.len()];
    // Parents precede children.
    for (i, node) in tree.nodes.iter().enumerate().rev() {
        nodes[i] = weight(tree, &nodes, node.left) + weight(tree, &nodes, node.right);
    }
    nodes
}

impl<'a> Prepared<'a> {
    fn new(tree: &'a Tree, table: &Table, groups: &HashMap<Column, usize>) -> Self {
        let mut paths: Vec<Path> = vec![];
        paths.resize_with(tree.nodes.len() + 1, || Path {
            inputs: vec![],
            steps: vec![],
            line: None,
        });
        if !tree.nodes.is_empty() {
            let weights = node_weights(tree);
            // The nodes above, and whether the path goes left there.
            let mut open = vec![(0, vec![])];
            while let Some((at, above)) = open.pop() {
                if at < 0 {
                    let step = |split: &(usize, bool)| tree.nodes[split.0].col == Column::Step;
                    let (steps, others): (Vec<_>, Vec<_>) = above.into_iter().partition(step);
                    let path = &mut paths[!at as usize];
                    path.inputs = inputs(tree, &weights, &others, groups);
                    path.steps = steps;
                    continue;
                }
                let node = &tree.nodes[at as usize];
                for (child, left) in [(node.left, true), (node.right, false)] {
                    let mut path: Vec<(usize, bool)> = above.clone();
                    path.push((at as usize, left));
                    open.push((child, path));
                }
            }
        }
        for (path, line) in paths.iter_mut().zip(&tree.lines) {
            path.line = line.map(|line| {
                let own = |i: &Input| tree.nodes[i.splits[0].0].col == line.col;
                let at = path.inputs.iter().position(own);
                let at = at.expect("a leaf was split on the input of its line");
                (at, table.slot(line.col), line)
            });
        }
        Self {
            tree,
            slots: tree.nodes.iter().map(|n| table.slot(n.col)).collect(),
            paths,
        }
    }

    /// Whether `row` goes the same way as the path at these splits.
    fn passes(&self, table: &Table, row: usize, splits: &[(usize, bool)]) -> bool {
        splits.iter().all(|&(node, to)| {
            let bin = table.bin(self.slots[node], row);
            self.tree.nodes[node].goes_left(bin) == to
        })
    }

    /// Adds what the tree forecasts for the step of `row` without knowing any input. Lines add nothing:
    /// they cross the constant of their leaf at the mean of its training rows.
    fn add_mean(&self, table: &Table, row: usize, out: &mut [f64]) {
        for (path, values) in self
            .paths
            .iter()
            .zip(self.tree.values.chunks_exact(out.len()))
        {
            if self.passes(table, row, &path.steps) {
                let share: f64 = path.inputs.iter().map(|i| i.share).product();
                (out.iter_mut().zip(values)).for_each(|(o, &v)| *o += share * v as f64);
            }
        }
    }

    /// Adds what every group contributes to this tree's `dims` outputs for `row`; `out` has the groups
    /// on its last axis.
    fn add(&self, table: &Table, row: usize, dims: usize, space: &mut Space, out: &mut [f64]) {
        let n_groups = out.len() / dims;
        let bins = self.tree.nodes.iter().zip(&self.slots);
        space.left.clear();
        (space.left).extend(bins.map(|(n, &slot)| n.goes_left(table.bin(slot, row))));
        for (leaf, path) in self.paths.iter().enumerate() {
            let left = &space.left;
            let all = |splits: &[(usize, bool)]| splits.iter().all(|&(node, to)| left[node] == to);
            if !all(&path.steps) {
                continue;
            }
            space.shares.clear();
            space.shares.extend(path.inputs.iter().map(|i| i.share));
            space.known.clear();
            space
                .known
                .extend(path.inputs.iter().map(|i| all(&i.splits)));
            let mut spread = |credit: &[f64], values: &[f32], times: f64| {
                for (input, credit) in path.inputs.iter().zip(credit) {
                    for (d, &v) in values.iter().enumerate() {
                        out[d * n_groups + input.group] += credit * times * v as f64;
                    }
                }
            };
            let own = leaf * dims..(leaf + 1) * dims;
            shapley(&space.known, &space.shares, space.rules, &mut space.credit);
            spread(&space.credit, &self.tree.values[own.clone()], 1.0);
            let Some((at, slot, line)) = path.line else {
                continue;
            };
            if let (true, Some(z)) = (space.known[at], line.along(table.value(slot, row))) {
                // Without its input, the line leaves the leaf at its constant.
                space.shares[at] = 0.0;
                shapley(&space.known, &space.shares, space.rules, &mut space.credit);
                spread(&space.credit, &self.tree.slopes[own], z as f64);
            }
        }
    }
}

/// The distinct inputs of a path.
fn inputs(
    tree: &Tree,
    weights: &[f64],
    path: &[(usize, bool)],
    groups: &HashMap<Column, usize>,
) -> Vec<Input> {
    let mut out: Vec<(Column, Input)> = vec![];
    for &(at, left) in path {
        let node: &Node = &tree.nodes[at];
        let child = if left { node.left } else { node.right };
        let share = weight(tree, weights, child) / weights[at];
        match out.iter_mut().find(|(col, _)| *col == node.col) {
            Some((_, input)) => {
                input.share *= share;
                input.splits.push((at, left));
            }
            None => out.push((
                node.col,
                Input {
                    group: groups[&node.col],
                    share,
                    splits: vec![(at, left)],
                },
            )),
        }
    }
    out.into_iter().map(|(_, input)| input).collect()
}

/// Buffers that rows reuse.
struct Space<'a> {
    /// Per number of points, see `gauss_legendre`.
    rules: &'a [Vec<(f64, f64)>],
    left: Vec<bool>,
    known: Vec<bool>,
    shares: Vec<f64>,
    credit: Vec<f64>,
}

/// The Shapley values of a product with one factor per player: `known[i]` as 0 or 1 if the player takes
/// part, and `shares[i]` if not.
///
/// A set `S` of `D - 1` others weighs `|S|! (D - 1 - |S|)! / D!`, the integral of
/// `t^|S| (1 - t)^(D - 1 - |S|)` from 0 to 1. Summed over all sets, the integrand becomes the product of
/// `t known + (1 - t) share` over the others. That is a polynomial, which a few points integrate
/// exactly. No term is negative, so deep trees lose no precision.
fn shapley(known: &[bool], shares: &[f64], rules: &[Vec<(f64, f64)>], credit: &mut Vec<f64>) {
    credit.clear();
    credit.resize(known.len(), 0.0);
    let unknown: f64 = (known.iter().zip(shares))
        .filter(|(known, _)| !**known)
        .map(|(_, share)| share)
        .product();
    let n_unknown = known.iter().filter(|k| !**k).count() as i32;
    let factor = |t: f64, share: f64| t + (1.0 - t) * share;
    // All that the row does not pass get the same.
    let mut missed = 0.0;
    for &(t, w) in &rules[known.len().div_ceil(2)] {
        let passed: f64 = (known.iter().zip(shares))
            .filter(|(known, _)| **known)
            .map(|(_, &share)| factor(t, share))
            .product();
        let all = w * unknown * passed * (1.0 - t).powi(n_unknown);
        missed -= all / (1.0 - t);
        for ((credit, &known), &share) in credit.iter_mut().zip(known).zip(shares) {
            if known {
                *credit += (1.0 - share) * all / factor(t, share);
            }
        }
    }
    for (credit, _) in credit.iter_mut().zip(known).filter(|(_, known)| !**known) {
        *credit = missed;
    }
}

/// Points between 0 and 1 and their weights, which integrate polynomials below degree `2 n` exactly.
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut slope = 1.0;
            for _ in 0..100 {
                let (mut p, mut before) = (1.0, 0.0);
                for k in 0..n {
                    let k = k as f64;
                    (p, before) = (((2.0 * k + 1.0) * x * p - k * before) / (k + 1.0), p);
                }
                slope = n as f64 * (x * p - before) / (x * x - 1.0);
                let step = p / slope;
                x -= step;
                if step.abs() < 1e-15 {
                    break;
                }
            }
            (0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * slope * slope))
        })
        .collect()
}

impl Model {
    /// How the forecast of `predict_from` comes about. `groups[i]` is the group of the `i`-th entry of
    /// `importance`; the contributions of a group's inputs are added up. The step has no group.
    pub fn explain(
        &self,
        x: &Windows,
        future: Option<&Windows>,
        init: Option<&[f32]>,
        groups: &[Option<usize>],
        n_groups: usize,
    ) -> Result<Explanation> {
        self.check_forecast(x, future, init)?;
        ensure!(
            (self.trees.iter()).all(|t| t.nodes.is_empty() || !t.weights.is_empty()),
            "this model was trained by a version that cannot explain forecasts; train it again"
        );
        let used = self.used_columns();
        let fits = |(&(col, _), group): (&(Column, _), &Option<usize>)| match group {
            Some(g) => col != Column::Step && *g < n_groups,
            None => col == Column::Step,
        };
        ensure!(
            groups.len() == used.len() && used.iter().zip(groups).all(fits),
            "expected a group below {n_groups} for each of {} inputs but the step",
            used.len()
        );
        let groups = (used.iter().zip(groups))
            .filter_map(|((col, _), &g)| Some((*col, g?)))
            .collect();
        Ok(rayon::scope(|_| {
            self.explained(x, future, init, &groups, n_groups)
        }))
    }

    fn explained(
        &self,
        x: &Windows,
        future: Option<&Windows>,
        init: Option<&[f32]>,
        groups: &HashMap<Column, usize>,
        n_groups: usize,
    ) -> Explanation {
        let mut base = self.start(x, init);
        let mut values = vec![0.0; base.len() * n_groups];
        let mut means = vec![0.0; self.outputs()];
        let mut forecast = self.replay(x, future, init, &mut |table, rounds| {
            let trees = self.prepared(table, rounds, groups);
            self.add_means(table, &trees, &mut means);
            if n_groups > 0 {
                self.add_values(table, &trees, n_groups, &mut values);
            }
        });
        for window in base.chunks_exact_mut(means.len()) {
            (window.iter_mut().zip(&means)).for_each(|(b, m)| *b = (*b as f64 + m) as f32);
        }

        let nq = self.n_quantiles();
        if nq > 1 && !self.params.objective.is_classes() {
            // `predict` sorts quantiles, so what belongs to them moves along.
            for (i, own) in forecast.chunks_exact_mut(nq).enumerate() {
                let mut order: Vec<usize> = (0..nq).collect();
                order.sort_by(|&a, &b| own[a].total_cmp(&own[b]));
                if order.is_sorted() {
                    continue;
                }
                reorder(own, &order);
                reorder(&mut base[i * nq..][..nq], &order);
                reorder(&mut values[i * nq * n_groups..][..nq * n_groups], &order);
            }
        }
        self.resize(&mut forecast, nq, |v, size| v * size);
        self.resize(&mut base, nq, |v, size| v * size);
        self.resize(&mut values, nq * n_groups, |v, size| v * size);
        Explanation {
            base,
            values,
            forecast,
        }
    }

    fn prepared(
        &self,
        table: &Table,
        rounds: Range<usize>,
        groups: &HashMap<Column, usize>,
    ) -> Vec<Prepared<'_>> {
        let stages = self.trees_per_round();
        self.trees[rounds.start * stages..rounds.end * stages]
            .par_iter()
            .map(|tree| Prepared::new(tree, table, groups))
            .collect()
    }

    /// Adds what these trees, those of whole rounds, forecast for each step without knowing any input.
    fn add_means(&self, table: &Table, trees: &[Prepared], means: &mut [f64]) {
        let stages = self.trees_per_round();
        // The rows of the first window are its steps, like those of all others.
        for (row, means) in means.chunks_exact_mut(self.row_outputs()).enumerate() {
            for (i, tree) in trees.iter().enumerate() {
                let mut mean = vec![0.0; self.leaf_outputs()];
                tree.add_mean(table, row, &mut mean);
                self.pass_on(i % stages, &mean, 1, means);
            }
        }
    }

    /// Adds the contributions within these trees, those of whole rounds.
    fn add_values(&self, table: &Table, trees: &[Prepared], n_groups: usize, values: &mut [f32]) {
        let (dims, width, stages) = (
            self.leaf_outputs(),
            self.row_outputs(),
            self.trees_per_round(),
        );
        let inputs = trees.iter().flat_map(|t| &t.paths).map(|p| p.inputs.len());
        let most = inputs.max().unwrap_or(0);
        let rules: Vec<_> = (0..=most.div_ceil(2)).map(gauss_legendre).collect();
        values
            .par_chunks_exact_mut(width * n_groups)
            .enumerate()
            .for_each_init(
                || {
                    let space = Space {
                        rules: &rules,
                        left: vec![],
                        known: vec![],
                        shares: vec![],
                        credit: vec![],
                    };
                    let (change, sum) = (vec![0.0; dims * n_groups], vec![0.0; width * n_groups]);
                    (space, change, sum)
                },
                |(space, change, sum), (row, out)| {
                    sum.fill(0.0);
                    for stage in 0..stages {
                        change.fill(0.0);
                        for tree in trees.iter().skip(stage).step_by(stages) {
                            tree.add(table, row, dims, space, change);
                        }
                        self.pass_on(stage, change, n_groups, sum);
                    }
                    (out.iter_mut().zip(&*sum)).for_each(|(o, &s)| *o += s as f32);
                },
            );
    }

    /// Adds the `change` in a tree's outputs, `per` numbers for each, to those of a row, as `add_stage`
    /// does with leaves but without cutting off gaps.
    fn pass_on(&self, stage: usize, change: &[f64], per: usize, row: &mut [f64]) {
        let mut add = |to: usize, from: usize, rate: f64| {
            let from = &change[from * per..][..per];
            let to = &mut row[to * per..][..per];
            to.iter_mut().zip(from).for_each(|(t, f)| *t += f * rate);
        };
        let (dims, width) = (self.leaf_outputs(), self.row_outputs());
        if dims == width {
            return (0..dims).for_each(|d| add(d, d, 1.0));
        }
        let (k, nq, chain) = (self.n_targets, self.n_quantiles(), self.params.chain);
        let (first, target) = self.stage_start(stage);
        let causal = self.params.strategy == Strategy::Causal;
        for step in first..width / (k * nq) {
            if !chain {
                (0..k * nq).for_each(|o| add(step * k * nq + o, o, 1.0));
                continue;
            }
            let from = if causal { 0 } else { step * nq };
            for to in target..k {
                let rate = self.exchange(target, to) as f64;
                (0..nq).for_each(|q| add((step * k + to) * nq + q, from + q, rate));
            }
        }
    }
}

/// Puts equally long parts of `values` into this order.
fn reorder(values: &mut [f32], order: &[usize]) {
    let (old, size) = (values.to_vec(), values.len() / order.len());
    for (to, &from) in order.iter().enumerate() {
        values[to * size..][..size].copy_from_slice(&old[from * size..][..size]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{fit, FitData, Objective, Params};

    const N: usize = 300;
    const LENGTH: usize = 6;
    const HORIZON: usize = 4;

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = crate::rng::Rng::new(seed);
        (0..n).map(|_| rng.unit() as f32).collect()
    }

    /// Two past series and a known one that move two targets, with some values missing.
    struct Data {
        x: Windows,
        future: Windows,
        y: Vec<f32>,
        weight: Vec<f32>,
    }

    impl Data {
        fn new() -> Self {
            let gaps = |mut v: Vec<f32>| {
                v.iter_mut().skip(3).step_by(17).for_each(|v| *v = f32::NAN);
                v
            };
            let past = gaps(noise(N * LENGTH * 2, 1));
            let ahead = gaps(noise(N * HORIZON, 2));
            let known = |v: f32| if v.is_nan() { 0.3 } else { v };
            let mut y = vec![];
            for i in 0..N {
                let own = &past[i * LENGTH * 2..][..LENGTH * 2];
                for h in 0..HORIZON {
                    let (a, b) = (known(own[LENGTH * 2 - 2]), known(own[3]));
                    let f = known(ahead[i * HORIZON + h]);
                    y.push(3.0 * a * f + h as f32 * b);
                    y.push(a - 2.0 * f * b + 5.0);
                }
            }
            Self {
                x: Windows::new(past, 2, N, LENGTH, LENGTH).unwrap(),
                future: Windows::new(ahead, 1, N, HORIZON, HORIZON).unwrap(),
                y,
                weight: noise(N * HORIZON * 2, 3),
            }
        }

        fn fit(&self, params: Params) -> Model {
            let data = FitData {
                x: &self.x,
                future: Some(&self.future),
                y: &self.y,
                weight: Some(&self.weight),
                init: None,
                horizon: HORIZON,
                n_targets: 2,
            };
            fit(&params, &data, None, &mut |_| true).unwrap()
        }

        fn explain(&self, model: &Model) -> Explanation {
            let mut n = 0;
            let groups: Vec<Option<usize>> = (model.used_columns().iter())
                .map(|(col, _)| {
                    (*col != Column::Step).then(|| {
                        n += 1;
                        n - 1
                    })
                })
                .collect();
            (model.explain(&self.x, Some(&self.future), None, &groups, n)).unwrap()
        }
    }

    fn params(strategy: Strategy) -> Params {
        Params {
            strategy,
            n_estimators: 6,
            learning_rate: 0.3,
            max_leaves: 12,
            linear_leaves: true,
            target_features: vec![0, 1],
            ..Params::default()
        }
    }

    /// What `tree` forecasts if it only knows the step and the columns in `set`, found by walking down.
    fn walk(tree: &Tree, table: &Table, row: usize, set: &[Column], at: i32, d: usize) -> f64 {
        if at < 0 {
            let (leaf, dims) = (!at as usize, tree.values.len() / (tree.nodes.len() + 1));
            let line = tree.lines.get(leaf).copied().flatten();
            let line = line.filter(|l| set.contains(&l.col));
            let tilt = line.and_then(|l| l.along(table.value(table.slot(l.col), row)));
            let slope = |z: f32| z as f64 * tree.slopes[leaf * dims + d] as f64;
            return tree.values[leaf * dims + d] as f64 + tilt.map_or(0.0, slope);
        }
        let node = &tree.nodes[at as usize];
        let below = |child: i32| walk(tree, table, row, set, child, d);
        if node.col == Column::Step || set.contains(&node.col) {
            let left = node.goes_left(table.bin(table.slot(node.col), row));
            return below(if left { node.left } else { node.right });
        }
        let nodes = node_weights(tree);
        let (l, r) = (
            weight(tree, &nodes, node.left),
            weight(tree, &nodes, node.right),
        );
        (l * below(node.left) + r * below(node.right)) / (l + r)
    }

    #[test]
    fn contributions_are_the_shapley_values_of_every_tree() {
        let data = Data::new();
        let (mut lines, mut steps) = (0, 0);
        for strategy in [Strategy::Trajectory, Strategy::Step, Strategy::Causal] {
            for linear_leaves in [false, true] {
                let model = data.fit(Params {
                    linear_leaves,
                    ..params(strategy)
                });
                let cols: Vec<Column> = model
                    .used_columns()
                    .iter()
                    .map(|c| c.0)
                    .filter(|&c| c != Column::Step)
                    .collect();
                let groups: HashMap<Column, usize> =
                    cols.iter().enumerate().map(|(i, &c)| (c, i)).collect();
                let rules: Vec<_> = (0..10).map(gauss_legendre).collect();
                let dims = model.leaf_outputs();
                let check = &mut |table: &Table, _: Range<usize>| {
                    for tree in &model.trees {
                        lines += tree.lines.iter().flatten().count();
                        let mut own: Vec<Column> = tree
                            .nodes
                            .iter()
                            .map(|n| n.col)
                            .filter(|&c| c != Column::Step)
                            .collect();
                        steps += tree.nodes.iter().filter(|n| n.col == Column::Step).count();
                        own.sort_by_key(|c| groups[c]);
                        own.dedup();
                        assert!(own.len() <= 11);
                        for row in [0, 7, 101] {
                            let mut space = Space {
                                rules: &rules,
                                left: vec![],
                                known: vec![],
                                shares: vec![],
                                credit: vec![],
                            };
                            let mut got = vec![0.0; dims * cols.len()];
                            let prepared = Prepared::new(tree, table, &groups);
                            prepared.add(table, row, dims, &mut space, &mut got);
                            let d = row % dims;
                            let known: Vec<f64> = (0..1usize << own.len())
                                .map(|set| {
                                    let inside = (0..own.len()).filter(|i| set >> i & 1 == 1);
                                    let set: Vec<Column> = inside.map(|i| own[i]).collect();
                                    walk(tree, table, row, &set, 0, d)
                                })
                                .collect();
                            let mut mean = vec![0.0; dims];
                            prepared.add_mean(table, row, &mut mean);
                            assert!((known[0] - mean[d]).abs() < 1e-6);
                            let factorial = |n: usize| (1..=n).map(|v| v as f64).product::<f64>();
                            for (i, col) in own.iter().enumerate() {
                                let mut want = 0.0;
                                for set in (0..known.len()).filter(|s| s >> i & 1 == 0) {
                                    let size = set.count_ones() as usize;
                                    let ways = factorial(size) * factorial(own.len() - 1 - size)
                                        / factorial(own.len());
                                    want += ways * (known[set | 1 << i] - known[set]);
                                }
                                let got = got[d * cols.len() + groups[col]];
                                assert!((got - want).abs() < 1e-6, "{got} instead of {want}");
                            }
                        }
                    }
                };
                model.replay(&data.x, Some(&data.future), None, check);
            }
        }
        assert!(lines > 0 && steps > 0);
    }

    fn assert_adds_up(e: &Explanation) {
        let n = e.values.len() / e.base.len();
        for (i, (&base, &forecast)) in e.base.iter().zip(&e.forecast).enumerate() {
            let sum = base + e.values[i * n..][..n].iter().sum::<f32>();
            assert!((sum - forecast).abs() < 1e-3, "{sum} instead of {forecast}");
        }
    }

    #[test]
    fn a_deep_tree_still_adds_up() {
        let data = Data::new();
        let model = data.fit(Params {
            max_leaves: 200,
            min_samples_leaf: 1,
            ..params(Strategy::Step)
        });
        assert_adds_up(&data.explain(&model));
    }

    #[test]
    fn sorted_quantiles_keep_their_own_contributions() {
        let data = Data::new();
        for strategy in [Strategy::Trajectory, Strategy::Step, Strategy::Causal] {
            let model = data.fit(Params {
                objective: Objective::Quantile(vec![0.45, 0.5, 0.55]),
                ..params(strategy)
            });
            let e = data.explain(&model);
            assert_eq!(
                e.forecast,
                model.predict(&data.x, Some(&data.future)).unwrap()
            );
            assert_adds_up(&e);
        }
    }

    #[test]
    fn a_model_without_splits_has_only_a_base() {
        let data = Data::new();
        let model = data.fit(Params {
            min_samples_leaf: N * HORIZON,
            ..params(Strategy::Trajectory)
        });
        let e = data.explain(&model);
        assert!(e.values.is_empty());
        for (b, f) in e.base.iter().zip(&e.forecast) {
            assert!((b - f).abs() < 1e-5);
        }
    }

    #[test]
    fn models_without_leaf_weights_only_forecast() {
        let data = Data::new();
        let mut model = data.fit(params(Strategy::Step));
        let before = model.predict(&data.x, Some(&data.future)).unwrap();
        model.trees.iter_mut().for_each(|t| t.weights.clear());
        let model = Model::from_json(&model.to_json()).unwrap();
        assert_eq!(model.predict(&data.x, Some(&data.future)).unwrap(), before);
        let groups = vec![None; model.importance().len()];
        let error = model.explain(&data.x, Some(&data.future), None, &groups, 1);
        assert!(error.unwrap_err().0.contains("train it again"));
    }
}
