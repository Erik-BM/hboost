use crate::booster::{FitData, Model};
use crate::params::Objective;
use rayon::prelude::*;
use std::borrow::Cow;

/// Where the targets of every tree of a round are, and what they weigh.
pub(crate) struct Targets<'a> {
    pub train: FitData<'a>,
    /// The weight of every target, times what it counts by its size; None if all are 1.
    pub weights: Option<Cow<'a, [f32]>>,
    pub nq: usize,
    /// Outputs of a tree.
    pub dims: usize,
    /// What the derivatives of a bid are divided by.
    pub unit: f32,
    /// Tree rows per window.
    pub steps: usize,
    /// Tree `stage` of a round reads and corrects these targets of a row.
    pub own: Vec<Vec<usize>>,
    /// The target and the output of a row behind every output of a tree, looked up in tight loops.
    pub outputs: Vec<Vec<(usize, usize)>>,
}

impl<'a> Targets<'a> {
    pub fn new(model: &Model, train: &FitData<'a>) -> Self {
        let (nq, dims) = (model.n_quantiles(), model.leaf_outputs());
        let own: Vec<Vec<usize>> = (0..model.trees_per_round())
            .map(|s| model.stage_targets(s))
            .collect();
        let outputs = own
            .iter()
            .map(|own| {
                (0..dims)
                    .map(|d| (own[d / nq], own[d / nq] * nq + d % nq))
                    .collect()
            })
            .collect();
        let weights = match model.params.objective {
            Objective::Mape => {
                let given = |at: usize| train.weight.map_or(1.0, |w| w[at]);
                let sized =
                    |(at, y): (usize, &f32)| given(at) * model.params.objective.importance(*y);
                Some(train.y.iter().enumerate().map(sized).collect())
            }
            _ => train.weight.map(Cow::Borrowed),
        };
        // The mean price, as the derivatives of bids grow with the prices.
        let unit = match model.params.objective {
            Objective::Bid(_) => {
                let known = train.y.iter().enumerate().filter(|(_, y)| !y.is_nan());
                let (sum, total) = known.fold((0.0, 0.0), |(sum, total), (at, &y)| {
                    let w = train.weight.map_or(1.0, |w| w[at]) as f64;
                    (sum + w * (y as f64).exp(), total + w)
                });
                match total > 0.0 {
                    true => (sum / total) as f32,
                    false => 1.0,
                }
            }
            _ => 1.0,
        };
        Self {
            train: *train,
            unit,
            weights,
            nq,
            dims,
            steps: model.rows_per_window(),
            own,
            outputs,
        }
    }

    /// Targets of a tree.
    pub fn y_dims(&self) -> usize {
        self.dims / self.nq
    }

    /// Where target `t` of the `stage`-th tree is for row `r`.
    pub fn y_at(&self, r: usize, stage: usize, t: usize) -> usize {
        r * self.own.len() * self.y_dims() + self.own[stage][t]
    }

    pub fn pred_at(&self, r: usize, stage: usize, t: usize) -> usize {
        self.y_at(r, stage, t) * self.nq
    }

    /// That of target `t` of row `r` for a tree with these window weights.
    pub fn weight(&self, stage: usize, bag: &[f32], r: usize, t: usize) -> f32 {
        let at = self.y_at(r, stage, t);
        let given = self.weights.as_ref().map_or(1.0, |w| w[at]);
        match bag.is_empty() {
            true => given,
            false => given * bag[r / self.steps],
        }
    }

    /// The mean weight of every row's targets, in which missing ones have none.
    pub fn hess(&self, stage: usize, n_rows: usize) -> Vec<f32> {
        let y_dims = self.y_dims();
        (0..n_rows)
            .into_par_iter()
            .map(|r| {
                let seen = (0..y_dims).map(|t| self.y_at(r, stage, t));
                let seen = seen.filter(|&at| !self.train.y[at].is_nan());
                let weight = |at: usize| self.weights.as_ref().map_or(1.0, |w| w[at]);
                seen.map(weight).sum::<f32>() / y_dims as f32
            })
            .collect()
    }

    /// The mean of the `given` weights of a row over the targets that count at all.
    pub fn row_weight(&self, given: &[f32], r: usize, stage: usize) -> f32 {
        let seen = (0..self.y_dims()).map(|t| self.y_at(r, stage, t));
        let seen = seen.filter(|&at| !self.train.y[at].is_nan() && given[at] > 0.0);
        let (sum, n) = seen.fold((0.0, 0), |(sum, n), at| (sum + given[at], n + 1));
        sum / n as f32
    }
}
