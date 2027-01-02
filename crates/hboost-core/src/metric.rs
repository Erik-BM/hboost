//! The metrics that early stopping can watch instead of the loss. They judge the forecasts of the evaluation data
//! as `predict` gives them. `eval_sums` in train.cu does the same on the GPU.

use crate::booster::{FitData, Model};
use crate::objective::softmax;
use crate::params::{Metric, Objective};
use rayon::prelude::*;

/// Keeps the logarithm of a probability of 0 finite.
const TINY: f64 = 1e-15;

/// What turns the forecasts of the evaluation data into those of the user, and the targets to judge them by.
/// Empty fields leave things as the evaluation data has them.
#[derive(Debug, Clone, Default)]
pub struct EvalUnits {
    /// `(n_samples, horizon, n_targets)` targets; NaN entries are ignored.
    pub y: Vec<f32>,
    /// Laid out like `y`, and only read with it; all the same by default.
    pub weight: Option<Vec<f32>>,
    /// `(n_samples, n_targets)`: a forecast is the one of the trees times `scale`, plus `center`.
    pub center: Vec<f64>,
    pub scale: Vec<f64>,
    /// 1 if forecasts come with ascending targets, -1 with descending ones, 0 as they are.
    pub order: i8,
    /// For classes that stand for intervals: which classes pass each threshold.
    pub events: Vec<Vec<bool>>,
}

/// A metric and the evaluation data as it was before the model balanced its targets.
pub(crate) struct Judge<'a> {
    pub metric: Metric,
    pub y: &'a [f32],
    pub weight: Option<&'a [f32]>,
    pub units: Option<&'a EvalUnits>,
}

impl<'a> Judge<'a> {
    pub fn new(metric: Metric, d: &FitData<'a>, units: Option<&'a EvalUnits>) -> Self {
        let own = units.filter(|u| !u.y.is_empty());
        Self {
            metric,
            y: own.map_or(d.y, |u| &u.y),
            weight: own.map_or(d.weight, |u| u.weight.as_deref()),
            units,
        }
    }
}

impl Model {
    /// The metric of `pred`, the forecasts of the evaluation data as training has them.
    pub(crate) fn metric(&self, judge: &Judge, pred: &[f32]) -> f64 {
        let sums = self.metric_sums(judge, pred, true, 1)[0];
        overall(Some(judge.metric), sums)
    }

    /// The part of the metric of every group of outputs, and its weight. A group only counts its own
    /// forecasts, so quantiles and targets are not put in order.
    pub(crate) fn metric_groups(&self, judge: &Judge, pred: &[f32]) -> Vec<(f64, f64)> {
        let per = if self.params.objective.is_classes() {
            1
        } else {
            self.n_quantiles()
        };
        let sums = self.metric_sums(judge, pred, false, self.n_targets * per);
        sums.into_iter().map(|(sum, n)| (sum / n, n)).collect()
    }

    /// The sum and the denominator of the metric, for one group or for those of `group`.
    fn metric_sums(
        &self,
        judge: &Judge,
        pred: &[f32],
        ordered: bool,
        n_groups: usize,
    ) -> Vec<(f64, f64)> {
        let (nq, outputs) = (self.n_quantiles(), self.outputs());
        let y_dims = outputs / nq;
        // Collected before summing so that the result does not depend on thread scheduling.
        let parts: Vec<Vec<(f64, f64)>> = pred
            .par_chunks(outputs)
            .enumerate()
            .with_min_len(64)
            .map(|(i, p)| {
                let p = self.as_predicted(judge, i, p, ordered);
                let mut sums = vec![(0.0, 0.0); n_groups];
                for t in 0..y_dims {
                    let y = judge.y[i * y_dims + t];
                    if y.is_nan() {
                        continue;
                    }
                    let w = judge.weight.map_or(1.0, |w| w[i * y_dims + t]) as f64;
                    self.score_target(judge, y as f64, &p[t * nq..][..nq], |q, sum, n| {
                        let at = if n_groups == 1 {
                            0
                        } else {
                            self.group(t * nq + q)
                        };
                        sums[at] = (sums[at].0 + w * sum, sums[at].1 + w * n);
                    });
                }
                sums
            })
            .collect();
        parts
            .into_iter()
            .fold(vec![(0.0, 0.0); n_groups], |mut all, part| {
                for (a, b) in all.iter_mut().zip(part) {
                    *a = (a.0 + b.0, a.1 + b.1);
                }
                all
            })
    }

    /// The forecasts of window `i`, as `predict` would give them; with `ordered` false, unsorted.
    fn as_predicted(&self, judge: &Judge, i: usize, pred: &[f32], ordered: bool) -> Vec<f32> {
        let (nq, k) = (self.n_quantiles(), self.n_targets);
        let mut p = pred.to_vec();
        if self.params.objective.is_classes() {
            p.chunks_mut(nq).for_each(softmax);
            return p;
        }
        if nq > 1 && ordered {
            p.chunks_mut(nq)
                .for_each(|q| q.sort_unstable_by(f32::total_cmp));
        }
        self.resize(&mut p, nq, |v, size| v * size);
        let Some(units) = judge.units else {
            return p;
        };
        if !units.center.is_empty() {
            for (at, v) in p.iter_mut().enumerate() {
                let own = i * k + at / nq % k;
                *v = (*v as f64 * units.scale[own] + units.center[own]) as f32;
            }
        }
        if units.order != 0 && ordered {
            let sign = units.order as f32;
            for step in p.chunks_mut(k * nq) {
                for q in 0..nq {
                    let mut own: Vec<f32> = (0..k).map(|t| sign * step[t * nq + q]).collect();
                    own.sort_unstable_by(f32::total_cmp);
                    (0..k).for_each(|t| step[t * nq + q] = sign * own[t]);
                }
            }
        }
        p
    }

    /// What a target adds to the metric and to its denominator, before its weight, handed to `add` by the
    /// quantile that it belongs to.
    fn score_target(&self, judge: &Judge, y: f64, p: &[f32], mut add: impl FnMut(usize, f64, f64)) {
        if self.params.objective.is_classes() {
            let events = judge.units.map_or(&[][..], |u| &u.events);
            return add(0, class_score(judge.metric, y as usize, p, events), 1.0);
        }
        if let Objective::Quantile(levels) = &self.params.objective {
            for (q, &forecast) in p.iter().enumerate() {
                let (level, error) = (levels[q] as f64, y - forecast as f64);
                let pinball = (level * error).max((level - 1.0) * error);
                match judge.metric {
                    Metric::Crps => {
                        let share = share(levels, q);
                        add(q, 2.0 * share * pinball, share);
                    }
                    _ => add(q, pinball, 1.0),
                }
            }
            return;
        }
        let f = p[0] as f64;
        let error = (y - f).abs();
        let (sum, n) = match judge.metric {
            Metric::Mae => (error, 1.0),
            Metric::Mse | Metric::Rmse => (error * error, 1.0),
            Metric::Mape => (error / y.abs().max(1.0), 1.0),
            Metric::Smape => {
                let size = y.abs() + f.abs();
                (if size > 0.0 { 2.0 * error / size } else { 0.0 }, 1.0)
            }
            Metric::Wape => (error, y.abs()),
            _ => unreachable!("see Metric::fits"),
        };
        add(0, sum, n)
    }
}

/// The metric, or the loss without one, from the sum and the denominator over all outputs.
pub(crate) fn overall(metric: Option<Metric>, (sum, n): (f64, f64)) -> f64 {
    match metric {
        Some(Metric::Rmse) => (sum / n).sqrt(),
        // No error is small enough for targets that are all 0.
        Some(Metric::Wape) if n == 0.0 => f64::INFINITY,
        _ => sum / n,
    }
}

/// The share of the levels that quantile `q` stands for: up to halfway to its neighbours, or to 0 and 1.
pub(crate) fn share(levels: &[f32], q: usize) -> f64 {
    let low = if q == 0 {
        0.0
    } else {
        (levels[q - 1] as f64 + levels[q] as f64) / 2.0
    };
    let last = q + 1 == levels.len();
    let high = if last {
        1.0
    } else {
        (levels[q] as f64 + levels[q + 1] as f64) / 2.0
    };
    high - low
}

/// The metric of the probabilities `p` of the classes for a target of class `y`.
fn class_score(metric: Metric, y: usize, p: &[f32], events: &[Vec<bool>]) -> f64 {
    let own = |c: usize| f64::from(c == y);
    if events.is_empty() {
        return match metric {
            Metric::LogLoss => -(p[y] as f64).max(TINY).ln(),
            Metric::Brier => p
                .iter()
                .enumerate()
                .map(|(c, &p)| (p as f64 - own(c)).powi(2))
                .sum(),
            Metric::ErrorRate => {
                // The first of several, as `argmax` takes it.
                let best = (1..p.len()).fold(0, |best, c| if p[c] > p[best] { c } else { best });
                f64::from(best != y)
            }
            _ => unreachable!("see Metric::fits"),
        };
    }
    let total: f64 = events
        .iter()
        .map(|passes| {
            let beyond: f64 = p
                .iter()
                .zip(passes)
                .filter(|(_, &b)| b)
                .map(|(&p, _)| p as f64)
                .sum();
            let forecast = beyond.min(1.0) as f32 as f64;
            let passed = passes[y];
            match metric {
                Metric::LogLoss => -(if passed { forecast } else { 1.0 - forecast })
                    .max(TINY)
                    .ln(),
                _ => (forecast - f64::from(passed)).powi(2),
            }
        })
        .sum();
    total / events.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_share_the_levels_between_them() {
        let levels = [0.05, 0.25, 0.5, 0.75, 0.95];
        for (q, want) in [0.15, 0.225, 0.25, 0.225, 0.15].into_iter().enumerate() {
            assert!((share(&levels, q) - want).abs() < 1e-6);
        }
        assert_eq!(share(&[0.3], 0), 1.0);
    }
}
