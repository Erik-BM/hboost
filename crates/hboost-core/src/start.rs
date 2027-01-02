//! Where the forecast starts before the first tree, and the size of every target.

use crate::booster::{FitData, Model};
use crate::data::Windows;
use crate::grower::seasonal_lag;
use crate::objective::mode;
use crate::params::{Baseline, BoostFrom, Objective, Strategy};
use crate::{ensure, Result};
use rayon::prelude::*;

impl Model {
    /// Constant per tree-row output that the trees start from. Under `Strategy::Step` that is one
    /// value for all steps: a mean per step would hide the daily shape that same-phase lags explain
    /// directly.
    pub(crate) fn fit_bias(&self, d: &FitData) -> Result<Vec<f32>> {
        let (nq, dims) = (self.n_quantiles(), self.row_outputs());
        let (y_dims, steps) = (dims / nq, self.rows_per_window());
        let base = self.baseline(d.x);
        // A bid starts from the multiple of a reference price that earns the most: that of the
        // baseline, or of an init score.
        let bid = matches!(self.params.objective, Objective::Bid(_));
        let multiple = bid && self.params.boost_from == BoostFrom::Auto;
        let reference = match d.init {
            Some(init) if multiple => init,
            _ => &base[..],
        };
        // For classes, the logarithm of their shares; none may be so rare that it cannot recover.
        let share = |o: usize| {
            let Objective::Classes { weights, .. } = &self.params.objective else {
                unreachable!();
            };
            let mut counts = vec![0.0; nq]; // Without the weights of the classes.
            for r in 0..d.x.n_samples * steps {
                let at = r * y_dims + o / nq;
                let y = d.y[at];
                if !y.is_nan() {
                    counts[y as usize] += d.weight.map_or(1.0, |w| w[at]) as f64;
                }
            }
            let class = o % nq;
            let seen = || (0..nq).filter(|&c| counts[c] > 0.0);
            // The first of several.
            let favoured = match self.params.boost_from {
                BoostFrom::Majority => seen()
                    .rev()
                    .max_by(|&a, &b| counts[a].total_cmp(&counts[b])),
                BoostFrom::Minority => seen().min_by(|&a, &b| counts[a].total_cmp(&counts[b])),
                _ => None,
            };
            let weighted = |c: usize| counts[c] * weights[c] as f64;
            let total = (0..nq).map(weighted).sum::<f64>();
            let own = match favoured {
                Some(c) => f64::from(c == class) * total,
                None => weighted(class),
            };
            match total > 0.0 {
                true => ((own / total).max(1e-3).ln(), total),
                false => (0.0, 0.0),
            }
        };
        let fitted: Vec<(f64, f64)> = (0..dims)
            .into_par_iter()
            .map(|o| {
                if self.params.objective.is_classes() {
                    return share(o);
                }
                let mut res: Vec<(f32, f32)> = (0..d.x.n_samples * steps)
                    .map(|r| r * y_dims + o / nq)
                    .filter(|&at| !d.y[at].is_nan())
                    .map(|at| {
                        let w = d.weight.map_or(1.0, |w| w[at]);
                        let counts = match self.params.boost_from {
                            // The revenue of a multiple is in units of the reference price.
                            BoostFrom::Auto if bid => reference[at].exp(),
                            BoostFrom::Auto => self.params.objective.importance(d.y[at]),
                            _ => 1.0,
                        };
                        (d.y[at] - reference[at], w * counts)
                    })
                    .collect();
                match self.params.boost_from {
                    BoostFrom::Mean => Objective::L2.best_constant(0, &mut res),
                    BoostFrom::Median => Objective::L1.best_constant(0, &mut res),
                    BoostFrom::Mode => mode(&mut res),
                    // For a given value only the total weight matters.
                    _ => self.params.objective.center(o % nq, &mut res),
                }
            })
            .collect();
        ensure!(
            fitted.iter().any(|b| b.1 > 0.0),
            "every target is missing or has zero weight"
        );
        if d.init.is_some() && !multiple {
            return Ok(vec![0.0; dims]);
        }
        if let BoostFrom::Value(v) = self.params.boost_from {
            let mut bias = vec![v; dims];
            self.resize(&mut bias, nq, |v, size| v / size);
            return Ok(bias);
        }
        let mut bias: Vec<f32> = fitted.iter().map(|b| b.0 as f32).collect();
        // A step without targets has nothing to add to the step before, nor a target to the one
        // before. With both, a target keeps the gap that it had one step earlier.
        let (k, causal) = (self.n_targets, self.params.strategy == Strategy::Causal);
        for o in (0..dims).filter(|&o| fitted[o].1 <= 0.0) {
            let (target, step) = (o / nq % k, k * nq);
            let earlier = causal && o >= step;
            if self.params.chain && target > 0 {
                let rate = self.exchange(target - 1, target);
                let gap = match earlier {
                    true => bias[o - step] - bias[o - step - nq] * rate,
                    false => 0.0,
                };
                bias[o] = bias[o - nq] * rate + gap;
            } else if earlier {
                bias[o] = bias[o - step];
            }
        }
        Ok(bias)
    }

    /// How far each target usually is from where its forecast starts, relative to the others.
    pub(crate) fn fit_sizes(&self, d: &FitData) -> Vec<f32> {
        let (k, nq, series) = (self.n_targets, self.n_quantiles(), self.params.balance);
        let mut sums = vec![(0.0, 0.0, 0.0); series];
        for (p, start) in self.start(d.x, d.init).into_iter().enumerate() {
            let y = d.y[p / nq];
            if !y.is_nan() {
                let w = d.weight.map_or(1.0, |w| w[p / nq]) as f64;
                let (far, level, total) = &mut sums[p / nq % k % series];
                *far += w * (y - start).abs() as f64;
                *level += w * y.abs() as f64;
                *total += w;
            }
        }
        // What rounding leaves of a constant target is no size.
        let known =
            |(far, level, total): (f64, f64, f64)| (far > 1e-6 * level).then(|| far / total);
        let sizes: Vec<Option<f64>> = sums.into_iter().map(known).collect();
        let seen = sizes.iter().flatten();
        let mean = seen.clone().sum::<f64>() / seen.count() as f64;
        (0..k)
            .map(|t| sizes[t % series].map_or(1.0, |s| (s / mean) as f32))
            .collect()
    }

    /// `d` with every target divided by its size; `y` holds them.
    pub(crate) fn balanced<'a>(&self, d: &FitData<'a>, y: &'a mut Vec<f32>) -> FitData<'a> {
        if self.sizes.is_empty() {
            return *d;
        }
        y.extend_from_slice(d.y);
        self.resize(y, 1, |y, size| y / size);
        FitData { y, ..*d }
    }

    /// `change`s every value, `per` of them for each target, by the size of its target.
    pub(crate) fn resize(&self, values: &mut [f32], per: usize, change: impl Fn(f32, f32) -> f32) {
        if !self.sizes.is_empty() {
            for (at, v) in values.iter_mut().enumerate() {
                *v = change(*v, self.sizes[at / per % self.n_targets]);
            }
        }
    }

    /// Window-based forecast per (window, step, target); zeros without a baseline.
    fn baseline(&self, x: &Windows) -> Vec<f32> {
        let (h, k) = (self.horizon, self.n_targets);
        let mut out = vec![0.0; x.n_samples * h * k];
        if self.params.baseline == Baseline::None {
            return out;
        }
        out.par_chunks_mut(h * k).enumerate().for_each(|(i, out)| {
            for (t, &feature) in self.params.target_features.iter().enumerate() {
                let end = x.end(i);
                // Latest first.
                let seen = || {
                    (0..x.length)
                        .map(|lag| x.at(end - lag, feature))
                        .filter(|v| !v.is_nan())
                };
                let mean = || {
                    let n = seen().count().max(1) as f64;
                    (seen().map(|v| v as f64).sum::<f64>() / n) as f32
                };
                match self.params.baseline {
                    Baseline::None => {}
                    Baseline::Last => {
                        let v = seen().next().unwrap_or(0.0);
                        (0..h).for_each(|s| out[s * k + t] = v);
                    }
                    Baseline::Mean => {
                        let v = mean();
                        (0..h).for_each(|s| out[s * k + t] = v);
                    }
                    Baseline::Seasonal(season) => {
                        for s in 0..h {
                            out[s * k + t] = (seasonal_lag(s, season)..x.length)
                                .step_by(season)
                                .map(|lag| x.at(end - lag, feature))
                                .find(|v| !v.is_nan())
                                .unwrap_or_else(mean);
                        }
                    }
                }
            }
        });
        self.resize(&mut out, 1, |v, size| v / size);
        out
    }

    /// Forecast before any tree, one value per (window, step, target, quantile).
    pub(crate) fn start(&self, x: &Windows, init: Option<&[f32]>) -> Vec<f32> {
        if let Some(init) = init {
            let mut init = init.to_vec();
            self.resize(&mut init, self.n_quantiles(), |v, size| v / size);
            if matches!(self.params.objective, Objective::Bid(_)) {
                // The multiple of the init score, or nothing.
                let bias = self.bias.iter().cycle();
                init.iter_mut().zip(bias).for_each(|(v, b)| *v += b);
            }
            self.keep_gaps(&mut init);
            return init;
        }
        let (base, nq, outputs) = (self.baseline(x), self.n_quantiles(), self.outputs());
        let mut start = (0..x.n_samples * outputs)
            .into_par_iter()
            .with_min_len(4096)
            .map(|p| base[p / nq] + self.bias[p % self.bias.len()])
            .collect::<Vec<f32>>();
        self.keep_gaps(&mut start);
        start
    }

    /// Moves targets that are on the wrong side of the one before next to it.
    fn keep_gaps(&self, pred: &mut [f32]) {
        let nq = self.n_quantiles();
        if self.params.gap_sign != 0 {
            pred.par_chunks_mut(self.n_targets * nq)
                .with_min_len(1024)
                .for_each(|step| {
                    for at in nq..step.len() {
                        step[at] = self.beyond(at / nq, step[at], step[at - nq]);
                    }
                });
        }
    }
}
