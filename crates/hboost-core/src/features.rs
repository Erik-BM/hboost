use crate::data::Windows;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stat {
    Raw,
    Mean,
    Std,
    Min,
    Max,
    /// Last value minus first value of the rolling window.
    Diff,
}

/// A derived series: `stat` of `feature` over the trailing `window` steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Channel {
    pub feature: usize,
    pub stat: Stat,
    pub window: usize,
}

impl Channel {
    /// One value per buffer row; NaN where the rolling window does not fit inside a sample.
    ///
    /// Each value is computed from its own rolling window rather than a running sum, so it
    /// does not depend on where the buffer starts and training and prediction agree exactly.
    pub fn compute(&self, x: &Windows) -> Vec<f32> {
        let series: Vec<f32> = (0..x.n_rows()).map(|r| x.at(r, self.feature)).collect();
        if self.stat == Stat::Raw {
            return series;
        }
        let mut out = vec![f32::NAN; series.len()];
        // Windows are longer than this row number, so none before it fits.
        let first = self.window - 1;
        out[first..]
            .par_chunks_mut(BLOCK)
            .enumerate()
            .for_each(|(block, out)| {
                let from = block * BLOCK;
                self.stat.reduce(&series[from..], self.window, out);
                for (i, out) in out.iter_mut().enumerate() {
                    if x.max_offset(first + from + i) < first {
                        *out = f32::NAN;
                    }
                }
            });
        out
    }
}

/// Rolling windows reduced side by side.
const BLOCK: usize = 256;

/// Folds `series[i..i + window]` into `acc[i]`, missing values included. It takes one step of all
/// windows at a time, so that each still sees its values in order while the compiler can work on
/// several of them at once.
#[inline]
fn fold<A: Copy>(series: &[f32], window: usize, acc: &mut [A], f: impl Fn(A, f64) -> A) {
    for step in 0..window {
        for (a, &v) in acc.iter_mut().zip(&series[step..]) {
            *a = f(*a, v as f64);
        }
    }
}

impl Stat {
    /// The statistic of the window starting at `series[i]`, for every `out[i]`.
    fn reduce(self, series: &[f32], window: usize, out: &mut [f32]) {
        // What a sum starts at, which is also what leaves it unchanged when added.
        let zero: f64 = std::iter::empty::<f64>().sum();
        let or_zero = |v: f64| if v.is_nan() { zero } else { v };
        let count = |v: f64| if v.is_nan() { 0.0 } else { 1.0 };
        let n = out.len();
        match self {
            Stat::Raw => unreachable!("raw channels have no window"),
            Stat::Mean | Stat::Std => {
                let mut sums = [(zero, 0.0); BLOCK];
                fold(series, window, &mut sums[..n], |(sum, n), v| {
                    (sum + or_zero(v), n + count(v))
                });
                if self == Stat::Mean {
                    for (out, (sum, n)) in out.iter_mut().zip(sums) {
                        *out = if n == 0.0 { f32::NAN } else { (sum / n) as f32 };
                    }
                    return;
                }
                // (mean, sum of squared distances to it)
                let mut spread = sums.map(|(sum, n)| (sum / n, zero));
                fold(series, window, &mut spread[..n], |(mean, sum), v| {
                    let square = (v - mean) * (v - mean);
                    (mean, sum + if v.is_nan() { zero } else { square })
                });
                for ((out, (_, sum)), (_, n)) in out.iter_mut().zip(spread).zip(sums) {
                    let std = (sum / n).sqrt() as f32;
                    *out = if n == 0.0 { f32::NAN } else { std };
                }
            }
            Stat::Min | Stat::Max => {
                let min = self == Stat::Min;
                let none = if min {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
                let mut best = [none; BLOCK];
                if min {
                    fold(series, window, &mut best[..n], f64::min);
                } else {
                    fold(series, window, &mut best[..n], f64::max);
                }
                for (out, best) in out.iter_mut().zip(best) {
                    // Inputs are never infinite, so this means that all were missing.
                    *out = if best == none { f32::NAN } else { best as f32 };
                }
            }
            Stat::Diff => {
                let mut ends = [(f64::NAN, f64::NAN); BLOCK];
                fold(series, window, &mut ends[..n], |(first, last), v| {
                    (
                        if first.is_nan() { v } else { first },
                        if v.is_nan() { last } else { v },
                    )
                });
                for (out, (first, last)) in out.iter_mut().zip(ends) {
                    *out = (last - first) as f32;
                }
            }
        }
    }
}
