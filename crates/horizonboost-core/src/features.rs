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
        (0..x.n_rows())
            .into_par_iter()
            .with_min_len(1024)
            .map(|row| {
                if self.stat == Stat::Raw {
                    return x.at(row, self.feature);
                }
                if x.max_offset(row) + 1 < self.window {
                    return f32::NAN;
                }
                let v = (row + 1 - self.window..=row)
                    .map(|r| x.at(r, self.feature) as f64)
                    .filter(|v| !v.is_nan());
                self.stat.reduce(v)
            })
            .collect()
    }
}

impl Stat {
    fn reduce(self, v: impl Iterator<Item = f64> + Clone) -> f32 {
        let n = v.clone().count() as f64;
        if n == 0.0 {
            return f32::NAN;
        }
        let mean = || v.clone().sum::<f64>() / n;
        let out = match self {
            Stat::Raw => unreachable!("raw channels have no window"),
            Stat::Mean => mean(),
            Stat::Std => {
                let m = mean();
                (v.clone().map(|v| (v - m) * (v - m)).sum::<f64>() / n).sqrt()
            }
            Stat::Min => v.clone().fold(f64::INFINITY, f64::min),
            Stat::Max => v.clone().fold(f64::NEG_INFINITY, f64::max),
            Stat::Diff => v.clone().last().unwrap() - v.clone().next().unwrap(),
        };
        out as f32
    }
}
