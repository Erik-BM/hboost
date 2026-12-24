use serde::{Deserialize, Serialize};

/// Maps values to `u8` bins. Bin 0 is missing; bin `b >= 1` holds `edges[b-2] < v <= edges[b-1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Binner {
    pub edges: Vec<f32>,
}

impl Binner {
    /// Quantile bins, or one bin per distinct value when there are few enough of them.
    pub fn fit(mut sample: Vec<f32>, max_bins: usize) -> Self {
        sample.retain(|v| !v.is_nan());
        sample.sort_unstable_by(f32::total_cmp);
        let mut distinct = sample.clone();
        distinct.dedup();
        let cuts = if distinct.len() <= max_bins {
            &distinct
        } else {
            &sample
        };
        let bins = max_bins.min(cuts.len());
        let mut edges: Vec<f32> = (1..bins)
            .map(|j| j * cuts.len() / bins)
            .map(|p| cuts[p - 1] + (cuts[p] - cuts[p - 1]) / 2.0)
            .collect();
        edges.dedup();
        if edges.last() == sample.last() {
            edges.pop();
        }
        Self { edges }
    }

    pub fn bin(&self, v: f32) -> u8 {
        if v.is_nan() {
            0
        } else {
            1 + self.edges.partition_point(|&e| e < v) as u8
        }
    }

    /// Number of bins including the missing one.
    pub(crate) fn n_bins(&self) -> usize {
        self.edges.len() + 2
    }
}
