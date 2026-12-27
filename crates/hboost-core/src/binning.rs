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
        sort(&mut sample);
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

/// `total_cmp` order, sorting integers that order like the floats, which is much quicker than
/// comparing floats.
fn sort(values: &mut [f32]) {
    // Flips the sign bit, and all others of negative numbers. `back` undoes it.
    let key = |v: f32| v.to_bits() ^ (((v.to_bits() as i32 >> 31) as u32) | 1 << 31);
    let back = |k: u32| k ^ (((!k as i32 >> 31) as u32) | 1 << 31);
    let mut keys: Vec<u32> = values.iter().map(|&v| key(v)).collect();
    keys.sort_unstable();
    for (v, k) in values.iter_mut().zip(keys) {
        *v = f32::from_bits(back(k));
    }
}
