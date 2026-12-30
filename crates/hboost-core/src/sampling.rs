//! What is random about a tree: its rows, their weights, its columns and the sketch of the gradients.

use crate::data::Windows;
use crate::grower::Column;
use crate::params::Params;
use crate::rng::Rng;
use std::borrow::Cow;
use std::collections::HashMap;

/// What is drawn at random for one tree, and follows from that.
pub(crate) struct Draw<'a, const W: usize> {
    pub stage: usize,
    /// Weights of the windows; empty if all are equal.
    pub bag: Vec<f32>,
    pub hess: Cow<'a, [f32]>,
    pub projection: Vec<[f32; W]>,
    pub average: [f64; W],
    pub candidates: Candidates,
    /// How many of them to keep and the seed for choosing them; None to keep all.
    pub screen: Option<(usize, u64)>,
    pub noise: f64,
    pub seed: u64,
}

/// What the trees of one stage gained from every column so far.
pub(crate) type Gains = HashMap<Column, f64>;

/// The columns that a tree may split on.
pub(crate) struct Candidates {
    pub cols: Vec<Column>,
    pub n_bins: Vec<usize>,
    pub signs: Vec<i8>,
}

impl Candidates {
    /// `keep` of the columns: three quarters of them those that gained the most, the others
    /// drawn at random. Columns without any gain so far only get in at random.
    pub fn screen(&self, gains: &Gains, keep: usize, seed: u64) -> Self {
        let n = self.cols.len();
        let gained: Vec<f64> = (self.cols.iter())
            .map(|col| gains.get(col).copied().unwrap_or(0.0))
            .collect();
        let mut top: Vec<usize> = (0..n).filter(|&c| gained[c] > 0.0).collect();
        top.sort_by(|&a, &b| gained[b].total_cmp(&gained[a]));
        top.truncate((keep * 3 / 4).max(1));
        let mut kept = vec![false; n];
        top.iter().for_each(|&c| kept[c] = true);
        let others: Vec<usize> = (0..n).filter(|&c| !kept[c]).collect();
        for i in Rng::new(seed).choose(others.len(), keep - top.len()) {
            kept[others[i]] = true;
        }
        let kept: Vec<usize> = (0..n).filter(|&c| kept[c]).collect();
        Self {
            cols: kept.iter().map(|&c| self.cols[c]).collect(),
            n_bins: kept.iter().map(|&c| self.n_bins[c]).collect(),
            signs: kept.iter().map(|&c| self.signs[c]).collect(),
        }
    }
}

/// Maps `dims` gradient outputs onto `W` axes: the identity when they fit, random signs otherwise.
pub(crate) fn projection<const W: usize>(dims: usize, rng: &mut Rng) -> Vec<[f32; W]> {
    let scale = 1.0 / (W as f32).sqrt();
    (0..dims)
        .map(|d| {
            let bits = rng.next();
            std::array::from_fn(|k| match dims <= W {
                true => f32::from(d == k),
                false if bits >> k & 1 == 1 => scale,
                false => -scale,
            })
        })
        .collect()
}

/// Consecutive windows that are drawn together.
pub(crate) fn block(p: &Params, x: &Windows, horizon: usize) -> usize {
    match p.subsample_block {
        0 => horizon.div_ceil(x.stride),
        b => b,
    }
    .min(x.n_samples)
}

/// Random weights of the windows for one tree; empty if all are equal.
pub(crate) fn bag_weights(p: &Params, x: &Windows, horizon: usize, rng: &mut Rng) -> Vec<f32> {
    if p.bagging_temperature == 0.0 {
        return vec![];
    }
    let block = block(p, x, horizon);
    let shift = rng.below(block);
    let weights: Vec<f32> = (0..(x.n_samples + shift).div_ceil(block))
        .map(|_| (-rng.unit().ln()).powf(p.bagging_temperature) as f32)
        .collect();
    (0..x.n_samples)
        .map(|i| weights[(i + shift) / block])
        .collect()
}

/// Tree rows used for one tree: consecutive windows are drawn together, because overlapping
/// windows are near-duplicates and sampling them one by one would hardly decorrelate trees.
pub(crate) fn sample_rows(
    p: &Params,
    x: &Windows,
    horizon: usize,
    steps: usize,
    hess: &[f32],
    rng: &mut Rng,
) -> Vec<u32> {
    let n = x.n_samples;
    let mut keep = vec![p.subsample == 1.0; n];
    if p.subsample < 1.0 {
        let block = block(p, x, horizon);
        let shift = rng.below(block);
        let blocks = (n + shift).div_ceil(block);
        let k = ((p.subsample * blocks as f64).round() as usize).max(1);
        for b in rng.choose(blocks, k) {
            let range = (b * block).saturating_sub(shift)..((b + 1) * block - shift).min(n);
            keep[range].fill(true);
        }
    }
    kept_rows(&keep, steps, hess)
}

/// The rows of the kept windows that have a hessian. Without subsampling they are the same for every
/// tree of a stage, so they are built once.
pub(crate) fn kept_rows(keep: &[bool], steps: usize, hess: &[f32]) -> Vec<u32> {
    (0..keep.len() * steps)
        .filter(|&r| keep[r / steps] && hess[r] > 0.0)
        .map(|r| r as u32)
        .collect()
}
