//! Training on an NVIDIA GPU, with the feature `cuda`.
//!
//! `Trainer` does whole boosting rounds, for every loss, strategy and parameter. The binned inputs, targets and
//! forecasts are copied once. From then on the CPU only decides: which leaf to split next, among the best
//! splits of every column, and what leaves hold, from sums over their rows.
//!
//! Histograms add up integers, whose sum does not depend on the order of the threads, and so do medians.

#[cfg(feature = "cuda")]
mod clock;
#[cfg(feature = "cuda")]
mod device;
#[cfg(feature = "cuda")]
mod leaves;
#[cfg(feature = "cuda")]
mod train;
#[cfg(feature = "cuda")]
pub(crate) use train::{Kept, Trainer};

#[cfg(not(feature = "cuda"))]
mod absent;
#[cfg(not(feature = "cuda"))]
pub(crate) use absent::{Kept, Trainer};

#[cfg(all(test, feature = "cuda"))]
mod tests;

use crate::booster::Model;
use crate::grower::Table;
use crate::targets::Targets;

/// How the GPU does its work.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Tuning {
    /// Shared memory of a block of histograms in bytes, which decides how many columns it does.
    pub shared: usize,
    /// The most threads that search the splits of one column. There is never more than one for every bin.
    pub searchers: usize,
    /// Memory for finding quantiles in bytes. Those that do not fit in come later.
    pub tallies: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            shared: 8 << 10,
            searchers: 256,
            tallies: 64 << 20,
        }
    }
}

/// What training starts from.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct Start<'a> {
    pub model: &'a Model,
    pub table: &'a Table,
    pub targets: &'a Targets<'a>,
    /// Of the sketch.
    pub width: usize,
    /// The weight of every row in the trees of each stage.
    pub hess: &'a [Vec<f32>],
    pub pred: &'a [f32],
    /// What the loss is divided by.
    pub total: f64,
    /// How many models there are besides the one that is wanted, each without a fold of the windows.
    pub folds: usize,
    /// What earlier trainings on the same table left on the GPU.
    pub kept: &'a Kept,
}
