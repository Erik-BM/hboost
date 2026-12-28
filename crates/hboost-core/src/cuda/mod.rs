//! Training on an NVIDIA GPU, with the feature `cuda`.
//!
//! `Trainer` does whole boosting rounds, for the parameters that `Model::fits_gpu` lists. For all others,
//! `Gpu` only does the histograms of large leaves: the bins are copied once, and for every leaf its
//! windows go over and its histogram comes back. That works for every parameter.
//!
//! Both add up integers in histograms, whose sum does not depend on the order of the threads. They only
//! do columns that are constant within a window. `Strategy::Step` has a few others.

#[cfg(feature = "cuda")]
mod clock;
#[cfg(feature = "cuda")]
mod gpu;
#[cfg(feature = "cuda")]
mod train;
#[cfg(feature = "cuda")]
pub(crate) use gpu::Gpu;
#[cfg(feature = "cuda")]
pub(crate) use train::Trainer;

#[cfg(not(feature = "cuda"))]
mod absent;
#[cfg(not(feature = "cuda"))]
pub(crate) use absent::{Gpu, Trainer};

#[cfg(all(test, feature = "cuda"))]
mod tests;

use crate::grower::{Cell, Table};
use crate::params::Objective;

/// The gradients and weights to add up.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) enum Values<'a, const W: usize> {
    /// Those of every window of the table, which are the same for all leaves of a tree.
    OfTree {
        grad: &'a [[f32; W]],
        hess: &'a [f32],
    },
    /// One cell for each window of the leaf.
    OfLeaf(&'a [Cell<W>]),
}

/// How the GPU does its work.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Tuning {
    /// Shared memory of a block in bytes, which decides how many columns it does.
    pub shared: usize,
    /// The same in whole rounds.
    pub shared_whole: usize,
    /// Windows times columns of the smallest leaf that is worth the trip.
    pub least: usize,
    /// The most threads that search the splits of one column. There is never more than one for every bin.
    pub searchers: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            shared: 16 << 10,
            shared_whole: 8 << 10,
            least: 4_000_000,
            searchers: 256,
        }
    }
}

/// What whole rounds on the GPU start from.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct Start<'a> {
    pub table: &'a Table,
    /// Of the sketch.
    pub width: usize,
    /// No column has more.
    pub max_bins: usize,
    pub objective: &'a Objective,
    pub y: &'a [f32],
    pub weight: Option<&'a [f32]>,
    pub pred: &'a [f32],
    /// One for every tree of a round.
    pub stages: Vec<Stage<'a>>,
}

/// What the trees of one stage are fitted to.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct Stage<'a> {
    /// The weight of every window.
    pub hess: &'a [f32],
    /// The same for the middle of lines, in which missing targets do not count; empty if all are equal.
    pub row_weight: Vec<f32>,
    /// Where the outputs of the tree are among those of a window.
    pub outputs: Vec<u32>,
    /// The tree adds to the outputs from this one on, over and over.
    pub first: usize,
}
