//! Histograms on an NVIDIA GPU, with the feature `cuda`.
//!
//! The bins are copied once. For every leaf its windows go over, and its histogram comes back. The GPU
//! adds up integers, whose sum does not depend on the order of its threads.
//!
//! It only does columns that are constant within a window. `Strategy::Step` has a few others, which
//! stay on the CPU.

#[cfg(feature = "cuda")]
mod gpu;
#[cfg(feature = "cuda")]
pub(crate) use gpu::Gpu;

#[cfg(not(feature = "cuda"))]
mod absent;
#[cfg(not(feature = "cuda"))]
pub(crate) use absent::Gpu;

#[cfg(all(test, feature = "cuda"))]
mod tests;

use crate::grower::Cell;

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
    /// Windows times columns of the smallest leaf that is worth the trip.
    pub least: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            shared: 16 << 10,
            least: 4_000_000,
        }
    }
}
