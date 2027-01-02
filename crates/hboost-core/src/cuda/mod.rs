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
mod code;
#[cfg(any(test, feature = "cuda"))]
mod cuts;
#[cfg(feature = "cuda")]
mod device;
#[cfg(feature = "cuda")]
mod eval;
#[cfg(any(test, feature = "cuda"))]
mod fold;
#[cfg(feature = "cuda")]
mod leaves;
#[cfg(feature = "cuda")]
mod train;
#[cfg(feature = "cuda")]
mod trainer;
#[cfg(feature = "cuda")]
pub(crate) use train::Kept;
#[cfg(feature = "cuda")]
pub(crate) use trainer::Trainer;

#[cfg(not(feature = "cuda"))]
mod absent;
#[cfg(not(feature = "cuda"))]
pub(crate) use absent::{Kept, Trainer};

#[cfg(all(test, feature = "cuda"))]
mod tests;

use crate::booster::{FitData, Model};
use crate::grower::Table;
use crate::metric::Judge;
use crate::targets::Targets;

/// The GPUs that train.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Gpus {
    All,
    /// Bit `i` stands for GPU `i`.
    These(u64),
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl Gpus {
    /// The first one without a list, and all of them for an empty one.
    pub fn of(numbers: Option<&[u32]>) -> Result<Self, String> {
        match numbers {
            None => Ok(Self::These(1)),
            Some([]) => Ok(Self::All),
            Some(numbers) => numbers
                .iter()
                .try_fold(0, |bits, &n| match 1u64.checked_shl(n) {
                    Some(bit) => Ok(bits | bit),
                    None => Err(format!("device can name GPUs up to 63, got {n}")),
                })
                .map(Self::These),
        }
    }
}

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
    pub gpus: Gpus,
    /// The parts of the rows on each GPU. Only tests make it more than one.
    pub parts: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            shared: 8 << 10,
            searchers: 256,
            tallies: 64 << 20,
            gpus: Gpus::These(1),
            parts: 1,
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
    /// The evaluation data, if the GPU is to judge the forecasts of it.
    pub eval: Option<EvalStart<'a>>,
}

/// What the evaluation on the GPU starts from.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct EvalStart<'a> {
    pub table: &'a Table,
    /// With balanced targets, as training has them.
    pub data: FitData<'a>,
    /// What it is judged by, if not by the loss.
    pub judge: Option<&'a Judge<'a>>,
    pub pred: &'a [f32],
    /// Whether groups of outputs stop on their own.
    pub per_output: bool,
}

/// What the evaluation data says after a round.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct Score {
    /// The loss or the metric of all outputs.
    pub all: f64,
    /// That of every group that stops on its own, and its weight; empty if none do.
    pub groups: Vec<(f64, f64)>,
}
