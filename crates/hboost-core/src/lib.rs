//! Gradient boosting for forecasting: `(N, T_in, F)` windows in, `(N, T_out, K)` horizons out.

// `ensure!` negates its condition on purpose: a NaN parameter must fail the check.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod binning;
mod booster;
mod channels;
mod cuda;
mod data;
mod dropout;
mod explain;
mod features;
mod grower;
mod leaves;
mod metric;
mod monotone;
mod objective;
mod params;
mod prepared;
mod rng;
mod sampling;
mod start;
mod targets;

pub use binning::Binner;
pub use booster::{fit, fit_prepared, Feature, FitData, Importance, Model, Progress};
#[cfg(feature = "cuda")]
pub use booster::{fit_on_gpu, fit_prepared_on_gpu, Failure};
pub use data::Windows;
pub use explain::Explanation;
pub use features::{Channel, Stat};
pub use metric::EvalUnits;
pub use params::{Baseline, BoostFrom, ClassLoss, GrowPolicy, Metric, Objective, Params, Strategy};
pub use prepared::Prepared;

/// Invalid input or parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

macro_rules! ensure {
    ($cond:expr, $($msg:tt)*) => {
        if !$cond {
            return Err($crate::Error(format!($($msg)*)).into());
        }
    };
}
pub(crate) use ensure;
