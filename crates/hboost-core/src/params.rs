use crate::booster::FitData;
use crate::features::Stat;
use crate::{ensure, Result};
use serde::{Deserialize, Serialize};

/// What one row of a tree is, and therefore what one leaf holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Strategy {
    /// One row per window; a leaf holds the whole `T_out x K` trajectory.
    Trajectory,
    /// One row per (window, step); a leaf holds `K` values and splits may use step-aligned inputs.
    Step,
    /// One tree per step and round, with one row per window. The forecast of a step starts from
    /// that of the step before, so a tree of step `h` moves steps `h..` and sees no later input.
    Causal,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Objective {
    L2,
    L1,
    Huber(f32),
    Quantile(Vec<f32>),
    /// Targets are class numbers from 0; the trees add up to one score per class, and a softmax
    /// turns those into probabilities. One weight per class.
    Classes {
        loss: ClassLoss,
        weights: Vec<f32>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ClassLoss {
    /// `-ln p`, with `p` the probability of the true class.
    LogLoss,
    /// `-(1 - p)^gamma ln p`, which cares less about windows that are already right.
    Focal(f32),
    /// Down, flat and up. `-ln p`, plus `mu` times the probability of the opposite direction.
    #[serde(rename = "opposite_penalty")]
    OppositePenalty(f32),
}

/// Forecast computed from the window itself; the trees learn the deviation from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Baseline {
    None,
    Last,
    Mean,
    Seasonal(usize),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Params {
    pub objective: Objective,
    pub strategy: Strategy,
    pub n_estimators: usize,
    pub learning_rate: f32,
    pub max_leaves: usize,
    /// 0 means unlimited.
    pub max_depth: usize,
    pub min_samples_leaf: usize,
    pub lambda_l2: f64,
    pub min_split_gain: f64,
    pub max_bins: usize,
    pub subsample: f64,
    /// Consecutive windows drawn together; 0 picks enough to cover one horizon.
    pub subsample_block: usize,
    pub colsample: f64,
    /// Gradient dimensions used for split search (1, 2, 4, 8 or 16).
    pub sketch_dim: usize,
    /// Lags (0 = last observed step) usable in splits; `None` means all of them.
    pub lags: Option<Vec<usize>>,
    pub rolling_windows: Vec<usize>,
    pub rolling_stats: Vec<Stat>,
    /// Step strategy only: value observed at the same phase, this many steps apart.
    pub seasonal_lags: Vec<usize>,
    /// Step strategy only: how many steps before and after its own a tree row may look at in the
    /// forecast of the previous round.
    pub neighbors: (usize, usize),
    /// Let a leaf that reaches the outermost bin of an input continue as a line from that bin's
    /// edge, at most twice as far as the training rows it was fitted on.
    pub extrapolate: bool,
    /// Give every leaf a slope in one of the inputs it was split on.
    pub linear_leaves: bool,
    /// Per input feature, whether forecasts may only rise (1) or only fall (-1) with it; 0 leaves
    /// it free. Empty means no constraints.
    pub monotone: Vec<i8>,
    /// The same per future feature.
    pub monotone_future: Vec<i8>,
    pub baseline: Baseline,
    /// Input feature that carries the history of each target; needed by `baseline`.
    pub target_features: Vec<usize>,
    /// 0 disables early stopping.
    pub early_stopping_rounds: usize,
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            objective: Objective::L2,
            strategy: Strategy::Trajectory,
            n_estimators: 300,
            learning_rate: 0.05,
            max_leaves: 31,
            max_depth: 0,
            min_samples_leaf: 20,
            lambda_l2: 1.0,
            min_split_gain: 0.0,
            max_bins: 64,
            subsample: 1.0,
            subsample_block: 0,
            colsample: 1.0,
            sketch_dim: 4,
            lags: None,
            rolling_windows: vec![],
            rolling_stats: vec![Stat::Mean, Stat::Std],
            seasonal_lags: vec![],
            neighbors: (0, 0),
            extrapolate: false,
            linear_leaves: true,
            monotone: vec![],
            monotone_future: vec![],
            baseline: Baseline::None,
            target_features: vec![],
            early_stopping_rounds: 0,
            seed: 0,
        }
    }
}

impl Params {
    /// Whether any input is constrained.
    pub(crate) fn constrained(&self) -> bool {
        self.monotone
            .iter()
            .chain(&self.monotone_future)
            .any(|&s| s != 0)
    }

    pub(crate) fn validate(&self, d: &FitData) -> Result<()> {
        let (t, h, k) = (d.x.length, d.horizon, d.n_targets);
        ensure!(
            self.learning_rate > 0.0 && self.learning_rate.is_finite(),
            "learning_rate must be positive"
        );
        ensure!(self.max_leaves >= 2, "max_leaves must be at least 2");
        ensure!(
            (2..=254).contains(&self.max_bins),
            "max_bins must be between 2 and 254"
        );
        ensure!(
            self.lambda_l2 >= 0.0 && self.lambda_l2.is_finite(),
            "lambda_l2 must be non-negative"
        );
        ensure!(
            self.min_split_gain >= 0.0,
            "min_split_gain must be non-negative"
        );
        ensure!(
            self.subsample > 0.0 && self.subsample <= 1.0,
            "subsample must be in (0, 1]"
        );
        ensure!(
            self.colsample > 0.0 && self.colsample <= 1.0,
            "colsample must be in (0, 1]"
        );
        ensure!(
            matches!(self.sketch_dim, 1 | 2 | 4 | 8 | 16),
            "sketch_dim must be 1, 2, 4, 8 or 16"
        );
        if let Some(lags) = &self.lags {
            ensure!(
                lags.iter().all(|&l| l < t),
                "lags must be below the input length {t}"
            );
        }
        ensure!(
            self.rolling_windows.iter().all(|w| (2..=t).contains(w)),
            "rolling_windows must be between 2 and the input length {t}"
        );
        ensure!(
            !self.rolling_stats.contains(&Stat::Raw),
            "raw is not a rolling statistic"
        );
        ensure!(
            self.seasonal_lags.is_empty() || self.strategy == Strategy::Step,
            "seasonal_lags need strategy 'step'"
        );
        ensure!(
            self.seasonal_lags.iter().all(|s| (1..=t).contains(s)),
            "seasonal_lags must be between 1 and the input length {t}"
        );
        ensure!(
            self.neighbors == (0, 0) || self.strategy == Strategy::Step,
            "neighbors need strategy 'step'"
        );
        ensure!(
            self.neighbors.0 < h && self.neighbors.1 < h,
            "neighbors must be below the horizon {h}"
        );
        match &self.objective {
            Objective::Huber(delta) => {
                ensure!(
                    *delta > 0.0 && delta.is_finite(),
                    "the huber delta must be positive"
                )
            }
            Objective::Quantile(q) => ensure!(
                !q.is_empty()
                    && q.iter().all(|q| *q > 0.0 && *q < 1.0)
                    && q.windows(2).all(|w| w[0] < w[1]),
                "quantiles must be increasing and strictly between 0 and 1"
            ),
            Objective::Classes { loss, weights } => {
                ensure!(
                    weights.len() >= 2,
                    "classification needs at least two classes"
                );
                ensure!(
                    weights.iter().all(|w| *w > 0.0 && w.is_finite()),
                    "class weights must be positive"
                );
                match loss {
                    ClassLoss::LogLoss => {}
                    ClassLoss::Focal(gamma) => ensure!(
                        *gamma >= 0.0 && gamma.is_finite(),
                        "gamma must be non-negative"
                    ),
                    ClassLoss::OppositePenalty(mu) => {
                        ensure!(
                            weights.len() == 3,
                            "the opposite_penalty loss needs three classes: down, flat and up"
                        );
                        ensure!(*mu >= 0.0 && mu.is_finite(), "mu must be non-negative");
                    }
                }
                let n = weights.len() as f32;
                ensure!(
                    (d.y.iter()).all(|y| y.is_nan() || (*y >= 0.0 && *y < n && y.fract() == 0.0)),
                    "targets must be class numbers from 0 to {}",
                    n - 1.0
                );
                ensure!(
                    self.baseline == Baseline::None,
                    "classification does not support a baseline"
                );
                ensure!(
                    !self.constrained(),
                    "monotone constraints hold for scores, not for the probabilities of classes"
                );
            }
            _ => {}
        }
        if self.baseline != Baseline::None {
            ensure!(
                self.target_features.len() == k,
                "a baseline needs target_features: one input feature per target ({k})"
            );
            ensure!(
                self.target_features.iter().all(|&f| f < d.x.n_features),
                "target_features must be below the feature count {}",
                d.x.n_features
            );
        }
        let n_future = d.future.map_or(0, |f| f.n_features);
        for (signs, n, name) in [
            (&self.monotone, d.x.n_features, "monotone"),
            (&self.monotone_future, n_future, "monotone_future"),
        ] {
            ensure!(
                signs.is_empty() || signs.len() == n,
                "{name} needs one entry per feature ({n}), got {}",
                signs.len()
            );
            ensure!(
                signs.iter().all(|s| (-1..=1).contains(s)),
                "{name} may only hold -1, 0 and 1"
            );
        }
        ensure!(
            self.baseline == Baseline::None
                || (self.target_features.iter()).all(|&f| self.monotone.get(f) != Some(&-1)),
            "a baseline rises with the history of its target, which monotone forbids"
        );
        if let Baseline::Seasonal(s) = self.baseline {
            ensure!(
                (1..=t).contains(&s),
                "the baseline season must be between 1 and {t}"
            );
        }

        ensure!(h > 0 && k > 0, "horizon and target count must be positive");
        ensure!(
            d.y.len() == d.x.n_samples * h * k,
            "expected {} target values, got {}",
            d.x.n_samples * h * k,
            d.y.len()
        );
        ensure!(
            !d.y.iter().any(|v| v.is_infinite()),
            "targets must not contain infinities"
        );
        if let Some(w) = d.weight {
            ensure!(w.len() == d.x.n_samples, "expected one weight per window");
            ensure!(
                w.iter().all(|w| *w >= 0.0 && w.is_finite()),
                "weights must be non-negative"
            );
        }
        Ok(())
    }
}
