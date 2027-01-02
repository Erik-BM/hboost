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
    /// The absolute error divided by the target's size, or by one for targets below one.
    Mape,
    Quantile(Vec<f32>),
    /// Targets are class numbers from 0; the trees add up to one score per class, and a softmax
    /// turns those into probabilities. One weight per class.
    Classes {
        loss: ClassLoss,
        weights: Vec<f32>,
    },
    /// Minus what a pay-as-bid offer earns. Targets and forecasts are logarithms of prices; the
    /// width of the sigmoid that stands for its acceptance.
    Bid(f32),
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
    /// The same with `-mu ln(1 - q)` for the probability `q` of the opposite direction, which grows
    /// without limit as the forecast gets surer of it.
    #[serde(rename = "wrong_side")]
    WrongSide(f32),
}

/// What early stopping watches on the evaluation data, measured on forecasts as `predict` gives
/// them, with the weights of the data alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    Mae,
    Mse,
    Rmse,
    /// The absolute error divided by the target's size, or by one for targets below one.
    Mape,
    Smape,
    /// The sum of the absolute errors over the sum of the sizes of the targets.
    Wape,
    /// The mean over quantiles of the pinball loss.
    Pinball,
    /// Twice the pinball losses, each weighted by the share of the levels that its quantile stands for.
    Crps,
    LogLoss,
    Brier,
    ErrorRate,
}

impl Metric {
    fn fits(self, objective: &Objective) -> bool {
        match self {
            Self::Pinball | Self::Crps => matches!(objective, Objective::Quantile(_)),
            Self::LogLoss | Self::Brier | Self::ErrorRate => objective.is_classes(),
            _ => !matches!(
                objective,
                Objective::Quantile(_) | Objective::Classes { .. } | Objective::Bid(_)
            ),
        }
    }
}

/// How a tree takes shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GrowPolicy {
    /// Always split the leaf that gains the most.
    Leafwise,
    /// Level by level, with one question for all leaves of a level. Leaves for which its answer
    /// would break a limit stay whole.
    Symmetric,
}

/// Depth of symmetric trees without a `max_depth`.
const SYMMETRIC_DEPTH: usize = 6;

fn all() -> f64 {
    1.0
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

/// Constant that the first tree starts from, one per output of a tree row. With a baseline it is a
/// deviation from that.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoostFrom {
    /// The best constant for the loss; for classes, the logarithms of their shares.
    #[default]
    Auto,
    Mean,
    Median,
    /// The most frequent value; of several, the one nearest to the median.
    Mode,
    Value(f32),
    /// Almost certain of the most common class.
    Majority,
    /// Almost certain of the least common class that occurs.
    Minority,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub objective: Objective,
    pub strategy: Strategy,
    pub n_estimators: usize,
    pub learning_rate: f32,
    pub grow_policy: GrowPolicy,
    /// 0 leaves it to `max_depth`; symmetric trees always do.
    pub max_leaves: usize,
    /// 0 means unlimited, or 6 for symmetric trees.
    pub max_depth: usize,
    pub min_samples_leaf: usize,
    /// Least sum of row weights in a leaf.
    pub min_leaf_weight: f64,
    /// Penalty on the absolute value of a leaf.
    pub lambda_l1: f64,
    pub lambda_l2: f64,
    pub min_split_gain: f64,
    pub max_bins: usize,
    pub subsample: f64,
    /// Consecutive windows drawn together; 0 picks enough to cover one horizon.
    pub subsample_block: usize,
    /// Weigh the blocks of every tree by random numbers `(-ln u)^t`; 0 keeps them equal.
    pub bagging_temperature: f64,
    /// Fraction of the columns drawn per tree.
    pub colsample: f64,
    /// Fraction of those drawn again for every split, or every level of a symmetric tree.
    pub colsample_split: f64,
    /// Fraction of all columns that a tree may split on in most rounds: of those drawn for it, the
    /// ones that gained the most so far, and a few others. 1 leaves out none.
    #[serde(default = "all")]
    pub colsample_gain: f64,
    /// Noise in the comparison of splits, relative to the spread of the gradients. It fades as the
    /// model grows.
    pub random_strength: f64,
    /// Gradient dimensions used for split search (1, 2, 4, 8 or 16). 0 picks 8 for trees of up to
    /// 8 outputs, which searches them exactly, and 4 for others.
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
    /// Fraction of a leaf's rows, at either end of its input, that a line stays flat for.
    #[serde(default)]
    pub line_trim: f64,
    /// Per input feature, whether forecasts may only rise (1) or only fall (-1) with it; 0 leaves
    /// it free. Empty means no constraints.
    pub monotone: Vec<i8>,
    /// The same per future feature.
    pub monotone_future: Vec<i8>,
    pub baseline: Baseline,
    #[serde(default)]
    pub boost_from: BoostFrom,
    /// Input feature that carries the history of each target; needed by `baseline`.
    pub target_features: Vec<usize>,
    /// Divide targets by their typical size, so that all count the same. Every `balance`-th target
    /// belongs to the same series and shares one size; 0 leaves the targets alone.
    #[serde(default)]
    pub balance: usize,
    /// Grow a tree per target in every round. The forecast of a target starts from that of the
    /// target before, so a tree of target `t` moves targets `t..`.
    #[serde(default)]
    pub chain: bool,
    /// With `chain`, whether every target may only lie above (1) or only below (-1) the one before.
    #[serde(default)]
    pub gap_sign: i8,
    /// Chance of every earlier round to be left out while the trees of a round are fitted (DART).
    /// 0 disables it.
    #[serde(default)]
    pub drop_rate: f32,
    /// The most rounds left out at once; 0 means no limit.
    #[serde(default = "default_max_drop")]
    pub max_drop: usize,
    /// 0 disables early stopping.
    pub early_stopping_rounds: usize,
    /// How much lower than the best the evaluation loss or metric must be for a round to count as the best one.
    #[serde(default)]
    pub tol: f64,
    /// Every target and quantile stops at its own best round, or every target for classes: later trees
    /// add nothing to it. Only with `early_stopping_rounds`.
    #[serde(default)]
    pub early_stopping_per_output: bool,
    /// What the evaluation data is judged by instead of the loss.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_metric: Option<Metric>,
    /// The rounds of every output, in the order of `Model::best_rounds`, without early stopping:
    /// later trees add nothing to it. Empty gives every output all rounds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rounds_per_output: Vec<usize>,
    pub seed: u64,
}

fn default_max_drop() -> usize {
    50
}

impl Default for Params {
    fn default() -> Self {
        Self {
            objective: Objective::L2,
            strategy: Strategy::Trajectory,
            n_estimators: 300,
            learning_rate: 0.05,
            grow_policy: GrowPolicy::Leafwise,
            max_leaves: 31,
            max_depth: 0,
            min_samples_leaf: 20,
            min_leaf_weight: 0.0,
            lambda_l1: 0.0,
            lambda_l2: 1.0,
            min_split_gain: 0.0,
            max_bins: 64,
            subsample: 1.0,
            subsample_block: 0,
            bagging_temperature: 0.0,
            colsample: 1.0,
            colsample_split: 1.0,
            colsample_gain: 1.0,
            random_strength: 0.0,
            sketch_dim: 4,
            lags: None,
            rolling_windows: vec![],
            rolling_stats: vec![Stat::Mean, Stat::Std],
            seasonal_lags: vec![],
            neighbors: (0, 0),
            extrapolate: false,
            linear_leaves: true,
            line_trim: 0.0,
            monotone: vec![],
            monotone_future: vec![],
            baseline: Baseline::None,
            boost_from: BoostFrom::Auto,
            target_features: vec![],
            balance: 0,
            chain: false,
            gap_sign: 0,
            drop_rate: 0.0,
            max_drop: default_max_drop(),
            early_stopping_rounds: 0,
            tol: 0.0,
            early_stopping_per_output: false,
            eval_metric: None,
            rounds_per_output: vec![],
            seed: 0,
        }
    }
}

impl Params {
    /// Levels of a symmetric tree.
    pub(crate) fn symmetric_depth(&self) -> usize {
        match self.max_depth {
            0 => SYMMETRIC_DEPTH,
            depth => depth,
        }
    }

    /// Leaves that a tree may have.
    pub(crate) fn leaf_limit(&self) -> usize {
        match self.max_leaves {
            0 => usize::MAX,
            n => n,
        }
    }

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
        if self.grow_policy == GrowPolicy::Symmetric {
            ensure!(
                self.max_depth <= 16,
                "symmetric trees can have a max_depth of at most 16"
            );
        } else {
            ensure!(
                self.max_leaves >= 2 || (self.max_leaves == 0 && self.max_depth > 0),
                "max_leaves must be at least 2, or 0 together with a max_depth"
            );
        }
        for (value, name) in [
            (self.lambda_l1, "lambda_l1"),
            (self.lambda_l2, "lambda_l2"),
            (self.min_leaf_weight, "min_leaf_weight"),
            (self.random_strength, "random_strength"),
            (self.bagging_temperature, "bagging_temperature"),
        ] {
            ensure!(
                value >= 0.0 && value.is_finite(),
                "{name} must be non-negative"
            );
        }
        ensure!(
            (2..=254).contains(&self.max_bins),
            "max_bins must be between 2 and 254"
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
            self.colsample_split > 0.0 && self.colsample_split <= 1.0,
            "colsample_split must be in (0, 1]"
        );
        ensure!(
            self.colsample_gain > 0.0 && self.colsample_gain <= 1.0,
            "colsample_gain must be in (0, 1]"
        );
        ensure!(
            (0.0..0.5).contains(&self.line_trim),
            "line_trim must be in [0, 0.5)"
        );
        ensure!(
            matches!(self.sketch_dim, 0 | 1 | 2 | 4 | 8 | 16),
            "sketch_dim must be 1, 2, 4, 8 or 16"
        );
        ensure!(
            self.eval_metric.is_none_or(|m| m.fits(&self.objective)),
            "eval_metric does not fit the objective"
        );
        // Both make later trees depend on values that stopping would take away.
        ensure!(
            self.tol >= 0.0 && self.tol.is_finite(),
            "tol must be a finite number from 0, got {}",
            self.tol
        );
        ensure!(
            !self.early_stopping_per_output || self.neighbors == (0, 0),
            "early_stopping_per_output cannot be used with neighbors"
        );
        ensure!(
            !self.early_stopping_per_output || !self.chain || k == 1,
            "early_stopping_per_output cannot be used with a chain of targets; set chain_targets=False"
        );
        // Later rounds rescale earlier trees, so a group's best round cannot be had back by silencing later ones.
        ensure!(
            !self.early_stopping_per_output || self.drop_rate == 0.0,
            "early_stopping_per_output cannot be used with drop_rate"
        );
        if !self.rounds_per_output.is_empty() {
            let q = match &self.objective {
                Objective::Classes { .. } => 1,
                other => other.n_quantiles(),
            };
            ensure!(
                self.rounds_per_output.len() == k * q,
                "rounds_per_output needs {} numbers, got {}",
                k * q,
                self.rounds_per_output.len()
            );
            ensure!(
                self.early_stopping_rounds == 0,
                "rounds_per_output takes the place of early stopping; set early_stopping_rounds=0"
            );
            ensure!(
                self.neighbors == (0, 0),
                "rounds_per_output cannot be used with neighbors"
            );
            ensure!(
                !self.chain || k == 1,
                "rounds_per_output cannot be used with a chain of targets; set chain_targets=False"
            );
            ensure!(
                self.drop_rate == 0.0,
                "rounds_per_output cannot be used with drop_rate"
            );
        }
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
            Objective::Bid(s) => ensure!(
                *s > 0.0 && *s < 1.0,
                "the smoothing of bids must be between 0 and 1"
            ),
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
                    !weights.is_empty(),
                    "classification needs at least one class"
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
                    ClassLoss::OppositePenalty(mu) | ClassLoss::WrongSide(mu) => {
                        ensure!(
                            weights.len() == 3,
                            "a penalty on the opposite direction needs three classes: down, flat and up"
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
                    matches!(
                        self.boost_from,
                        BoostFrom::Auto | BoostFrom::Majority | BoostFrom::Minority
                    ),
                    "classification can boost from auto, majority or minority"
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
        ensure!(
            self.objective.is_classes()
                || !matches!(self.boost_from, BoostFrom::Majority | BoostFrom::Minority),
            "boosting from the majority or minority needs classes"
        );
        if let BoostFrom::Value(v) = self.boost_from {
            ensure!(v.is_finite(), "boost_from must be finite");
        }
        if self.balance > 0 {
            ensure!(
                k.is_multiple_of(self.balance),
                "{k} targets cannot belong to {} series",
                self.balance
            );
            ensure!(
                !matches!(self.objective, Objective::Mape | Objective::Classes { .. }),
                "balancing needs a loss that depends on the size of the target, unlike mape"
            );
            ensure!(
                !matches!(self.objective, Objective::Bid(_)),
                "targets of bids are logarithms, which dividing by a size would spoil"
            );
        }
        ensure!(
            !self.chain || !self.objective.is_classes(),
            "classes have no order for a chain of targets to follow"
        );
        ensure!(
            matches!(self.gap_sign, -1..=1) && (self.gap_sign == 0 || self.chain),
            "gap_sign must be -1, 0 or 1, and needs a chain of targets"
        );
        ensure!(
            (0.0..1.0).contains(&self.drop_rate),
            "drop_rate must be at least 0 and below 1"
        );
        // Later trees read the forecasts of earlier rounds, which dropping changes.
        ensure!(
            self.drop_rate == 0.0 || self.neighbors == (0, 0),
            "drop_rate does not work with neighbors"
        );
        // Forecasts are cut off tree by tree, so a tree cannot be taken out again.
        ensure!(
            self.drop_rate == 0.0 || self.gap_sign == 0,
            "drop_rate does not work with nonnegative_gaps"
        );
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
            ensure!(
                w.len() == d.y.len(),
                "expected {} weights, got {}",
                d.y.len(),
                w.len()
            );
            ensure!(
                w.iter().all(|w| *w >= 0.0 && w.is_finite()),
                "weights must be non-negative"
            );
        }
        if let Some(init) = d.init {
            let n = d.x.n_samples * h * k * self.objective.n_quantiles();
            ensure!(
                init.len() == n,
                "expected {n} starting values, got {}",
                init.len()
            );
            ensure!(
                init.iter().all(|v| v.is_finite()),
                "starting values must be finite"
            );
            ensure!(
                self.baseline == Baseline::None,
                "starting values take the place of a baseline; use one of them"
            );
            ensure!(
                self.boost_from == BoostFrom::Auto,
                "starting values take the place of boost_from; use one of them"
            );
        }
        Ok(())
    }
}
