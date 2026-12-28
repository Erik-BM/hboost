use crate::binning::Binner;
use crate::cuda::{self, Gpu, Trainer, Tuning};
use crate::data::Windows;
use crate::features::{Channel, Stat};
use crate::grower::{
    seasonal_lag, split_inputs, step_bins, Cell, Column, Grower, Grown, Layout, Line, Node, Reach,
    Table, Tree,
};
use crate::monotone::enforce;
use crate::objective::{mode, softmax};
use crate::params::{Baseline, BoostFrom, Objective, Params, Strategy};
use crate::rng::Rng;
use crate::{ensure, Error, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Mutex;

#[derive(Clone, Copy)]
pub struct FitData<'a> {
    pub x: &'a Windows,
    pub future: Option<&'a Windows>,
    /// `(n_samples, horizon, n_targets)`, row-major; NaN entries are ignored.
    pub y: &'a [f32],
    /// What every target counts, laid out like `y`; all the same by default.
    pub weight: Option<&'a [f32]>,
    /// Where the forecast of every output starts, instead of a constant: one value per window,
    /// step, target and quantile or class, on the scale of the scores for classes.
    pub init: Option<&'a [f32]>,
    pub horizon: usize,
    pub n_targets: usize,
}

/// Loss after a boosting round.
#[derive(Debug, Clone, Copy)]
pub struct Progress {
    pub round: usize,
    pub train_loss: f64,
    pub eval_loss: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Feature {
    Past {
        feature: usize,
        stat: Stat,
        window: usize,
        lag: usize,
    },
    Seasonal {
        feature: usize,
        season: usize,
    },
    Step,
    Future {
        feature: usize,
        step: usize,
    },
    FutureAligned {
        feature: usize,
    },
    /// The forecast of the previous round, `offset` steps away.
    Forecast {
        output: usize,
        offset: i32,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct Importance {
    #[serde(flatten)]
    pub feature: Feature,
    pub gain: f64,
    pub splits: usize,
}

/// The values of a leaf, and its line with slopes.
pub(crate) type LeafFit = (Vec<f32>, Option<(Line, Vec<f32>)>);

/// Blocks of consecutive training windows. The forecasts that `neighbors` read in training leave
/// out the reader's own block: a forecast fitted to a window gives away part of what the window's
/// other steps have in common, which it cannot do for new data.
const FOLDS: usize = 5;

/// With `colsample_gain`, every how many rounds trees may split on all columns again. The first one
/// is such a round, since nothing is known before it.
const FULL_ROUND_EVERY: usize = 10;

/// Rows that a line needs.
pub(crate) const MIN_LINE_ROWS: usize = 5;

/// Values examined per set of bin edges.
const BIN_SAMPLE: usize = 200_000;

/// A channel with its bin edges, one set per phase of the training stride.
///
/// With stride `k`, a given lag only ever reads buffer rows of one phase modulo `k`. When a
/// window is taken every 24 hours, each lag is tied to one hour of the day, and that hour
/// deserves edges of its own. Columns that move with the forecast step cross phases and need
/// edges that mean the same everywhere, i.e. a single set.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BinnedChannel {
    channel: Channel,
    binners: Vec<Binner>,
}

impl BinnedChannel {
    fn fit(channel: Channel, x: &Windows, phases: usize, params: &Params) -> Self {
        let values = channel.compute(x);
        let fit_phase = |phase: usize| {
            let offsets: Vec<usize> = (channel.window - 1..x.length)
                .filter(|o| o % phases == phase)
                .collect();
            let total = x.n_samples * offsets.len();
            // Sample (window, offset) pairs rather than buffer rows, so that every value counts
            // as often as the trees will see it.
            let pick = |j: usize| values[j / offsets.len() * x.stride + offsets[j % offsets.len()]];
            let sample = if total <= BIN_SAMPLE {
                (0..total).map(pick).collect()
            } else {
                let mut rng = Rng::new(params.seed);
                (0..BIN_SAMPLE).map(|_| pick(rng.below(total))).collect()
            };
            Binner::fit(sample, params.max_bins)
        };
        Self {
            channel,
            binners: (0..phases).into_par_iter().map(fit_phase).collect(),
        }
    }

    /// The channel's values and their bins. `x` must have a stride that keeps phases apart, see
    /// `aligned`.
    fn apply(&self, x: &Windows) -> (Vec<u8>, Vec<f32>) {
        let values = self.channel.compute(x);
        // Rows cycle through the phases from the start of every stride.
        let bins = values
            .chunks(x.stride)
            .flat_map(|row| row.iter().zip(self.binners.iter().cycle()))
            .map(|(&v, binner)| binner.bin(v))
            .collect();
        (bins, values)
    }

    /// Bin count of the column that reads window offset `offset`.
    fn n_bins(&self, offset: usize) -> usize {
        self.binners[offset % self.binners.len()].n_bins()
    }
}

/// What the trees of one stage gained from every column so far.
type Gains = HashMap<Column, f64>;

/// The columns that a tree may split on.
struct Candidates {
    cols: Vec<Column>,
    n_bins: Vec<usize>,
    signs: Vec<i8>,
}

impl Candidates {
    /// `keep` of the columns: three quarters of them those that gained the most, the others
    /// drawn at random. Columns without any gain so far only get in at random.
    fn screen(&self, gains: &Gains, keep: usize, seed: u64) -> Self {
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

/// Channels that some tree splits on.
struct Used {
    past: Vec<bool>,
    future: Vec<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub(crate) params: Params,
    length: usize,
    n_features: usize,
    n_future: usize,
    horizon: usize,
    pub(crate) n_targets: usize,
    /// Raw channels first, then rolling ones, then raw ones again with a single set of edges
    /// for seasonal columns (from `seasonal_from` on; the first ones if they already qualify).
    past: Vec<BinnedChannel>,
    seasonal_from: usize,
    future: Vec<BinnedChannel>,
    /// Constant per output of a tree row, added to the baseline.
    bias: Vec<f32>,
    /// Round by round, `trees_per_round` each.
    pub(crate) trees: Vec<Tree>,
    /// With `neighbors`, the bins of each output's forecast before every round.
    forecast_bins: Vec<Vec<Binner>>,
    /// Whether every forecast needs starting values.
    needs_init: bool,
    /// With `balance`, what every target is divided by before the trees see it.
    #[serde(default)]
    sizes: Vec<f32>,
}

/// Why there is no model.
#[derive(Debug, Clone, PartialEq)]
pub enum Failure {
    Invalid(Error),
    /// No GPU can be used, or it failed during training.
    Gpu(String),
}

impl From<Error> for Failure {
    fn from(e: Error) -> Self {
        Self::Invalid(e)
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(e) => e.fmt(f),
            Self::Gpu(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for Failure {}

/// Train a model. `on_round` runs after every round; returning `false` stops training.
pub fn fit(
    params: &Params,
    train: &FitData,
    eval: Option<&FitData>,
    on_round: &mut dyn FnMut(Progress) -> bool,
) -> Result<Model> {
    fit_with(params, train, eval, on_round, None).map_err(|e| match e {
        Failure::Invalid(e) => e,
        Failure::Gpu(e) => Error(e),
    })
}

/// Like `fit`, with the histograms of large leaves done by the first NVIDIA GPU. The model may differ
/// slightly, but is the same every time.
#[cfg(feature = "cuda")]
pub fn fit_on_gpu(
    params: &Params,
    train: &FitData,
    eval: Option<&FitData>,
    on_round: &mut dyn FnMut(Progress) -> bool,
) -> std::result::Result<Model, Failure> {
    fit_with(params, train, eval, on_round, Some(Tuning::default()))
}

/// Trains on the GPU if it is told how to use it.
pub(crate) fn fit_with(
    params: &Params,
    train: &FitData,
    eval: Option<&FitData>,
    on_round: &mut dyn FnMut(Progress) -> bool,
    gpu: Option<Tuning>,
) -> std::result::Result<Model, Failure> {
    params.validate(train)?;
    let mut model = Model::prepare(params, train)?;
    if let Some(e) = eval {
        params.validate(e)?;
    }
    let (mut y, mut eval_y) = (vec![], vec![]);
    let train = &model.balanced(train, &mut y);
    let eval = eval.map(|e| model.balanced(e, &mut eval_y));
    let eval = eval.as_ref();
    if params.balance > 0 {
        model.bias = model.fit_bias(train)?;
    }
    if let Some(e) = eval {
        ensure!(
            e.horizon == train.horizon && e.n_targets == train.n_targets,
            "eval targets differ in shape from training"
        );
        model.check_inputs(e.x, e.future)?;
        ensure!(
            e.init.is_some() == train.init.is_some(),
            "starting values are needed for both training and evaluation data, or for neither"
        );
        // Without a score, no round would count as the best one.
        ensure!(
            params.early_stopping_rounds == 0 || !model.loss(e, &model.start(e.x, e.init)).is_nan(),
            "every evaluation target is missing or has zero weight, but early stopping needs some"
        );
    }
    ensure!(
        params.early_stopping_rounds == 0 || eval.is_some(),
        "early stopping needs evaluation data"
    );
    match params
        .sketch_dim
        .min(model.leaf_outputs().next_power_of_two())
    {
        1 => model.boost::<1>(train, eval, on_round, gpu),
        2 => model.boost::<2>(train, eval, on_round, gpu),
        4 => model.boost::<4>(train, eval, on_round, gpu),
        8 => model.boost::<8>(train, eval, on_round, gpu),
        _ => model.boost::<16>(train, eval, on_round, gpu),
    }
    .map_err(Failure::Gpu)?;
    Ok(model)
}

impl Model {
    /// Everything that precedes the first tree: bins and the constant forecast.
    fn prepare(params: &Params, d: &FitData) -> Result<Self> {
        if let Some(f) = d.future {
            check_future(f, d.x, d.horizon)?;
        }
        let raw = |feature| Channel {
            feature,
            stat: Stat::Raw,
            window: 1,
        };
        let mut channels: Vec<Channel> = (0..d.x.n_features).map(raw).collect();
        for &window in &params.rolling_windows {
            for &stat in &params.rolling_stats {
                channels.extend((0..d.x.n_features).map(|feature| Channel {
                    feature,
                    stat,
                    window,
                }));
            }
        }
        let mut past: Vec<BinnedChannel> = channels
            .into_par_iter()
            .map(|c| BinnedChannel::fit(c, d.x, d.x.stride, params))
            .collect();
        let mut seasonal_from = 0;
        if !params.seasonal_lags.is_empty() && d.x.stride > 1 {
            seasonal_from = past.len();
            past.extend((0..d.x.n_features).map(|f| BinnedChannel::fit(raw(f), d.x, 1, params)));
        }
        let future = d.future.map_or(vec![], |f| {
            let phases = if params.strategy == Strategy::Step {
                1
            } else {
                f.stride
            };
            (0..f.n_features)
                .map(|c| BinnedChannel::fit(raw(c), f, phases, params))
                .collect()
        });
        let mut model = Self {
            params: params.clone(),
            length: d.x.length,
            n_features: d.x.n_features,
            n_future: future.len(),
            horizon: d.horizon,
            n_targets: d.n_targets,
            past,
            seasonal_from,
            future,
            bias: vec![],
            trees: vec![],
            forecast_bins: vec![],
            needs_init: d.init.is_some(),
            sizes: vec![],
        };
        model.bias = model.fit_bias(d)?;
        if params.balance > 0 {
            model.sizes = model.fit_sizes(d);
        }
        Ok(model)
    }

    pub(crate) fn n_quantiles(&self) -> usize {
        self.params.objective.n_quantiles()
    }

    /// Outputs per window.
    pub(crate) fn outputs(&self) -> usize {
        self.horizon * self.n_targets * self.n_quantiles()
    }

    /// Tree rows per window.
    pub(crate) fn rows_per_window(&self) -> usize {
        match self.params.strategy {
            Strategy::Trajectory | Strategy::Causal => 1,
            Strategy::Step => self.horizon,
        }
    }

    /// Outputs per tree row.
    pub(crate) fn row_outputs(&self) -> usize {
        self.outputs() / self.rows_per_window()
    }

    /// Bin edges for the forecast `pred`, one set per output of a row.
    fn bin_forecasts(&self, pred: &[f32]) -> Vec<Binner> {
        let outputs = self.row_outputs();
        let every = (pred.len() / outputs).div_ceil(BIN_SAMPLE);
        (0..outputs)
            .map(|o| {
                let sample = pred.iter().skip(o).step_by(outputs * every).copied();
                Binner::fit(sample.collect(), self.params.max_bins)
            })
            .collect()
    }

    pub(crate) fn trees_per_round(&self) -> usize {
        let steps = match self.params.strategy {
            Strategy::Causal => self.horizon,
            _ => 1,
        };
        steps * if self.params.chain { self.n_targets } else { 1 }
    }

    /// Outputs that one tree predicts per row, i.e. the size of a leaf.
    pub(crate) fn leaf_outputs(&self) -> usize {
        self.row_outputs() / self.trees_per_round()
    }

    /// First step and first target that the `stage`-th tree of a round predicts.
    pub(crate) fn stage_start(&self, stage: usize) -> (usize, usize) {
        match (self.params.strategy, self.params.chain) {
            (Strategy::Causal, true) => (stage / self.n_targets, stage % self.n_targets),
            (Strategy::Causal, false) => (stage, 0),
            (_, true) => (0, stage),
            (_, false) => (0, 0),
        }
    }

    /// Where the targets that the `stage`-th tree of a round predicts are among those of a row.
    fn stage_targets(&self, stage: usize) -> Vec<usize> {
        let (step, target) = self.stage_start(stage);
        let every = if self.params.chain { self.n_targets } else { 1 };
        (0..self.leaf_outputs() / self.n_quantiles())
            .map(|i| step * self.n_targets + target + i * every)
            .collect()
    }

    /// What a change of target `from` is for target `to`, each in units of its own size.
    pub(crate) fn exchange(&self, from: usize, to: usize) -> f32 {
        match self.sizes.is_empty() {
            true => 1.0,
            false => self.sizes[from] / self.sizes[to],
        }
    }

    /// `value` of target `t`, moved to the allowed side of the target `before` it.
    fn beyond(&self, t: usize, value: f32, before: f32) -> f32 {
        let limit = before * self.exchange(t - 1, t);
        match self.params.gap_sign {
            1 => value.max(limit),
            -1 => value.min(limit),
            _ => value,
        }
    }

    /// Adds `trees`, all of them the `stage`-th tree of their round, to `pred`. With a `gap_sign`
    /// that has to happen one tree at a time.
    fn add_stage(&self, table: &Table, trees: &[&Tree], stage: usize, pred: &mut [f32]) {
        let (dims, width) = (self.leaf_outputs(), self.row_outputs());
        if dims == width {
            return table.add_trees(trees, dims, pred);
        }
        debug_assert!(self.params.gap_sign == 0 || trees.len() <= 1);
        let mut change = vec![0.0; pred.len() / width * dims];
        table.add_trees(trees, dims, &mut change);
        let (k, nq, chain) = (self.n_targets, self.n_quantiles(), self.params.chain);
        let (first, target) = self.stage_start(stage);
        let causal = self.params.strategy == Strategy::Causal;
        let rates: Vec<f32> = (target..k).map(|t| self.exchange(target, t)).collect();
        pred.par_chunks_mut(width)
            .zip(change.par_chunks(dims))
            .with_min_len(256)
            .for_each(|(row, change)| {
                let steps = row.chunks_exact_mut(k * nq).enumerate().skip(first);
                for (s, step) in steps {
                    // Later steps start from this one.
                    let change = match (causal, chain) {
                        (false, true) => &change[s * nq..][..nq],
                        _ => change,
                    };
                    if !chain {
                        step.iter_mut().zip(change).for_each(|(p, c)| *p += c);
                        continue;
                    }
                    for (q, &c) in change.iter().enumerate() {
                        if target > 0 && self.params.gap_sign != 0 && self.params.constrained() {
                            // What is cut off here depends on where this target was, and passing that
                            // on could move later ones against a constraint. So each is cut off by itself.
                            for (t, rate) in (target..k).zip(&rates) {
                                let at = t * nq + q;
                                step[at] = self.beyond(t, step[at] + c * rate, step[at - nq]);
                            }
                            continue;
                        }
                        let old = step[target * nq + q];
                        let mut c = c;
                        if target > 0 && self.params.gap_sign != 0 {
                            c = self.beyond(target, old + c, step[(target - 1) * nq + q]) - old;
                        }
                        // Later targets start from this one.
                        for (i, rate) in rates.iter().enumerate() {
                            step[(target + i) * nq + q] += c * rate;
                        }
                    }
                }
            });
    }

    /// Constant per tree-row output that the trees start from. Under `Strategy::Step` that is one
    /// value for all steps: a mean per step would hide the daily shape that same-phase lags explain
    /// directly.
    fn fit_bias(&self, d: &FitData) -> Result<Vec<f32>> {
        let (nq, dims) = (self.n_quantiles(), self.row_outputs());
        let (y_dims, steps) = (dims / nq, self.rows_per_window());
        let base = self.baseline(d.x);
        // For classes, the logarithm of their shares; none may be so rare that it cannot recover.
        let share = |o: usize| {
            let Objective::Classes { weights, .. } = &self.params.objective else {
                unreachable!();
            };
            let mut counts = vec![0.0; nq]; // Without the weights of the classes.
            for r in 0..d.x.n_samples * steps {
                let at = r * y_dims + o / nq;
                let y = d.y[at];
                if !y.is_nan() {
                    counts[y as usize] += d.weight.map_or(1.0, |w| w[at]) as f64;
                }
            }
            let class = o % nq;
            let seen = || (0..nq).filter(|&c| counts[c] > 0.0);
            // The first of several.
            let favoured = match self.params.boost_from {
                BoostFrom::Majority => seen()
                    .rev()
                    .max_by(|&a, &b| counts[a].total_cmp(&counts[b])),
                BoostFrom::Minority => seen().min_by(|&a, &b| counts[a].total_cmp(&counts[b])),
                _ => None,
            };
            let weighted = |c: usize| counts[c] * weights[c] as f64;
            let total = (0..nq).map(weighted).sum::<f64>();
            let own = match favoured {
                Some(c) => f64::from(c == class) * total,
                None => weighted(class),
            };
            match total > 0.0 {
                true => ((own / total).max(1e-3).ln(), total),
                false => (0.0, 0.0),
            }
        };
        let fitted: Vec<(f64, f64)> = (0..dims)
            .into_par_iter()
            .map(|o| {
                if self.params.objective.is_classes() {
                    return share(o);
                }
                let mut res: Vec<(f32, f32)> = (0..d.x.n_samples * steps)
                    .map(|r| r * y_dims + o / nq)
                    .filter(|&at| !d.y[at].is_nan())
                    .map(|at| {
                        let w = d.weight.map_or(1.0, |w| w[at]);
                        let counts = match self.params.boost_from {
                            BoostFrom::Auto => self.params.objective.importance(d.y[at]),
                            _ => 1.0,
                        };
                        (d.y[at] - base[at], w * counts)
                    })
                    .collect();
                match self.params.boost_from {
                    BoostFrom::Mean => Objective::L2.best_constant(0, &mut res),
                    BoostFrom::Median => Objective::L1.best_constant(0, &mut res),
                    BoostFrom::Mode => mode(&mut res),
                    // For a given value only the total weight matters.
                    _ => self.params.objective.center(o % nq, &mut res),
                }
            })
            .collect();
        ensure!(
            fitted.iter().any(|b| b.1 > 0.0),
            "every target is missing or has zero weight"
        );
        if d.init.is_some() {
            return Ok(vec![0.0; dims]);
        }
        if let BoostFrom::Value(v) = self.params.boost_from {
            let mut bias = vec![v; dims];
            self.resize(&mut bias, nq, |v, size| v / size);
            return Ok(bias);
        }
        let mut bias: Vec<f32> = fitted.iter().map(|b| b.0 as f32).collect();
        // A step without targets has nothing to add to the step before, nor a target to the one
        // before. With both, a target keeps the gap that it had one step earlier.
        let (k, causal) = (self.n_targets, self.params.strategy == Strategy::Causal);
        for o in (0..dims).filter(|&o| fitted[o].1 <= 0.0) {
            let (target, step) = (o / nq % k, k * nq);
            let earlier = causal && o >= step;
            if self.params.chain && target > 0 {
                let rate = self.exchange(target - 1, target);
                let gap = match earlier {
                    true => bias[o - step] - bias[o - step - nq] * rate,
                    false => 0.0,
                };
                bias[o] = bias[o - nq] * rate + gap;
            } else if earlier {
                bias[o] = bias[o - step];
            }
        }
        Ok(bias)
    }

    /// How far each target usually is from where its forecast starts, relative to the others.
    fn fit_sizes(&self, d: &FitData) -> Vec<f32> {
        let (k, nq, series) = (self.n_targets, self.n_quantiles(), self.params.balance);
        let mut sums = vec![(0.0, 0.0, 0.0); series];
        for (p, start) in self.start(d.x, d.init).into_iter().enumerate() {
            let y = d.y[p / nq];
            if !y.is_nan() {
                let w = d.weight.map_or(1.0, |w| w[p / nq]) as f64;
                let (far, level, total) = &mut sums[p / nq % k % series];
                *far += w * (y - start).abs() as f64;
                *level += w * y.abs() as f64;
                *total += w;
            }
        }
        // What rounding leaves of a constant target is no size.
        let known =
            |(far, level, total): (f64, f64, f64)| (far > 1e-6 * level).then(|| far / total);
        let sizes: Vec<Option<f64>> = sums.into_iter().map(known).collect();
        let seen = sizes.iter().flatten();
        let mean = seen.clone().sum::<f64>() / seen.count() as f64;
        (0..k)
            .map(|t| sizes[t % series].map_or(1.0, |s| (s / mean) as f32))
            .collect()
    }

    /// `d` with every target divided by its size; `y` holds them.
    fn balanced<'a>(&self, d: &FitData<'a>, y: &'a mut Vec<f32>) -> FitData<'a> {
        if self.sizes.is_empty() {
            return *d;
        }
        y.extend_from_slice(d.y);
        self.resize(y, 1, |y, size| y / size);
        FitData { y, ..*d }
    }

    /// `change`s every value, `per` of them for each target, by the size of its target.
    pub(crate) fn resize(&self, values: &mut [f32], per: usize, change: impl Fn(f32, f32) -> f32) {
        if !self.sizes.is_empty() {
            for (at, v) in values.iter_mut().enumerate() {
                *v = change(*v, self.sizes[at / per % self.n_targets]);
            }
        }
    }

    /// Window-based forecast per (window, step, target); zeros without a baseline.
    fn baseline(&self, x: &Windows) -> Vec<f32> {
        let (h, k) = (self.horizon, self.n_targets);
        let mut out = vec![0.0; x.n_samples * h * k];
        if self.params.baseline == Baseline::None {
            return out;
        }
        out.par_chunks_mut(h * k).enumerate().for_each(|(i, out)| {
            for (t, &feature) in self.params.target_features.iter().enumerate() {
                let end = x.end(i);
                // Latest first.
                let seen = || {
                    (0..x.length)
                        .map(|lag| x.at(end - lag, feature))
                        .filter(|v| !v.is_nan())
                };
                let mean = || {
                    let n = seen().count().max(1) as f64;
                    (seen().map(|v| v as f64).sum::<f64>() / n) as f32
                };
                match self.params.baseline {
                    Baseline::None => {}
                    Baseline::Last => {
                        let v = seen().next().unwrap_or(0.0);
                        (0..h).for_each(|s| out[s * k + t] = v);
                    }
                    Baseline::Mean => {
                        let v = mean();
                        (0..h).for_each(|s| out[s * k + t] = v);
                    }
                    Baseline::Seasonal(season) => {
                        for s in 0..h {
                            out[s * k + t] = (seasonal_lag(s, season)..x.length)
                                .step_by(season)
                                .map(|lag| x.at(end - lag, feature))
                                .find(|v| !v.is_nan())
                                .unwrap_or_else(mean);
                        }
                    }
                }
            }
        });
        self.resize(&mut out, 1, |v, size| v / size);
        out
    }

    /// Forecast before any tree, one value per (window, step, target, quantile).
    pub(crate) fn start(&self, x: &Windows, init: Option<&[f32]>) -> Vec<f32> {
        if let Some(init) = init {
            let mut init = init.to_vec();
            self.resize(&mut init, self.n_quantiles(), |v, size| v / size);
            self.keep_gaps(&mut init);
            return init;
        }
        let (base, nq, outputs) = (self.baseline(x), self.n_quantiles(), self.outputs());
        let mut start = (0..x.n_samples * outputs)
            .into_par_iter()
            .with_min_len(4096)
            .map(|p| base[p / nq] + self.bias[p % self.bias.len()])
            .collect::<Vec<f32>>();
        self.keep_gaps(&mut start);
        start
    }

    /// Moves targets that are on the wrong side of the one before next to it.
    fn keep_gaps(&self, pred: &mut [f32]) {
        let nq = self.n_quantiles();
        if self.params.gap_sign != 0 {
            pred.par_chunks_mut(self.n_targets * nq)
                .with_min_len(1024)
                .for_each(|step| {
                    for at in nq..step.len() {
                        step[at] = self.beyond(at / nq, step[at], step[at - nq]);
                    }
                });
        }
    }

    /// Bin the inputs and lay out tree rows. Channels not in `only` are skipped.
    fn table(&self, x: &Windows, future: Option<&Windows>, only: Option<&Used>) -> Table {
        let x = &*aligned(x, &self.past);
        let future = future.map(|f| aligned(f, &self.future));
        let future = future.as_deref();
        // Lines read the values behind the bins.
        let lines = self.params.extrapolate || self.params.linear_leaves;
        let apply = |channels: &[BinnedChannel], w: &Windows, used: Option<&[bool]>| {
            channels
                .par_iter()
                .enumerate()
                .map(|(c, b)| {
                    used.is_none_or(|u| u[c]).then(|| {
                        let (bins, values) = b.apply(w);
                        (bins, if lines { values } else { vec![] })
                    })
                })
                .collect()
        };
        let layout = Layout {
            x,
            future,
            horizon: self.horizon,
            rows_per_window: self.rows_per_window(),
            seasons: &self.params.seasonal_lags,
            neighbors: self.params.neighbors,
            outputs: self.row_outputs(),
        };
        Table::new(
            layout,
            apply(&self.past, x, only.map(|o| &o.past[..])),
            future.map_or(vec![], |f| {
                apply(&self.future, f, only.map(|o| &o.future[..]))
            }),
        )
    }

    /// The inputs that a leaf split on `inputs` may follow a line in: every one of them once, or
    /// each of its open ends, with whether that is the upper one.
    pub(crate) fn line_inputs(&self, inputs: Vec<Reach>) -> Vec<(Reach, Option<bool>)> {
        let linear = self.params.linear_leaves;
        let ends = |i: Reach| match linear {
            true => vec![(i, None)],
            false => [(false, i.open_below), (true, i.open_above)]
                .into_iter()
                .filter(|end| end.1)
                .map(|end| (i, Some(end.0)))
                .collect(),
        };
        inputs
            .into_iter()
            .filter(|i| !matches!(i.col, Column::Step | Column::Forecast { .. }))
            .flat_map(ends)
            .collect()
    }

    /// A line in `input` without its range. With `edge` it only covers the outermost bin on that side.
    pub(crate) fn open_line(&self, input: Reach, edge: Option<bool>) -> Option<Line> {
        let mut line = Line {
            col: input.col,
            from: f32::MIN,
            above: true,
            range: (f32::MIN, f32::MAX),
            middle: 0.0,
        };
        if let Some(above) = edge {
            line.above = above;
            line.from = self.outermost(input.col, above)?;
        }
        Some(line)
    }

    /// Makes a line in `input` reach from the value `low` to `high`. In an outermost bin it may leave
    /// that range, by as much as that reaches into the bin.
    pub(crate) fn stretch(&self, line: &mut Line, input: Reach, low: f32, high: f32) {
        let beyond = |v: f32, above: bool, open: bool| {
            let from = self.outermost(input.col, above);
            let from = from.filter(|&e| self.params.extrapolate && open && (v > e) == above);
            from.map_or(v, |e| v + (v - e))
        };
        line.range = (
            beyond(low, false, input.open_below),
            beyond(high, true, input.open_above),
        );
    }

    /// Makes a line cross the leaf's constant value at `middle`.
    pub(crate) fn center(&self, line: &mut Line, edge: Option<bool>, middle: f32) {
        line.middle = middle;
        // The rest of the leaf stays constant, so a line that starts at the bin's edge must not
        // step back there.
        let sign = self.sign(line.col);
        match edge {
            Some(true) if sign != 0 => line.range.0 = line.middle,
            Some(false) if sign != 0 => line.range.1 = line.middle,
            _ => {}
        }
    }

    /// The line of a leaf in `input`, given the values of its rows, before a slope is fitted.
    fn place_line(&self, input: Reach, edge: Option<bool>, values: &[f32]) -> Option<Line> {
        let mut line = self.open_line(input, edge)?;
        let covered = || values.iter().copied().filter(|&v| line.applies(v));
        let n = covered().count();
        if n < MIN_LINE_ROWS {
            return None;
        }
        // The line reaches the most extreme rows that are not trimmed.
        let (low, high) = match (n as f64 * self.params.line_trim) as usize {
            0 => (
                covered().fold(f32::MAX, f32::min),
                covered().fold(f32::MIN, f32::max),
            ),
            trimmed => {
                let mut covered: Vec<f32> = covered().collect();
                let mut nth = |i| *covered.select_nth_unstable_by(i, f32::total_cmp).1;
                (nth(trimmed), nth(n - 1 - trimmed))
            }
        };
        self.stretch(&mut line, input, low, high);
        Some(line)
    }

    /// Where the outermost bin of an input starts, seen from the inside.
    fn outermost(&self, col: Column, above: bool) -> Option<f32> {
        let edges = |b: &BinnedChannel, offset: usize| {
            let edges = &b.binners[offset % b.binners.len()].edges;
            if above { edges.last() } else { edges.first() }.copied()
        };
        match col {
            Column::Past { channel, lag } => {
                edges(&self.past[channel as usize], self.length - 1 - lag as usize)
            }
            Column::Seasonal { channel, .. } => edges(&self.past[channel as usize], 0),
            Column::Future { feature, step } => {
                edges(&self.future[feature as usize], step as usize)
            }
            Column::FutureAligned { feature } => edges(&self.future[feature as usize], 0),
            Column::Step | Column::Forecast { .. } => None,
        }
    }

    /// How much of a leaf's best constant is left by `lambda_l2`, given the weight of its rows.
    pub(crate) fn shrink(&self, h: f64) -> f64 {
        if h > 0.0 {
            h / (h + self.params.lambda_l2)
        } else {
            0.0
        }
    }

    /// The slope that a leaf gets along `col` and its gain, given the best slope, the loss that it
    /// removes and the weight of the rows.
    pub(crate) fn settle(&self, col: Column, (slope, gain, h): (f64, f64, f64)) -> (f64, f64) {
        let slope = slope * self.shrink(h);
        match self.sign(col) as f64 * slope < 0.0 {
            true => (0.0, 0.0),
            false => (slope, gain),
        }
    }

    /// Direction in which `col` may move the forecast; 0 leaves it free.
    pub(crate) fn sign(&self, col: Column) -> i8 {
        let of = |signs: &[i8], feature: usize| signs.get(feature).copied().unwrap_or(0);
        match col {
            Column::Past { channel, .. } | Column::Seasonal { channel, .. } => {
                let channel = &self.past[channel as usize].channel;
                of(&self.params.monotone, channel.feature)
            }
            Column::Future { feature, .. } | Column::FutureAligned { feature } => {
                of(&self.params.monotone_future, feature as usize)
            }
            // A neighbour's forecast obeys the constraints, so following it does too.
            Column::Forecast { .. } => self.params.constrained().into(),
            Column::Step => 0,
        }
    }

    /// Every column a split may use, with its bin count.
    fn columns(&self) -> Vec<(Column, usize)> {
        let mut cols = vec![];
        let regular = if self.seasonal_from == 0 {
            self.past.len()
        } else {
            self.seasonal_from
        };
        for (c, b) in self.past[..regular].iter().enumerate() {
            let window = b.channel.window;
            let sign = self.params.monotone.get(b.channel.feature);
            if matches!(b.channel.stat, Stat::Std | Stat::Diff) && sign.is_some_and(|&s| s != 0) {
                continue; // These can fall when the values behind them rise.
            }
            let lags: Vec<usize> = match (&self.params.lags, b.channel.stat) {
                (Some(lags), Stat::Raw) => lags.clone(),
                (None, Stat::Raw) => (0..self.length).collect(),
                // Consecutive, non-overlapping rolling windows.
                _ => (0..=self.length - window).step_by(window).collect(),
            };
            cols.extend(lags.into_iter().map(|lag| {
                let col = Column::Past {
                    channel: c as u32,
                    lag: lag as u32,
                };
                (col, b.n_bins(self.length - 1 - lag))
            }));
        }
        if self.params.strategy != Strategy::Step {
            for (f, b) in self.future.iter().enumerate() {
                cols.extend((0..self.horizon).map(|step| {
                    let col = Column::Future {
                        feature: f as u32,
                        step: step as u32,
                    };
                    (col, b.n_bins(step))
                }));
            }
        } else {
            for &season in &self.params.seasonal_lags {
                let past = self.past.iter().enumerate();
                for (c, b) in past.skip(self.seasonal_from).take(self.n_features) {
                    let col = Column::Seasonal {
                        channel: c as u32,
                        season: season as u32,
                    };
                    cols.push((col, b.n_bins(0)));
                }
            }
            cols.extend(
                self.future
                    .iter()
                    .enumerate()
                    .map(|(f, b)| (Column::FutureAligned { feature: f as u32 }, b.n_bins(0))),
            );
            if self.horizon > 1 {
                cols.push((Column::Step, step_bins(self.horizon)));
            }
            let (before, after) = self.params.neighbors;
            for output in 0..self.row_outputs() as u32 {
                cols.extend(
                    (-(before as i32)..=after as i32)
                        .filter(|&offset| offset != 0)
                        // The bin count changes every round.
                        .map(|offset| (Column::Forecast { output, offset }, 0)),
                );
            }
        }
        cols
    }

    /// The columns that the `stage`-th tree of a round may split on.
    fn stage_columns(&self, stage: usize, columns: &[(Column, usize)]) -> Vec<(Column, usize)> {
        let mut columns = columns.to_vec();
        if self.params.strategy == Strategy::Causal {
            columns.retain(|(col, _)| match col {
                Column::Future { step, .. } => *step as usize <= self.stage_start(stage).0,
                _ => true,
            });
        }
        columns
    }

    /// Makes the random choices of one tree: the rows it is fitted to and everything else.
    #[allow(clippy::too_many_arguments)]
    fn draw<'a, const W: usize>(
        &self,
        targets: &Targets,
        stage: usize,
        round: usize,
        columns: &[(Column, usize)],
        binners: &[Binner],
        hess: &'a [f32],
        all: bool,
        rng: &mut Rng,
    ) -> (Vec<u32>, Draw<'a, W>) {
        let (params, x, steps) = (&self.params, targets.train.x, targets.steps);
        let mut projection = projection::<W>(targets.dims, rng);
        let mut average = [1.0; W];
        if params.constrained() && targets.dims > W {
            // The first axis of the sketch follows the average output.
            projection.iter_mut().for_each(|p| p[0] = p[0].abs());
            average = std::array::from_fn(|k| f64::from(k == 0));
        }
        let rows = sample_rows(params, x, self.horizon, steps, hess, rng);
        let bag = bag_weights(params, x, self.horizon, rng);
        let hess: Cow<[f32]> = match bag.is_empty() {
            true => Cow::Borrowed(hess),
            false => (0..hess.len()).map(|r| hess[r] * bag[r / steps]).collect(),
        };
        // The noise fades once the model has learnt what the rows can tell.
        let left = x.n_samples as f64 * (-((round - 1) as f64) * params.learning_rate as f64).exp();
        let noise = params.random_strength * left / (1.0 + left);
        let seed = match noise > 0.0 || params.colsample_split < 1.0 {
            true => rng.next(),
            false => 0,
        };
        let k = ((params.colsample * columns.len() as f64).ceil() as usize).max(1);
        let (cols, n_bins): (Vec<Column>, Vec<usize>) = rng
            .choose(columns.len(), k)
            .into_iter()
            .map(|c| match columns[c].0 {
                col @ Column::Forecast { output, .. } => (col, binners[output as usize].n_bins()),
                _ => columns[c],
            })
            .unzip();
        let signs = cols.iter().map(|&c| self.sign(c)).collect();
        // A share of all columns, so that `colsample` does not leave too few to choose from.
        let keep = ((params.colsample_gain * columns.len() as f64).ceil() as usize).max(1);
        let screen = (!all && keep < k).then(|| (keep, rng.next()));
        let draw = Draw {
            stage,
            bag,
            hess,
            projection,
            average,
            candidates: Candidates {
                cols,
                n_bins,
                signs,
            },
            screen,
            noise,
            seed,
        };
        (rows, draw)
    }

    /// Whether the GPU can do whole rounds with these parameters.
    pub(crate) fn fits_gpu(&self) -> bool {
        let p = &self.params;
        p.strategy != Strategy::Step
            && matches!(p.objective, Objective::L2 | Objective::Huber(_))
            && !p.chain
            && p.line_trim == 0.0
    }

    /// A GPU that does whole rounds.
    fn trainer(
        &self,
        table: &Table,
        targets: &Targets,
        hess: &[Vec<f32>],
        pred: &[f32],
        width: usize,
        tuning: Tuning,
    ) -> std::result::Result<Trainer, String> {
        let train = &targets.train;
        let stages = hess.iter().enumerate().map(|(stage, hess)| cuda::Stage {
            hess,
            row_weight: train.weight.map_or(vec![], |given| {
                let rows = (0..table.n_rows()).into_par_iter();
                rows.map(|r| targets.row_weight(given, r, stage)).collect()
            }),
            outputs: targets.outputs[stage].iter().map(|o| o.1 as u32).collect(),
            first: targets.outputs[stage][0].1,
        });
        let start = cuda::Start {
            table,
            width,
            max_bins: self.params.max_bins + 1,
            objective: &self.params.objective,
            y: train.y,
            weight: train.weight,
            pred,
            stages: stages.collect(),
        };
        Trainer::new(start, tuning)
    }

    /// The gradients of every row, mapped onto the axes of the sketch.
    fn gradients<const W: usize>(
        &self,
        targets: &Targets,
        draw: &Draw<W>,
        n_rows: usize,
        pred: &[f32],
    ) -> Vec<[f32; W]> {
        let (objective, train) = (&self.params.objective, &targets.train);
        let (nq, y_dims, stage) = (targets.nq, targets.y_dims(), draw.stage);
        let (width, y_width) = (self.row_outputs(), self.row_outputs() / nq);
        let outputs = &targets.outputs[stage][..];
        let weight = |r: usize, t: usize| targets.weight(stage, &draw.bag, r, t);
        let classes = objective.is_classes();
        (0..n_rows)
            .into_par_iter()
            .with_min_len(256)
            .map(|r| {
                let mut out = [0.0; W];
                if classes {
                    let mut terms = vec![(0.0, 0.0); nq];
                    for t in 0..y_dims {
                        let y = train.y[targets.y_at(r, stage, t)];
                        if y.is_nan() {
                            continue;
                        }
                        let (w, p) = (weight(r, t), targets.pred_at(r, stage, t));
                        objective.class_terms(&pred[p..][..nq], y, &mut terms);
                        for ((g, _), axis) in terms.iter().zip(&draw.projection[t * nq..]) {
                            (0..W).for_each(|k| out[k] += w * g * axis[k]);
                        }
                    }
                    return out;
                }
                let p = &pred[r * width..][..width];
                let y = &train.y[r * y_width..][..y_width];
                for (d, (axis, &(t, o))) in draw.projection.iter().zip(outputs).enumerate() {
                    if !y[t].is_nan() {
                        let g = weight(r, d / nq) * objective.gradient(p[o], y[t], d);
                        (0..W).for_each(|k| out[k] += g * axis[k]);
                    }
                }
                out
            })
            .collect()
    }

    /// The tree that corrects `pred`, fitted to `rows`. `gains` are those of the trees before it.
    #[allow(clippy::too_many_arguments)]
    fn fit_tree<const W: usize>(
        &self,
        table: &Table,
        targets: &Targets,
        draw: &Draw<W>,
        rows: Vec<u32>,
        pred: &[f32],
        gains: &mut Gains,
        pool: &mut Vec<Vec<Cell<W>>>,
        gpu: Option<&Mutex<Gpu>>,
        trainer: Option<&mut Trainer>,
    ) -> Tree {
        let screen = |(keep, seed)| draw.candidates.screen(gains, keep, seed);
        let screened = draw.screen.map(screen);
        let candidates = screened.as_ref().unwrap_or(&draw.candidates);
        // The GPU has gradients of its own.
        let grad = match trainer {
            Some(_) => vec![],
            None => self.gradients(targets, draw, table.n_rows(), pred),
        };
        // The scores of a sketch add up the gradients of many outputs, with random signs.
        let sketched = (targets.dims as f64 / W as f64).max(1.0).sqrt();
        let grower = Grower {
            signs: &candidates.signs,
            average: draw.average,
            table,
            cols: &candidates.cols,
            n_bins: &candidates.n_bins,
            grad: &grad,
            hess: &draw.hess,
            params: &self.params,
            l1: self.params.objective.l1_penalty(self.params.lambda_l1) * sketched,
            noise: draw.noise,
            seed: draw.seed,
            gpu,
        };
        let (nodes, leaves, weights) = match trainer {
            Some(trainer) => {
                let (projection, bag) = (&draw.projection, &draw.bag);
                let fitted = trainer.fit_tree(self, &grower, draw.stage, projection, bag, rows);
                // `boost` gives up after a tree that failed.
                fitted.unwrap_or_else(|| (vec![], vec![(vec![0.0; targets.dims], None)], vec![0.0]))
            }
            None => {
                let grown = grower.grow(rows, pool);
                let fitter = LeafFitter::new(self, table, targets, draw.stage, &draw.bag, pred);
                let weight = |r: &Vec<u32>| r.iter().map(|&r| draw.hess[r as usize] as f64).sum();
                let weights: Vec<f64> = grown.leaves.iter().map(weight).collect();
                let leaves = fitter.fit_all(&grown);
                (grown.nodes, leaves, weights)
            }
        };
        if self.params.colsample_gain < 1.0 {
            for node in &nodes {
                *gains.entry(node.col).or_default() += node.gain;
            }
        }
        self.assemble(nodes, leaves, &weights)
    }

    /// Puts a grown tree, the fits of its leaves and the weights of their rows together.
    fn assemble(&self, nodes: Vec<Node>, leaves: Vec<LeafFit>, weights: &[f64]) -> Tree {
        let (dims, rate) = (self.leaf_outputs(), self.params.learning_rate);
        let mut tree = Tree {
            nodes,
            values: vec![],
            lines: vec![],
            slopes: vec![],
            weights: weights.iter().map(|&w| w as f32).collect(),
        };
        let lines = leaves.iter().any(|l| l.1.is_some());
        for (values, line) in leaves {
            let shrunk = |v: Vec<f32>| v.into_iter().map(|v| v * rate);
            tree.values.extend(shrunk(values));
            if lines {
                let (line, slopes) = line.map_or((None, vec![0.0; dims]), |(e, s)| (Some(e), s));
                tree.lines.push(line);
                tree.slopes.extend(shrunk(slopes));
            }
        }
        if self.params.constrained() {
            enforce(&mut tree, dims, weights, &|col| self.sign(col));
        }
        tree
    }

    fn boost<const W: usize>(
        &mut self,
        train: &FitData,
        eval: Option<&FitData>,
        on_round: &mut dyn FnMut(Progress) -> bool,
        gpu: Option<Tuning>,
    ) -> std::result::Result<(), String> {
        let params = self.params.clone();
        let mut table = self.table(train.x, train.future, None);
        let targets = Targets::new(self, train);
        let (dims, steps, stages) = (targets.dims, targets.steps, targets.own.len());
        let all_columns = self.columns();
        let columns: Vec<_> = (0..stages)
            .map(|stage| self.stage_columns(stage, &all_columns))
            .collect();
        let hess: Vec<_> = (0..stages)
            .map(|stage| targets.hess(stage, table.n_rows()))
            .collect();

        let mut pred = self.start(train.x, train.init);
        let (whole, part) = match self.fits_gpu() {
            true => (gpu, None),
            false => (None, gpu),
        };
        let on_gpu = |tuning| self.trainer(&table, &targets, &hess, &pred, W, tuning);
        // With one, `pred` stays as it is, and its forecasts are the current ones.
        let mut trainer = whole.map(on_gpu).transpose()?;
        // No input has more bins than this, with the one for missing values.
        let on_gpu = |tuning| Gpu::new(&table, W, params.max_bins + 1, tuning).map(Mutex::new);
        let gpu = part.map(on_gpu).transpose()?;
        let gpu = gpu.as_ref();
        let mut held_out =
            eval.map(|e| (e, self.table(e.x, e.future, None), self.start(e.x, e.init)));
        let mut best = (0, held_out.as_ref().map(|(e, _, p)| self.loss(e, p)));
        // A stream per stage, so that no step depends on how many follow it.
        let mut rngs: Vec<Rng> = (0..stages as u64)
            .map(|s| {
                Rng::new(
                    params
                        .seed
                        .wrapping_add(s.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                )
            })
            .collect();
        let exact = dims <= W
            && params.subsample == 1.0
            && params.bagging_temperature == 0.0
            && params.colsample * params.colsample_split == 1.0;

        let folds = if params.neighbors == (0, 0) { 0 } else { FOLDS };
        let fold = |r: usize| r / steps * FOLDS / train.x.n_samples;
        // Forecasts for all rows by a model that never saw one fold's targets. It needs its own trees:
        // splits chosen with a window's targets give them away as much as leaf values do.
        let mut without = vec![pred.clone(); folds];
        let honest = |without: &[Vec<f32>]| -> Vec<f32> {
            (0..without[0].len())
                .map(|p| without[fold(p / (dims * stages))][p])
                .collect()
        };
        // What every model gained in each stage. A causal step must not know what later ones found
        // useful, nor a model without a fold what the targets of that fold did.
        let mut gains = vec![Gains::new(); stages];
        let mut gains_without = vec![gains.clone(); folds];
        // A screened tree that finds no split says nothing about the columns it left out.
        let mut look_again = vec![false; stages];
        let mut pool = vec![];
        let mut train_loss = self.loss(train, &pred);
        for round in 1..=params.n_estimators {
            // A round makes many short parallel calls. Running it inside the pool spares each of them
            // a hand-over to a sleeping worker thread. `on_round` stays on the caller's thread.
            let full_round = params.colsample_gain == 1.0 || (round - 1) % FULL_ROUND_EVERY == 0;
            let progress = rayon::scope(|_| {
                let mut binners = vec![];
                if folds > 0 {
                    let honest = honest(&without);
                    binners = self.bin_forecasts(&honest);
                    table.set_forecasts(&honest, &binners);
                }
                if let Some((_, table, p)) = &mut held_out {
                    table.set_forecasts(p, &binners);
                }
                let (mut grew, mut saw_all) = (false, true);
                for stage in 0..stages {
                    let all = full_round || look_again[stage];
                    let (columns, hess, rng) = (&columns[stage], &hess[stage], &mut rngs[stage]);
                    let (rows, draw) =
                        self.draw::<W>(&targets, stage, round, columns, &binners, hess, all, rng);
                    for (k, pred) in without.iter_mut().enumerate() {
                        let seen = rows.iter().copied().filter(|&r| fold(r as usize) != k);
                        let (seen, gains) = (seen.collect(), &mut gains_without[k][stage]);
                        let tree = self.fit_tree(
                            &table, &targets, &draw, seen, pred, gains, &mut pool, gpu, None,
                        );
                        self.add_stage(&table, &[&tree], stage, pred);
                    }
                    let gains = &mut gains[stage];
                    let on_gpu = trainer.as_mut();
                    let tree = self.fit_tree(
                        &table, &targets, &draw, rows, &pred, gains, &mut pool, gpu, on_gpu,
                    );
                    grew |= !tree.nodes.is_empty();
                    saw_all &= all;
                    look_again[stage] = tree.nodes.is_empty() && !all;
                    self.trees.push(tree);
                    let tree = [self.trees.last().unwrap()];
                    match &mut trainer {
                        Some(trainer) => trainer.add_tree(&table, tree[0], stage),
                        None => self.add_stage(&table, &tree, stage, &mut pred),
                    }
                    if let Some((_, table, p)) = &mut held_out {
                        self.add_stage(table, &tree, stage, p);
                    }
                }
                let loss = match &mut trainer {
                    Some(trainer) => trainer.loss(),
                    None => self.loss(train, &pred),
                };
                let last_loss = std::mem::replace(&mut train_loss, loss);
                let moved = train_loss < last_loss * (1.0 - 1e-6);
                if !grew && saw_all && exact && !moved {
                    self.trees.truncate((round - 1) * stages);
                    return None; // Every later round would repeat this one.
                }
                if params.neighbors != (0, 0) {
                    self.forecast_bins.push(binners);
                }
                let eval_loss = held_out.as_ref().map(|(e, _, p)| self.loss(e, p));
                if eval_loss < best.1 {
                    best = (round, eval_loss);
                }
                Some(Progress {
                    round,
                    train_loss,
                    eval_loss,
                })
            });
            let error = gpu.and_then(|g| g.lock().unwrap().error());
            if let Some(error) = error.or_else(|| trainer.as_ref()?.error()) {
                return Err(error);
            }
            let go = progress.is_some_and(&mut *on_round);
            let patience = params.early_stopping_rounds;
            if !go || (patience > 0 && round - best.0 >= patience) {
                break;
            }
        }
        if params.early_stopping_rounds > 0 {
            self.trees.truncate(best.0 * stages);
            self.forecast_bins.truncate(best.0);
        }
        Ok(())
    }

    /// Weighted mean loss over observed targets.
    fn loss(&self, d: &FitData, pred: &[f32]) -> f64 {
        let (nq, outputs) = (self.n_quantiles(), self.outputs());
        let y_dims = outputs / nq;
        // Collected before summing so that the result does not depend on thread scheduling.
        let parts: Vec<(f64, f64)> = pred
            .par_chunks(outputs)
            .enumerate()
            .with_min_len(64)
            .map(|(i, p)| {
                let y = &d.y[i * y_dims..][..y_dims];
                let w = |t: usize| d.weight.map_or(1.0, |w| w[i * y_dims + t]) as f64;
                if self.params.objective.is_classes() {
                    let seen = p.chunks(nq).enumerate().filter(|(t, _)| !y[*t].is_nan());
                    return seen.fold((0.0, 0.0), |(sum, n), (t, p)| {
                        let (loss, own) = self.params.objective.class_loss(p, y[t]);
                        (sum + w(t) * loss, n + w(t) * own)
                    });
                }
                let seen = p.iter().enumerate().filter(|(o, _)| !y[o / nq].is_nan());
                seen.fold((0.0, 0.0), |(sum, n), (o, p)| {
                    (
                        sum + w(o / nq) * self.params.objective.loss(*p, y[o / nq], o),
                        n + w(o / nq),
                    )
                })
            })
            .collect();
        let (sum, n) = parts
            .into_iter()
            .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        sum / n
    }

    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// Boosting rounds kept. In each, `Strategy::Causal` grows one tree per step and `chain` one
    /// per target.
    pub fn n_rounds(&self) -> usize {
        self.trees.len() / self.trees_per_round()
    }

    /// `(horizon, n_targets, n_quantiles)` of a forecast.
    pub fn output_shape(&self) -> (usize, usize, usize) {
        (self.horizon, self.n_targets, self.n_quantiles())
    }

    fn check_inputs(&self, x: &Windows, future: Option<&Windows>) -> Result<()> {
        ensure!(
            (x.length, x.n_features) == (self.length, self.n_features),
            "expected windows of {} steps x {} features, got {} x {}",
            self.length,
            self.n_features,
            x.length,
            x.n_features
        );
        let n_future = future.map_or(0, |f| f.n_features);
        ensure!(
            n_future == self.n_future,
            "expected {} future features, got {n_future}",
            self.n_future
        );
        future.map_or(Ok(()), |f| check_future(f, x, self.horizon))
    }

    /// `(n_samples, horizon, n_targets, n_quantiles)`, row-major.
    pub fn predict(&self, x: &Windows, future: Option<&Windows>) -> Result<Vec<f32>> {
        self.predict_from(x, future, None)
    }

    /// Like `predict`, with the starting values that a model trained with `init` needs.
    pub fn predict_from(
        &self,
        x: &Windows,
        future: Option<&Windows>,
        init: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        self.check_forecast(x, future, init)?;
        // From inside the pool, the many small parallel steps below need no hand-over each, which
        // would otherwise be most of the time for a few windows.
        Ok(rayon::scope(|_| self.forecast(x, future, init)))
    }

    /// Whether a forecast can be made from these inputs.
    pub(crate) fn check_forecast(
        &self,
        x: &Windows,
        future: Option<&Windows>,
        init: Option<&[f32]>,
    ) -> Result<()> {
        self.check_inputs(x, future)?;
        ensure!(
            init.is_some() || !self.needs_init,
            "this model was trained from starting values and needs them for its forecasts too"
        );
        if let Some(init) = init {
            ensure!(
                self.needs_init,
                "this model was trained without starting values"
            );
            let n = x.n_samples * self.outputs();
            ensure!(
                init.len() == n,
                "expected {n} starting values, got {}",
                init.len()
            );
            ensure!(
                init.iter().all(|v| v.is_finite()),
                "starting values must be finite"
            );
        }
        Ok(())
    }

    /// `predict_from` for inputs that have been checked.
    fn forecast(&self, x: &Windows, future: Option<&Windows>, init: Option<&[f32]>) -> Vec<f32> {
        let mut pred = self.replay(x, future, init, &mut |_, _| {});
        if self.params.objective.is_classes() {
            pred.par_chunks_mut(self.n_quantiles())
                .with_min_len(1024)
                .for_each(softmax);
        } else if self.n_quantiles() > 1 {
            // Quantiles are fitted independently; sorting removes crossings.
            pred.par_chunks_mut(self.n_quantiles())
                .with_min_len(1024)
                .for_each(|q| q.sort_unstable_by(f32::total_cmp));
        }
        self.resize(&mut pred, self.n_quantiles(), |v, size| v * size);
        pred
    }

    /// The start and all trees added up. `visit` sees every stretch of rounds whose trees read the
    /// same table, together with that table.
    pub(crate) fn replay(
        &self,
        x: &Windows,
        future: Option<&Windows>,
        init: Option<&[f32]>,
        visit: &mut dyn FnMut(&Table, std::ops::Range<usize>),
    ) -> Vec<f32> {
        let mut used = Used {
            past: vec![false; self.past.len()],
            future: vec![false; self.future.len()],
        };
        for node in self.trees.iter().flat_map(|t| &t.nodes) {
            match node.col {
                Column::Past { channel, .. } | Column::Seasonal { channel, .. } => {
                    used.past[channel as usize] = true
                }
                Column::Future { feature, .. } | Column::FutureAligned { feature } => {
                    used.future[feature as usize] = true
                }
                Column::Step | Column::Forecast { .. } => {}
            }
        }
        let mut table = self.table(x, future, Some(&used));
        let mut pred = self.start(x, init);
        let stages = self.trees_per_round();
        let trees: Vec<Vec<&Tree>> = (0..stages)
            .map(|stage| self.trees.iter().skip(stage).step_by(stages).collect())
            .collect();
        let add = |table: &Table, rounds: std::ops::Range<usize>, pred: &mut [f32]| {
            for (stage, trees) in trees.iter().enumerate() {
                self.add_stage(table, &trees[rounds.clone()], stage, pred);
            }
        };
        let (mut done, mut visited) = (0, 0);
        for round in 0..self.n_rounds() {
            // Trees that read neighbours need the forecast as it was before their round.
            let reads = |n: &Node| matches!(n.col, Column::Forecast { .. });
            let own = &self.trees[round * stages..][..stages];
            let reads = own.iter().flat_map(|t| &t.nodes).any(reads);
            // Gaps are cut off after every tree, so rounds cannot be added up beforehand.
            if reads || self.params.gap_sign != 0 {
                add(&table, done..round, &mut pred);
                done = round;
            }
            if reads {
                visit(&table, visited..round);
                visited = round;
                table.set_forecasts(&pred, &self.forecast_bins[round]);
            }
        }
        visit(&table, visited..self.n_rounds());
        add(&table, done..self.n_rounds(), &mut pred);
        pred
    }

    /// Total gain and split count per split feature, largest gain first.
    pub fn importance(&self) -> Vec<Importance> {
        self.used_columns().into_iter().map(|(_, i)| i).collect()
    }

    /// The columns that some tree splits on, in the order of `importance`.
    pub(crate) fn used_columns(&self) -> Vec<(Column, Importance)> {
        let mut total: HashMap<Column, (f64, usize)> = HashMap::new();
        for node in self.trees.iter().flat_map(|t| &t.nodes) {
            let entry = total.entry(node.col).or_default();
            *entry = (entry.0 + node.gain, entry.1 + 1);
        }
        let mut out: Vec<(Column, Importance)> = total
            .into_iter()
            .map(|(col, (gain, splits))| {
                let feature = self.describe(col);
                (
                    col,
                    Importance {
                        feature,
                        gain,
                        splits,
                    },
                )
            })
            .collect();
        out.sort_by(|(_, a), (_, b)| {
            b.gain
                .total_cmp(&a.gain)
                .then_with(|| format!("{:?}", a.feature).cmp(&format!("{:?}", b.feature)))
        });
        out
    }

    fn describe(&self, col: Column) -> Feature {
        match col {
            Column::Past { channel, lag } => {
                let Channel {
                    feature,
                    stat,
                    window,
                } = self.past[channel as usize].channel;
                Feature::Past {
                    feature,
                    stat,
                    window,
                    lag: lag as usize,
                }
            }
            Column::Seasonal { channel, season } => Feature::Seasonal {
                feature: self.past[channel as usize].channel.feature,
                season: season as usize,
            },
            Column::Step => Feature::Step,
            Column::Future { feature, step } => Feature::Future {
                feature: feature as usize,
                step: step as usize,
            },
            Column::FutureAligned { feature } => Feature::FutureAligned {
                feature: feature as usize,
            },
            Column::Forecast { output, offset } => Feature::Forecast {
                output: output as usize,
                offset,
            },
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("a model always serialises")
    }

    pub fn from_json(s: &str) -> Result<Self> {
        serde_json::from_str(s).map_err(|e| Error(format!("not an hBoost model: {e}")))
    }
}

/// Where the targets of every tree of a round are, and what they weigh.
struct Targets<'a> {
    train: FitData<'a>,
    /// The weight of every target, times what it counts by its size; None if all are 1.
    weights: Option<Cow<'a, [f32]>>,
    nq: usize,
    /// Outputs of a tree.
    dims: usize,
    /// Tree rows per window.
    steps: usize,
    /// Tree `stage` of a round reads and corrects these targets of a row.
    own: Vec<Vec<usize>>,
    /// The target and the output of a row behind every output of a tree, looked up in tight loops.
    outputs: Vec<Vec<(usize, usize)>>,
}

impl<'a> Targets<'a> {
    fn new(model: &Model, train: &FitData<'a>) -> Self {
        let (nq, dims) = (model.n_quantiles(), model.leaf_outputs());
        let own: Vec<Vec<usize>> = (0..model.trees_per_round())
            .map(|s| model.stage_targets(s))
            .collect();
        let outputs = own
            .iter()
            .map(|own| {
                (0..dims)
                    .map(|d| (own[d / nq], own[d / nq] * nq + d % nq))
                    .collect()
            })
            .collect();
        let weights = match model.params.objective {
            Objective::Mape => {
                let given = |at: usize| train.weight.map_or(1.0, |w| w[at]);
                let sized =
                    |(at, y): (usize, &f32)| given(at) * model.params.objective.importance(*y);
                Some(train.y.iter().enumerate().map(sized).collect())
            }
            _ => train.weight.map(Cow::Borrowed),
        };
        Self {
            train: *train,
            weights,
            nq,
            dims,
            steps: model.rows_per_window(),
            own,
            outputs,
        }
    }

    /// Targets of a tree.
    fn y_dims(&self) -> usize {
        self.dims / self.nq
    }

    /// Where target `t` of the `stage`-th tree is for row `r`.
    fn y_at(&self, r: usize, stage: usize, t: usize) -> usize {
        r * self.own.len() * self.y_dims() + self.own[stage][t]
    }

    fn pred_at(&self, r: usize, stage: usize, t: usize) -> usize {
        self.y_at(r, stage, t) * self.nq
    }

    /// That of target `t` of row `r` for a tree with these window weights.
    fn weight(&self, stage: usize, bag: &[f32], r: usize, t: usize) -> f32 {
        let at = self.y_at(r, stage, t);
        let given = self.weights.as_ref().map_or(1.0, |w| w[at]);
        match bag.is_empty() {
            true => given,
            false => given * bag[r / self.steps],
        }
    }

    /// The mean weight of every row's targets, in which missing ones have none.
    fn hess(&self, stage: usize, n_rows: usize) -> Vec<f32> {
        let y_dims = self.y_dims();
        (0..n_rows)
            .into_par_iter()
            .map(|r| {
                let seen = (0..y_dims).map(|t| self.y_at(r, stage, t));
                let seen = seen.filter(|&at| !self.train.y[at].is_nan());
                let weight = |at: usize| self.weights.as_ref().map_or(1.0, |w| w[at]);
                seen.map(weight).sum::<f32>() / y_dims as f32
            })
            .collect()
    }

    /// The mean of the `given` weights of a row over the targets that count at all.
    fn row_weight(&self, given: &[f32], r: usize, stage: usize) -> f32 {
        let seen = (0..self.y_dims()).map(|t| self.y_at(r, stage, t));
        let seen = seen.filter(|&at| !self.train.y[at].is_nan() && given[at] > 0.0);
        let (sum, n) = seen.fold((0.0, 0), |(sum, n), at| (sum + given[at], n + 1));
        sum / n as f32
    }
}

/// What is drawn at random for one tree, and follows from that.
struct Draw<'a, const W: usize> {
    stage: usize,
    /// Weights of the windows; empty if all are equal.
    bag: Vec<f32>,
    hess: Cow<'a, [f32]>,
    projection: Vec<[f32; W]>,
    average: [f64; W],
    candidates: Candidates,
    /// How many of them to keep and the seed for choosing them; None to keep all.
    screen: Option<(usize, u64)>,
    noise: f64,
    seed: u64,
}

/// Outputs of a leaf that are fitted together.
const LANES: usize = 8;

/// What some outputs of a row still lack, and their weights.
type Lack<const L: usize> = ([f32; L], [f32; L]);

/// A line without its slopes, and how far along it every row of the leaf is, NaN if it does not apply.
struct Placed {
    line: Line,
    z: Vec<f32>,
}

/// The line that gains the most, if any gains something.
pub(crate) fn best_line(gains: impl Iterator<Item = f64>) -> Option<usize> {
    let gains = gains.enumerate().filter(|(_, gain)| *gain > 0.0);
    let best = gains.reduce(|a, b| if b.1 > a.1 { b } else { a });
    best.map(|(line, _)| line)
}

/// How many parts of the work on a leaf stay together in one thread: all of them if it is small.
fn alone(n_rows: usize) -> usize {
    match n_rows < 4096 {
        true => usize::MAX,
        false => 1,
    }
}

/// Fits the values and lines of the leaves of one tree.
struct LeafFitter<'a> {
    model: &'a Model,
    table: &'a Table,
    targets: &'a Targets<'a>,
    stage: usize,
    bag: &'a [f32],
    pred: &'a [f32],
    /// For classes, what `point` returns for every row and output.
    class_steps: Vec<(f32, f32)>,
    l1: f64,
}

impl<'a> LeafFitter<'a> {
    fn new(
        model: &'a Model,
        table: &'a Table,
        targets: &'a Targets<'a>,
        stage: usize,
        bag: &'a [f32],
        pred: &'a [f32],
    ) -> Self {
        let objective = &model.params.objective;
        let nq = targets.nq;
        let mut class_steps = vec![];
        if objective.is_classes() {
            // A Newton step: the loss is close to a squared error with the second derivative as
            // weight.
            let step = |r: usize, t: usize, terms: &mut [(f32, f32)]| {
                let y = targets.train.y[targets.y_at(r, stage, t)];
                if y.is_nan() {
                    return terms.fill((f32::NAN, 0.0));
                }
                let scores = &pred[targets.pred_at(r, stage, t)..][..nq];
                objective.class_terms(scores, y, terms);
                let w = targets.weight(stage, bag, r, t);
                terms.iter_mut().for_each(|t| *t = (-t.0 / t.1, w * t.1));
            };
            class_steps = vec![(0.0, 0.0); table.n_rows() * targets.dims];
            let y_dims = targets.y_dims();
            class_steps
                .par_chunks_mut(nq)
                .with_min_len(256)
                .enumerate()
                .for_each(|(i, terms)| step(i / y_dims, i % y_dims, terms));
        }
        Self {
            model,
            table,
            targets,
            stage,
            bag,
            pred,
            class_steps,
            l1: objective.l1_penalty(model.params.lambda_l1),
        }
    }

    /// What the outputs from `first` on still lack in every row, and their weights. After the last
    /// output there are zeros. A missing target is NaN for quantiles, and otherwise has no weight.
    fn gather<const L: usize>(&self, rows: &[u32], first: usize) -> Vec<Lack<L>> {
        let targets = self.targets;
        let quantiles = self.is_quantile();
        let blank = |(v, w): (f32, f32)| match v.is_nan() && !quantiles {
            true => (0.0, 0.0),
            false => (v, w),
        };
        let mut out = vec![([0.0; L], [0.0; L]); rows.len()];
        if !self.class_steps.is_empty() {
            for (&r, (lack, weight)) in rows.iter().zip(&mut out) {
                let steps = &self.class_steps[r as usize * targets.dims..][..targets.dims];
                for (l, &step) in steps[first..].iter().take(L).enumerate() {
                    (lack[l], weight[l]) = blank(step);
                }
            }
            return out;
        }
        let outputs = &targets.outputs[self.stage][first..];
        let outputs = &outputs[..outputs.len().min(L)];
        let width = self.model.row_outputs();
        let y_width = width / targets.nq;
        for (&r, (lack, weight)) in rows.iter().zip(&mut out) {
            let r = r as usize;
            let y = &targets.train.y[r * y_width..][..y_width];
            let pred = &self.pred[r * width..][..width];
            let given = targets.weights.as_ref().map(|w| &w[r * y_width..]);
            let bag = (!self.bag.is_empty()).then(|| self.bag[r / targets.steps]);
            for (l, &(t, o)) in outputs.iter().enumerate() {
                let w = given.map_or(1.0, |w| w[t]) * bag.unwrap_or(1.0);
                (lack[l], weight[l]) = blank((y[t] - pred[o], w));
            }
        }
        out
    }

    fn is_quantile(&self) -> bool {
        self.model.params.objective.quantile(0).is_some()
    }

    /// The constants of the outputs from `first` on that fit these residuals best.
    fn levels<const L: usize>(
        &self,
        first: usize,
        points: impl Iterator<Item = Lack<L>> + Clone,
    ) -> [f32; L] {
        let objective = &self.model.params.objective;
        let best = match self.is_quantile() {
            true => std::array::from_fn(|l| {
                let of_output = points.clone().map(|(v, w)| (v[l], w[l]));
                let mut res: Vec<(f32, f32)> = of_output.filter(|p| !p.0.is_nan()).collect();
                objective.leaf_value(first + l, &mut res, self.l1)
            }),
            false => objective.leaf_values(points, self.l1),
        };
        best.map(|(v, h)| (v * self.model.shrink(h)) as f32)
    }

    /// The slopes of the outputs from `first` on along a line, around `values`, and their gains.
    fn slopes<const L: usize>(
        &self,
        first: usize,
        lacks: &[Lack<L>],
        placed: &Placed,
        values: &[f32; L],
    ) -> [(f64, f64); L] {
        let objective = &self.model.params.objective;
        let points = lacks.iter().zip(&placed.z).filter(|p| !p.1.is_nan());
        let found = match self.is_quantile() {
            true => std::array::from_fn(|l| {
                let of_output = points
                    .clone()
                    .map(|((v, w), &z)| (v[l] - values[l], z, w[l]));
                let points: Vec<_> = of_output.filter(|p| !p.0.is_nan()).collect();
                objective.quantile_slope(first + l, &points)
            }),
            false => objective.slopes(
                points.map(|((v, w), &z)| (std::array::from_fn(|l| v[l] - values[l]), z, *w)),
            ),
        };
        found.map(|found| self.model.settle(placed.line.col, found))
    }

    /// A line in `input` for a leaf with these rows, before its slopes are fitted. `weights` are
    /// those of the rows, or empty if all are equal.
    fn place(
        &self,
        rows: &[u32],
        weights: &[f32],
        input: Reach,
        edge: Option<bool>,
    ) -> Option<Placed> {
        let mut z = self.table.values(input.col, rows);
        let mut line = self.model.place_line(input, edge, &z)?;
        let (mut sum, mut total) = (0.0, 0.0);
        for (i, z) in z.iter_mut().enumerate() {
            if !line.applies(*z) {
                *z = f32::NAN;
                continue;
            }
            *z = z.max(line.range.0).min(line.range.1);
            let w = weights.get(i).map_or(1.0, |&w| w as f64);
            sum += w * *z as f64;
            total += w;
        }
        self.model.center(&mut line, edge, (sum / total) as f32);
        Some(Placed { line, z })
    }

    /// The weights of whole rows in a line's middle; empty if all are equal.
    fn row_weights(&self, rows: &[u32]) -> Vec<f32> {
        let targets = self.targets;
        if targets.train.weight.is_none() && self.bag.is_empty() {
            return vec![];
        }
        let weight = |&r: &u32| {
            let r = r as usize;
            let given = targets.train.weight;
            let given = given.map_or(1.0, |w| targets.row_weight(w, r, self.stage));
            match self.bag.is_empty() {
                true => given,
                false => given * self.bag[r / targets.steps],
            }
        };
        rows.iter().map(weight).collect()
    }

    /// Runs `f` with the first output of every block of them, and puts what it returns for each
    /// output in a row. Large leaves take several threads.
    fn by_block<T: Send>(
        &self,
        n_rows: usize,
        one: impl Fn(usize) -> Vec<T> + Sync,
        several: impl Fn(usize) -> Vec<T> + Sync,
    ) -> Vec<T> {
        let dims = self.targets.dims;
        let block = |first: usize| {
            let mut out = match dims - first {
                1 => one(first),
                _ => several(first),
            };
            out.truncate(dims - first);
            out
        };
        let firsts = (0..dims.div_ceil(LANES)).into_par_iter().map(|b| b * LANES);
        let blocks: Vec<Vec<T>> = firsts.with_min_len(alone(n_rows)).map(block).collect();
        blocks.into_iter().flatten().collect()
    }

    /// The values of some outputs, and the slope and gain of each along every line.
    fn fit_block<const L: usize>(
        &self,
        rows: &[u32],
        placed: &[Placed],
        first: usize,
    ) -> Vec<(f32, Vec<(f64, f64)>)> {
        let lacks = self.gather::<L>(rows, first);
        let values = self.levels(first, lacks.iter().copied());
        let along = placed.par_iter().with_min_len(alone(rows.len()));
        let slopes: Vec<[(f64, f64); L]> = along
            .map(|placed| self.slopes(first, &lacks, placed, &values))
            .collect();
        let of_output = |l: usize| (values[l], slopes.iter().map(|s| s[l]).collect());
        (0..L).map(of_output).collect()
    }

    /// The values of some outputs once the leaf is tilted.
    fn fit_tilted<const L: usize>(
        &self,
        rows: &[u32],
        (line, slopes): (&Placed, &[f32]),
        first: usize,
    ) -> Vec<f32> {
        let lacks = self.gather::<L>(rows, first);
        let slopes: [f32; L] = std::array::from_fn(|l| *slopes.get(first + l).unwrap_or(&0.0));
        let tilted = lacks.iter().zip(&line.z).map(|(&(v, w), &z)| {
            let along = match z.is_nan() {
                true => 0.0,
                false => z - line.line.middle,
            };
            (std::array::from_fn(|l| v[l] - slopes[l] * along), w)
        });
        self.levels(first, tilted).to_vec()
    }

    /// The values of the leaf with `rows`, which was split on `inputs`, and its best line.
    fn fit(&self, rows: &[u32], inputs: Vec<Reach>) -> LeafFit {
        let linear = self.model.params.linear_leaves;
        let ends = self.model.line_inputs(inputs);
        let weights = match ends.is_empty() {
            true => vec![],
            false => self.row_weights(rows),
        };
        let mut placed: Vec<Placed> = ends
            .into_par_iter()
            .with_min_len(alone(rows.len()))
            .filter_map(|(input, edge)| self.place(rows, &weights, input, edge))
            .collect();
        let fitted = self.by_block(
            rows.len(),
            |first| self.fit_block::<1>(rows, &placed, first),
            |first| self.fit_block::<LANES>(rows, &placed, first),
        );
        let gain = |line: usize| fitted.iter().map(|f| f.1[line].1).sum::<f64>();
        let best = best_line((0..placed.len()).map(gain));
        let mut values: Vec<f32> = fitted.iter().map(|f| f.0).collect();
        let Some(best) = best else {
            return (values, None);
        };
        let slopes: Vec<f32> = fitted.iter().map(|f| f.1[best].0 as f32).collect();
        let best = placed.swap_remove(best);
        if linear {
            // A median or quantile moves once the leaf is tilted.
            values = self.by_block(
                rows.len(),
                |first| self.fit_tilted::<1>(rows, (&best, &slopes), first),
                |first| self.fit_tilted::<LANES>(rows, (&best, &slopes), first),
            );
        }
        (values, Some((best.line, slopes)))
    }

    fn fit_all(&self, grown: &Grown) -> Vec<LeafFit> {
        let params = &self.model.params;
        let inputs = match params.extrapolate || params.linear_leaves {
            true => split_inputs(&grown.nodes),
            false => vec![vec![]; grown.leaves.len()],
        };
        grown
            .leaves
            .par_iter()
            .zip(inputs)
            .map(|(rows, inputs)| self.fit(rows, inputs))
            .collect()
    }
}

/// `x` itself if every buffer row has one phase of the channels' edges, else an unshared copy.
fn aligned<'a>(x: &'a Windows, channels: &[BinnedChannel]) -> Cow<'a, Windows> {
    let phases = channels.iter().map(|c| c.binners.len()).max().unwrap_or(1);
    if x.stride.is_multiple_of(phases) || x.stride == x.length {
        Cow::Borrowed(x)
    } else {
        Cow::Owned(x.unshared())
    }
}

fn check_future(future: &Windows, x: &Windows, horizon: usize) -> Result<()> {
    ensure!(
        (future.n_samples, future.length) == (x.n_samples, horizon),
        "future inputs must have shape ({}, {horizon}, features), got ({}, {}, features)",
        x.n_samples,
        future.n_samples,
        future.length
    );
    Ok(())
}

/// Maps `dims` gradient outputs onto `W` axes: the identity when they fit, random signs otherwise.
fn projection<const W: usize>(dims: usize, rng: &mut Rng) -> Vec<[f32; W]> {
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
fn block(p: &Params, x: &Windows, horizon: usize) -> usize {
    match p.subsample_block {
        0 => horizon.div_ceil(x.stride),
        b => b,
    }
    .min(x.n_samples)
}

/// Random weights of the windows for one tree; empty if all are equal.
fn bag_weights(p: &Params, x: &Windows, horizon: usize, rng: &mut Rng) -> Vec<f32> {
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
fn sample_rows(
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
    (0..n * steps)
        .filter(|&r| keep[r / steps] && hess[r] > 0.0)
        .map(|r| r as u32)
        .collect()
}
