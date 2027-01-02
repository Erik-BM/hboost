use crate::binning::Binner;
use crate::channels::{aligned, BinnedChannel, BIN_SAMPLE};
#[cfg(feature = "cuda")]
use crate::cuda::Gpus;
use crate::cuda::{EvalStart, Kept, Start, Trainer, Tuning};
use crate::data::Windows;
use crate::dropout::{scale, scaled, Dropout};
use crate::features::{Channel, Stat};
use crate::grower::{step_bins, Cell, Column, Grower, Layout, Node, Table, Tree};
use crate::leaves::{LeafFit, LeafFitter};
use crate::metric::{EvalUnits, Judge};
use crate::monotone::enforce;
use crate::objective::softmax;
use crate::params::{Params, Strategy};
use crate::prepared::Prepared;
use crate::rng::Rng;
use crate::sampling::{bag_weights, kept_rows, projection, sample_rows, Candidates, Draw, Gains};
use crate::targets::Targets;
use crate::{ensure, Error, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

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

/// Blocks of consecutive training windows. The forecasts that `neighbors` read in training leave
/// out the reader's own block: a forecast fitted to a window gives away part of what the window's
/// other steps have in common, which it cannot do for new data.
pub(crate) const FOLDS: usize = 5;

/// With `colsample_gain`, every how many rounds trees may split on all columns again. The first one
/// is such a round, since nothing is known before it.
const FULL_ROUND_EVERY: usize = 10;

/// What a tree is fitted with, and the forecasts that it corrects.
enum Device<'a, const W: usize> {
    /// Buffers for histograms are recycled between trees.
    Cpu(&'a [f32], &'a mut Vec<Vec<Cell<W>>>),
    /// The model that the forecasts are from: 0 is the one that is wanted, the others lack a fold each.
    Gpu(&'a mut Trainer, usize),
}

/// Channels that some tree splits on.
pub(crate) struct Used {
    past: Vec<bool>,
    future: Vec<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub(crate) params: Params,
    pub(crate) length: usize,
    pub(crate) n_features: usize,
    pub(crate) n_future: usize,
    pub(crate) horizon: usize,
    pub(crate) n_targets: usize,
    /// Raw channels first, then rolling ones, then raw ones again with a single set of edges
    /// for seasonal columns (from `seasonal_from` on; the first ones if they already qualify).
    pub(crate) past: Vec<BinnedChannel>,
    pub(crate) seasonal_from: usize,
    pub(crate) future: Vec<BinnedChannel>,
    /// Constant per output of a tree row, added to the baseline.
    pub(crate) bias: Vec<f32>,
    /// Round by round, `trees_per_round` each.
    pub(crate) trees: Vec<Tree>,
    /// With `neighbors`, the bins of each output's forecast before every round.
    pub(crate) forecast_bins: Vec<Vec<Binner>>,
    /// Whether every forecast needs starting values.
    pub(crate) needs_init: bool,
    /// With `balance`, what every target is divided by before the trees see it.
    #[serde(default)]
    pub(crate) sizes: Vec<f32>,
    /// The loss on the evaluation data before the first tree. Not saved.
    #[serde(skip)]
    pub(crate) start_loss: Option<f64>,
    /// See `Model::kept_loss`. Not saved.
    #[serde(skip)]
    pub(crate) kept_loss: Option<f64>,
    /// With `early_stopping_per_output` or `rounds_per_output`, the rounds of every group of outputs, as
    /// `group` numbers them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) best_rounds: Vec<usize>,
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

/// How to train on the GPUs that `gpus` names, as `Gpus::of` reads it.
#[cfg(feature = "cuda")]
fn on_gpus(gpus: Option<&[u32]>) -> std::result::Result<Tuning, Failure> {
    let gpus = Gpus::of(gpus).map_err(|e| Failure::Invalid(Error(e)))?;
    Ok(Tuning {
        gpus,
        ..Tuning::default()
    })
}

/// Like `fit`, on NVIDIA GPUs: the first one if `gpus` is `None`, all of them if it is empty, and
/// otherwise those of these numbers. The model may differ slightly, but is the same every time.
#[cfg(feature = "cuda")]
pub fn fit_on_gpu(
    params: &Params,
    train: &FitData,
    eval: Option<&FitData>,
    on_round: &mut dyn FnMut(Progress) -> bool,
    gpus: Option<&[u32]>,
) -> std::result::Result<Model, Failure> {
    fit_with(params, train, eval, on_round, Some(on_gpus(gpus)?))
}

/// Like `fit`, from inputs that were prepared before. `train` and `eval` must hold those inputs.
pub fn fit_prepared(
    params: &Params,
    prepared: &Prepared,
    train: &FitData,
    eval: Option<&FitData>,
    on_round: &mut dyn FnMut(Progress) -> bool,
) -> Result<Model> {
    fit_prepared_with(params, prepared, train, eval, on_round, None).map_err(|e| match e {
        Failure::Invalid(e) => e,
        Failure::Gpu(e) => Error(e),
    })
}

/// Like `fit_on_gpu`, from inputs that were prepared before. What it copies to the GPU stays there
/// for the next fit if there is room, and if `neighbors` are not used.
#[cfg(feature = "cuda")]
pub fn fit_prepared_on_gpu(
    params: &Params,
    prepared: &Prepared,
    train: &FitData,
    eval: Option<&FitData>,
    on_round: &mut dyn FnMut(Progress) -> bool,
    gpus: Option<&[u32]>,
) -> std::result::Result<Model, Failure> {
    let gpu = Some(on_gpus(gpus)?);
    fit_prepared_with(params, prepared, train, eval, on_round, gpu)
}

/// The tables that a training reads, and what it keeps on the GPU.
struct Tables<'a> {
    train: Cow<'a, Table>,
    eval: Option<Cow<'a, Table>>,
    units: Option<&'a EvalUnits>,
    kept: &'a Kept,
}

/// Trains on the GPU if it is told how to use it.
pub(crate) fn fit_with(
    params: &Params,
    train: &FitData,
    eval: Option<&FitData>,
    on_round: &mut dyn FnMut(Progress) -> bool,
    gpu: Option<Tuning>,
) -> std::result::Result<Model, Failure> {
    // Nothing else reads the tables, so training need not copy them.
    let prepared = Prepared::new(params, train, eval)?;
    let tables = Tables {
        train: Cow::Owned(prepared.train),
        eval: prepared.eval.map(Cow::Owned),
        units: None,
        kept: &prepared.gpu,
    };
    prepared
        .model
        .learn(params, train, eval, tables, on_round, gpu)
}

pub(crate) fn fit_prepared_with(
    params: &Params,
    prepared: &Prepared,
    train: &FitData,
    eval: Option<&FitData>,
    on_round: &mut dyn FnMut(Progress) -> bool,
    gpu: Option<Tuning>,
) -> std::result::Result<Model, Failure> {
    prepared.check(params, train, eval)?;
    params.validate(train)?;
    if let Some(e) = eval {
        params.validate(e)?;
    }
    let tables = Tables {
        train: Cow::Borrowed(&prepared.train),
        eval: prepared.eval.as_ref().map(Cow::Borrowed),
        units: prepared.units.as_ref(),
        kept: &prepared.gpu,
    };
    let model = prepared.model.clone();
    let fitted = model.learn(params, train, eval, tables, on_round, gpu);
    if let Err(Failure::Gpu(_)) = fitted {
        prepared.gpu.clear(); // Nothing says that it still works.
    }
    fitted
}

impl Model {
    /// Everything that depends on the targets or on parameters which do not shape the tables, and
    /// then the trees. `self` holds the bins.
    fn learn(
        mut self,
        params: &Params,
        train: &FitData,
        eval: Option<&FitData>,
        tables: Tables,
        on_round: &mut dyn FnMut(Progress) -> bool,
        gpu: Option<Tuning>,
    ) -> std::result::Result<Model, Failure> {
        let model = &mut self;
        model.params = params.clone();
        model.needs_init = train.init.is_some();
        model.bias = model.fit_bias(train)?;
        if params.balance > 0 {
            model.sizes = model.fit_sizes(train);
        }
        // A metric judges the evaluation data as it was before balancing.
        let judge = params.eval_metric.zip(eval);
        let judge = judge.map(|(metric, e)| Judge::new(metric, e, tables.units));
        let (mut y, mut eval_y) = (vec![], vec![]);
        let train = &model.balanced(train, &mut y);
        let eval = eval.map(|e| model.balanced(e, &mut eval_y));
        let eval = eval.as_ref();
        if params.balance > 0 {
            model.bias = model.fit_bias(train)?;
        }
        if let Some(e) = eval {
            ensure!(
                e.init.is_some() == train.init.is_some(),
                "starting values are needed for both training and evaluation data, or for neither"
            );
            if params.early_stopping_rounds > 0 {
                let start = model.start(e.x, e.init);
                let judge = judge.as_ref();
                // Without a score, no round would count as the best one.
                let score = model.judged(judge, e, &start);
                ensure!(
                    !score.is_nan(),
                    "every evaluation target is missing or has zero weight, but early stopping needs some"
                );
                // Only wape, whose sum of targets can be 0, has no finite score to start from.
                ensure!(
                    judge.is_none_or(|_| score.is_finite()),
                    "wape needs an evaluation target other than 0 to stop early"
                );
                if params.early_stopping_per_output {
                    let parts = model.judged_groups(judge, e, &start);
                    ensure!(
                        parts.iter().all(|(loss, _)| judge.map_or(!loss.is_nan(), |_| loss.is_finite())),
                        "early_stopping_per_output needs evaluation data for every target, and wape one other than 0"
                    );
                }
            }
        }
        ensure!(
            params.early_stopping_rounds == 0 || eval.is_some(),
            "early stopping needs evaluation data"
        );
        let outputs = model.leaf_outputs();
        let sketch = match params.sketch_dim {
            0 if outputs <= 8 => 8,
            0 => 4,
            dim => dim,
        };
        match sketch.min(outputs.next_power_of_two()) {
            1 => model.boost::<1>(train, eval, judge, tables, on_round, gpu),
            2 => model.boost::<2>(train, eval, judge, tables, on_round, gpu),
            4 => model.boost::<4>(train, eval, judge, tables, on_round, gpu),
            8 => model.boost::<8>(train, eval, judge, tables, on_round, gpu),
            _ => model.boost::<16>(train, eval, judge, tables, on_round, gpu),
        }
        .map_err(Failure::Gpu)?;
        Ok(self)
    }

    /// The bins of every channel, and nothing that depends on the targets.
    pub(crate) fn binned(params: &Params, d: &FitData) -> Result<Self> {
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
        Ok(Self {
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
            needs_init: false,
            sizes: vec![],
            start_loss: None,
            kept_loss: None,
            best_rounds: vec![],
        })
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

    /// Bin edges for the forecast `pred`, one set per output of a row, that suit these `rows`.
    fn bin_forecasts(
        &self,
        pred: &[f32],
        rows: impl Iterator<Item = usize> + Clone,
    ) -> Vec<Binner> {
        let outputs = self.row_outputs();
        (0..outputs)
            .map(|o| {
                let sample = rows.clone().map(|r| pred[r * outputs + o]);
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
    pub(crate) fn stage_targets(&self, stage: usize) -> Vec<usize> {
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
    pub(crate) fn beyond(&self, t: usize, value: f32, before: f32) -> f32 {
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

    /// Bin the inputs and lay out tree rows. Channels not in `only` are skipped.
    pub(crate) fn table(
        &self,
        x: &Windows,
        future: Option<&Windows>,
        only: Option<&Used>,
    ) -> Table {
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

    /// Where the outermost bin of an input starts, seen from the inside.
    pub(crate) fn outermost(&self, col: Column, above: bool) -> Option<f32> {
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
        fixed: Option<&Arc<Vec<u32>>>,
    ) -> (Arc<Vec<u32>>, Draw<'a, W>) {
        let (params, x, steps) = (&self.params, targets.train.x, targets.steps);
        let mut projection = projection::<W>(targets.dims, rng);
        let mut average = [1.0; W];
        if params.constrained() && targets.dims > W {
            // The first axis of the sketch follows the average output.
            projection.iter_mut().for_each(|p| p[0] = p[0].abs());
            average = std::array::from_fn(|k| f64::from(k == 0));
        }
        let rows = match fixed {
            Some(rows) => Arc::clone(rows),
            None => Arc::new(sample_rows(params, x, self.horizon, steps, hess, rng)),
        };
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

    /// The most bins of a column that varies within a window.
    #[cfg(feature = "cuda")]
    pub(crate) fn most_step_bins(&self) -> usize {
        match self.params.strategy {
            Strategy::Step => step_bins(self.horizon).max(self.params.max_bins + 1),
            _ => 0,
        }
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
        let has_terms = objective.has_terms();
        (0..n_rows)
            .into_par_iter()
            .with_min_len(256)
            .map(|r| {
                let mut out = [0.0; W];
                if has_terms {
                    let mut terms = vec![(0.0, 0.0); nq];
                    for t in 0..y_dims {
                        let y = train.y[targets.y_at(r, stage, t)];
                        if y.is_nan() {
                            continue;
                        }
                        let (w, p) = (weight(r, t), targets.pred_at(r, stage, t));
                        objective.terms(&pred[p..][..nq], y, targets.unit, &mut terms);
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

    /// The tree that corrects the forecasts of `device`, fitted to `rows`. `gains` are those of the trees
    /// before it.
    fn fit_tree<const W: usize>(
        &self,
        table: &Table,
        targets: &Targets,
        draw: &Draw<W>,
        rows: Arc<Vec<u32>>,
        gains: &mut Gains,
        device: Device<W>,
    ) -> Tree {
        let screen = |(keep, seed)| draw.candidates.screen(gains, keep, seed);
        let screened = draw.screen.map(screen);
        let candidates = screened.as_ref().unwrap_or(&draw.candidates);
        // The GPU has gradients of its own.
        let grad = match device {
            Device::Gpu(..) => vec![],
            Device::Cpu(pred, _) => self.gradients(targets, draw, table.n_rows(), pred),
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
        };
        let (nodes, leaves, weights) = match device {
            Device::Gpu(trainer, of) => {
                let fitted = trainer.fit_tree(self, &grower, draw, of, rows);
                // `boost` gives up after a tree that failed.
                fitted.unwrap_or_else(|| (vec![], vec![(vec![0.0; targets.dims], None)], vec![0.0]))
            }
            Device::Cpu(pred, pool) => {
                let grown = grower.grow(rows.to_vec(), pool);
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
        judge: Option<Judge>,
        tables: Tables,
        on_round: &mut dyn FnMut(Progress) -> bool,
        gpu: Option<Tuning>,
    ) -> std::result::Result<(), String> {
        let params = self.params.clone();
        let Tables {
            train: mut table,
            eval: eval_table,
            units: _,
            kept,
        } = tables;
        let judge = judge.as_ref();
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
        let folds = if params.neighbors == (0, 0) { 0 } else { FOLDS };
        let (sum, total) = self.losses(train, &pred);
        let mut train_loss = sum / total;
        let mut held_out = eval
            .zip(eval_table)
            .map(|(e, table)| (e, table, self.start(e.x, e.init)));
        let per_output = params.early_stopping_rounds > 0 && params.early_stopping_per_output;
        // With a GPU, `pred`, `without` and the forecasts of `held_out` stay as they are, and it has the current
        // ones. `neighbors` change the inputs of the evaluation data every round, so it stays on the CPU with them.
        let on_gpu = |tuning| {
            let start = Start {
                model: self,
                table: &table,
                targets: &targets,
                width: W,
                hess: &hess,
                pred: &pred,
                total,
                folds,
                kept,
                eval: (held_out.as_ref())
                    .filter(|_| params.neighbors == (0, 0))
                    .map(|(e, table, pred)| EvalStart {
                        table,
                        data: **e,
                        judge,
                        pred,
                        per_output,
                    }),
            };
            Trainer::new(start, tuning)
        };
        let mut trainer = gpu.map(on_gpu).transpose()?;
        let judged_on_gpu = trainer.as_ref().is_some_and(Trainer::has_eval);
        // Also the start is judged there, so that every round is compared with sums of the same kind.
        let start_score = trainer.as_mut().and_then(Trainer::judge);
        if let Some(error) = trainer.as_ref().and_then(Trainer::error) {
            return Err(error);
        }
        self.start_loss = held_out.as_ref().map(|(e, _, p)| match &start_score {
            Some(score) => score.all,
            None => self.judged(judge, e, p),
        });
        let mut best = (0, self.start_loss);
        // The best round of every group of outputs, its loss and its weight.
        let mut groups: Vec<(usize, f64, f64)> = match &held_out {
            Some((e, _, p)) if per_output => {
                let losses = match start_score {
                    Some(score) => score.groups,
                    None => self.judged_groups(judge, e, p),
                };
                losses.into_iter().map(|(l, n)| (0, l, n)).collect()
            }
            _ => vec![],
        };
        // With a metric, every output of the evaluation data as it was after its best round. On a GPU, it has them.
        let mut stopped_at = match &held_out {
            Some((_, _, p)) if per_output && judge.is_some() && !judged_on_gpu => p.clone(),
            _ => vec![],
        };
        // A stream per stage, so that no step depends on how many follow it.
        let mut rngs: Vec<Rng> = (0..stages as u64)
            .map(|stage| Rng::stream(params.seed, stage))
            .collect();
        let exact = dims <= W
            && params.subsample == 1.0
            && params.bagging_temperature == 0.0
            && params.colsample * params.colsample_split == 1.0;

        let fold = |r: usize| r / steps * FOLDS / train.x.n_samples;
        // Forecasts for all rows by a model that never saw one fold's targets. It needs its own trees:
        // splits chosen with a window's targets give them away as much as leaf values do.
        let mut without = vec![pred.clone(); if trainer.is_none() { folds } else { 0 }];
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
        // Without subsampling, the rows of a stage are the same in every tree, and so are those of each
        // fold's models: they are built once and shared.
        let fixed: Vec<Fixed> = match params.subsample == 1.0 {
            true => (0..stages)
                .map(|stage| {
                    let keep = vec![true; train.x.n_samples];
                    let rows = kept_rows(&keep, steps, &hess[stage]);
                    let seen = (0..folds)
                        .map(|k| {
                            let seen = rows.iter().copied().filter(|&r| fold(r as usize) != k);
                            Arc::new(seen.collect())
                        })
                        .collect();
                    (Arc::new(rows), seen)
                })
                .collect(),
            false => vec![],
        };
        let mut pool = vec![];
        let mut dropout = Dropout::new(&params);
        // What the trees weighed in the best round.
        let mut best_factors = vec![];
        // No output takes anything from trees after the largest of its given rounds.
        let most = params.rounds_per_output.iter().max();
        let rounds = most.map_or(params.n_estimators, |&r| r.min(params.n_estimators));
        for round in 1..=rounds {
            // A round makes many short parallel calls. Running it inside the pool spares each of them
            // a hand-over to a sleeping worker thread. `on_round` stays on the caller's thread.
            let full_round = params.colsample_gain == 1.0 || (round - 1) % FULL_ROUND_EVERY == 0;
            let progress = rayon::scope(|_| {
                let mut binners = vec![];
                if folds > 0 {
                    let rows = forecast_sample(table.n_rows(), params.seed);
                    match &mut trainer {
                        Some(trainer) => {
                            let sample = trainer.sample_forecasts(&rows).unwrap_or_default();
                            binners = self.bin_forecasts(&sample, 0..sample.len() / dims / stages);
                            trainer.set_forecasts(&binners);
                        }
                        None => {
                            let honest = honest(&without);
                            binners = self.bin_forecasts(&honest, rows.into_iter());
                            table.to_mut().set_forecasts(&honest, &binners);
                        }
                    }
                }
                if let Some((_, table, p)) = held_out.as_mut().filter(|_| folds > 0) {
                    table.to_mut().set_forecasts(p, &binners);
                }
                // Trees are kept as grown; `dropout` has what each round of them weighs now.
                let dropped = dropout.draw();
                for stage in 0..stages {
                    let taken: Vec<Tree> = dropped
                        .iter()
                        .map(|&r| scaled(&self.trees[r * stages + stage], -dropout.factors[r]))
                        .collect();
                    let held_out = held_out.as_mut().map(|(_, table, p)| (&**table, p));
                    self.shift(&table, &taken, stage, &mut trainer, &mut pred, held_out);
                }
                let (mut grew, mut saw_all) = (false, true);
                for stage in 0..stages {
                    let all = full_round || look_again[stage];
                    let (columns, hess, rng) = (&columns[stage], &hess[stage], &mut rngs[stage]);
                    let fixed = fixed.get(stage);
                    let (rows, draw) = self.draw::<W>(
                        &targets,
                        stage,
                        round,
                        columns,
                        &binners,
                        hess,
                        all,
                        rng,
                        fixed.map(|f| &f.0),
                    );
                    for (k, gains) in gains_without.iter_mut().enumerate() {
                        let seen = match fixed {
                            Some(f) => Arc::clone(&f.1[k]),
                            None => Arc::new(
                                rows.iter()
                                    .copied()
                                    .filter(|&r| fold(r as usize) != k)
                                    .collect(),
                            ),
                        };
                        let gains = &mut gains[stage];
                        match &mut trainer {
                            Some(trainer) => {
                                let on = Device::Gpu(trainer, k + 1);
                                let tree = self.fit_tree(&table, &targets, &draw, seen, gains, on);
                                trainer.add_tree(&table, &tree, stage, k + 1);
                            }
                            None => {
                                let on = Device::Cpu(&without[k], &mut pool);
                                let tree = self.fit_tree(&table, &targets, &draw, seen, gains, on);
                                self.add_stage(&table, &[&tree], stage, &mut without[k]);
                            }
                        }
                    }
                    let gains = &mut gains[stage];
                    let on = match &mut trainer {
                        Some(trainer) => Device::Gpu(trainer, 0),
                        None => Device::Cpu(&pred, &mut pool),
                    };
                    let tree = self.fit_tree(&table, &targets, &draw, rows, gains, on);
                    grew |= !tree.nodes.is_empty();
                    saw_all &= all;
                    look_again[stage] = tree.nodes.is_empty() && !all;
                    self.trees.push(tree);
                    let tree = [self.trees.last().unwrap()];
                    match &mut trainer {
                        Some(trainer) => trainer.add_tree(&table, tree[0], stage, 0),
                        None => self.add_stage(&table, &tree, stage, &mut pred),
                    }
                    if let Some((_, table, p)) = &mut held_out {
                        match trainer.as_mut().filter(|_| judged_on_gpu) {
                            Some(trainer) => trainer.add_eval(table, tree[0], stage),
                            None => self.add_stage(table, &tree, stage, p),
                        }
                    }
                }
                // The new trees were fitted to what the dropped ones explain too, so they share it. They have
                // `learning_rate` of it, and this way the sum of both keeps all that the dropped ones had.
                let (k, rate) = (dropped.len() as f32, params.learning_rate);
                let share = if dropped.is_empty() {
                    1.0
                } else {
                    1.0 / (k + rate)
                };
                for stage in 0..stages {
                    let mut back = vec![];
                    for &r in &dropped {
                        let factor = dropout.factors[r] * k * share;
                        back.push(scaled(&self.trees[r * stages + stage], factor));
                    }
                    if !dropped.is_empty() {
                        let new = &self.trees[(round - 1) * stages + stage];
                        back.push(scaled(new, share - 1.0));
                    }
                    let held_out = held_out.as_mut().map(|(_, table, p)| (&**table, p));
                    self.shift(&table, &back, stage, &mut trainer, &mut pred, held_out);
                }
                dropped
                    .iter()
                    .for_each(|&r| dropout.factors[r] *= k * share);
                dropout.factors.push(share);
                let (loss, score) = match &mut trainer {
                    Some(trainer) => trainer.loss(),
                    None => (self.loss(train, &pred), None),
                };
                let last_loss = std::mem::replace(&mut train_loss, loss);
                // The loss of bids is negative.
                let moved = train_loss < last_loss * (1.0 - 1e-6 * last_loss.signum());
                if !grew && saw_all && exact && !moved && params.drop_rate == 0.0 {
                    self.trees.truncate((round - 1) * stages);
                    return None; // Every later round would repeat this one.
                }
                if params.neighbors != (0, 0) {
                    self.forecast_bins.push(binners);
                }
                let eval_loss = held_out.as_ref().map(|(e, _, p)| match &score {
                    Some(score) => score.all,
                    None => self.judged(judge, e, p),
                });
                if eval_loss < best.1.map(|loss| loss - params.tol) {
                    best = (round, eval_loss);
                    best_factors.clone_from(&dropout.factors);
                }
                if let Some((e, _, p)) = held_out.as_ref().filter(|_| per_output) {
                    let losses = match score {
                        Some(score) => score.groups,
                        None => self.judged_groups(judge, e, p),
                    };
                    let mut better = vec![false; groups.len()];
                    for ((group, (loss, _)), better) in
                        groups.iter_mut().zip(losses).zip(&mut better)
                    {
                        if loss < group.1 - params.tol {
                            (group.0, group.1) = (round, loss);
                            *better = true;
                        }
                    }
                    match trainer.as_mut().filter(|_| judged_on_gpu) {
                        Some(trainer) => trainer.keep(&better),
                        None => {
                            for (o, (kept, &now)) in stopped_at.iter_mut().zip(p).enumerate() {
                                if better[self.group(o % self.outputs())] {
                                    *kept = now;
                                }
                            }
                        }
                    }
                }
                Some(Progress {
                    round,
                    train_loss,
                    eval_loss,
                })
            });
            if let Some(error) = trainer.as_ref().and_then(Trainer::error) {
                return Err(error);
            }
            let go = progress.is_some_and(&mut *on_round);
            let patience = params.early_stopping_rounds;
            // Per output, training goes on while any group still has patience.
            let last = groups.iter().map(|g| g.0).max().unwrap_or(best.0);
            if !go || (patience > 0 && round - last >= patience) {
                break;
            }
        }
        if per_output {
            self.best_rounds = groups.iter().map(|g| g.0).collect();
            best.0 = self.best_rounds.iter().copied().max().unwrap_or(0);
            let (sum, n) = groups
                .iter()
                .fold((0.0, 0.0), |(sum, n), g| (sum + g.1 * g.2, n + g.2));
            // A metric need not add up over the groups, as forecasts are sorted, so it is measured anew.
            self.kept_loss = match (judge, &held_out) {
                (Some(j), Some((e, _, _))) => {
                    Some(match trainer.as_mut().filter(|_| judged_on_gpu) {
                        Some(trainer) => {
                            let kept = trainer.judge_kept();
                            match trainer.error() {
                                Some(error) => return Err(error),
                                None => kept.unwrap_or(f64::NAN),
                            }
                        }
                        None => self.judged(Some(j), e, &stopped_at),
                    })
                }
                _ => Some(sum / n),
            };
        } else if params.early_stopping_rounds > 0 {
            self.kept_loss = best.1;
        }
        if !params.rounds_per_output.is_empty() {
            let trained = self.trees.len() / stages;
            let given = params.rounds_per_output.iter();
            self.best_rounds = given.map(|&r| r.min(trained)).collect();
        }
        if params.early_stopping_rounds > 0 {
            self.trees.truncate(best.0 * stages);
            self.forecast_bins.truncate(best.0);
            dropout.factors = best_factors;
        }
        for (round, factor) in self.trees.chunks_mut(stages).zip(dropout.factors) {
            round.iter_mut().for_each(|tree| scale(tree, factor));
        }
        if !self.best_rounds.is_empty() {
            self.silence_stopped();
        }
        Ok(())
    }

    /// Adds `trees`, all of them the `stage`-th tree of their round, to the forecasts of the training and
    /// evaluation data.
    fn shift(
        &self,
        table: &Table,
        trees: &[Tree],
        stage: usize,
        trainer: &mut Option<Trainer>,
        pred: &mut [f32],
        held_out: Option<(&Table, &mut Vec<f32>)>,
    ) {
        if trees.is_empty() {
            return;
        }
        let all: Vec<&Tree> = trees.iter().collect();
        match trainer {
            Some(trainer) => all
                .iter()
                .for_each(|t| trainer.add_tree(table, t, stage, 0)),
            None => self.add_stage(table, &all, stage, pred),
        }
        if let Some((table, pred)) = held_out {
            match trainer.as_mut().filter(|t| t.has_eval()) {
                Some(trainer) => all.iter().for_each(|t| trainer.add_eval(table, t, stage)),
                None => self.add_stage(table, &all, stage, pred),
            }
        }
    }

    /// The group that stops as one with output `o` of a window: a target and quantile, or a target
    /// for classes, whose scores only mean something together.
    pub(crate) fn group(&self, o: usize) -> usize {
        let (nq, k) = (self.n_quantiles(), self.n_targets);
        match self.params.objective.is_classes() {
            true => o / nq % k,
            false => o % (k * nq),
        }
    }

    /// What early stopping watches: the metric if there is one, else the loss.
    fn judged(&self, judge: Option<&Judge>, d: &FitData, pred: &[f32]) -> f64 {
        judge.map_or_else(|| self.loss(d, pred), |j| self.metric(j, pred))
    }

    /// `judged` of every group, and its weight.
    fn judged_groups(&self, judge: Option<&Judge>, d: &FitData, pred: &[f32]) -> Vec<(f64, f64)> {
        judge.map_or_else(
            || self.group_losses(d, pred),
            |j| self.metric_groups(j, pred),
        )
    }

    /// `loss` of every group, and its weight.
    fn group_losses(&self, d: &FitData, pred: &[f32]) -> Vec<(f64, f64)> {
        let (nq, outputs) = (self.n_quantiles(), self.outputs());
        let y_dims = outputs / nq;
        let classes = self.params.objective.is_classes();
        let n_groups = self.n_targets * if classes { 1 } else { nq };
        let mut sums = vec![(0.0, 0.0); n_groups];
        for (i, p) in pred.chunks(outputs).enumerate() {
            let y = &d.y[i * y_dims..][..y_dims];
            let w = |t: usize| d.weight.map_or(1.0, |w| w[i * y_dims + t]) as f64;
            let mut add = |o: usize, loss: f64, own: f64| {
                let sum = &mut sums[self.group(o)];
                (sum.0, sum.1) = (sum.0 + loss, sum.1 + own);
            };
            for (t, &target) in y.iter().enumerate().filter(|(_, y)| !y.is_nan()) {
                let p = &p[t * nq..][..nq];
                if classes {
                    let (loss, own) = self.params.objective.class_loss(p, target);
                    add(t * nq, w(t) * loss, w(t) * own);
                    continue;
                }
                for (q, &p) in p.iter().enumerate() {
                    let o = t * nq + q;
                    add(o, w(t) * self.params.objective.loss(p, target, o), w(t));
                }
            }
        }
        sums.into_iter().map(|(sum, n)| (sum / n, n)).collect()
    }

    /// The loss or the metric of `eval`, of all outputs and of every group, from all trees on the CPU.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn judged_on_cpu(
        &self,
        eval: &FitData,
        units: Option<&EvalUnits>,
    ) -> (f64, Vec<(f64, f64)>) {
        let judge = self.params.eval_metric.map(|m| Judge::new(m, eval, units));
        let mut y = vec![];
        let balanced = self.balanced(eval, &mut y);
        let table = self.table(eval.x, eval.future, None);
        let mut pred = self.start(eval.x, eval.init);
        for (i, tree) in self.trees.iter().enumerate() {
            self.add_stage(&table, &[tree], i % self.trees_per_round(), &mut pred);
        }
        let judge = judge.as_ref();
        (
            self.judged(judge, &balanced, &pred),
            self.judged_groups(judge, &balanced, &pred),
        )
    }

    /// Takes from every tree what it would add to a group after that group's best round.
    fn silence_stopped(&mut self) {
        let (stages, dims, nq) = (
            self.trees_per_round(),
            self.leaf_outputs(),
            self.n_quantiles(),
        );
        // The group behind every output of the trees of each stage.
        let behind: Vec<Vec<usize>> = (0..stages)
            .map(|s| {
                let targets = self.stage_targets(s);
                (0..dims)
                    .map(|d| self.group(targets[d / nq] * nq + d % nq))
                    .collect()
            })
            .collect();
        for (i, tree) in self.trees.iter_mut().enumerate() {
            let stopped: Vec<bool> = behind[i % stages]
                .iter()
                .map(|&g| i / stages >= self.best_rounds[g])
                .collect();
            for values in [&mut tree.values, &mut tree.slopes] {
                for leaf in values.chunks_mut(dims) {
                    let silent = leaf.iter_mut().zip(&stopped).filter(|(_, s)| **s);
                    silent.for_each(|(v, _)| *v = 0.0);
                }
            }
        }
    }

    /// The rounds of every group of outputs, as found with `early_stopping_per_output` or given by
    /// `rounds_per_output`, else none:
    /// `n_targets x n_quantiles`, row-major, with one column for classes.
    pub fn best_rounds(&self) -> &[usize] {
        &self.best_rounds
    }

    /// The loss on the evaluation data of what early stopping kept, if the model was just trained
    /// with it. With `early_stopping_per_output` every group counts at its own best round.
    pub fn kept_loss(&self) -> Option<f64> {
        self.kept_loss
    }

    /// Weighted mean loss over observed targets.
    fn loss(&self, d: &FitData, pred: &[f32]) -> f64 {
        let (sum, n) = self.losses(d, pred);
        sum / n
    }

    /// The weighted loss, and the weights. Those are the same for every `pred`.
    fn losses(&self, d: &FitData, pred: &[f32]) -> (f64, f64) {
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
        parts
            .into_iter()
            .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
    }

    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// Boosting rounds kept. In each, `Strategy::Causal` grows one tree per step and `chain` one
    /// per target.
    pub fn n_rounds(&self) -> usize {
        self.trees.len() / self.trees_per_round()
    }

    /// The loss on the evaluation data before the first tree, if the model was just trained with some.
    pub fn start_loss(&self) -> Option<f64> {
        self.start_loss
    }

    /// `(horizon, n_targets, n_quantiles)` of a forecast.
    pub fn output_shape(&self) -> (usize, usize, usize) {
        (self.horizon, self.n_targets, self.n_quantiles())
    }

    pub(crate) fn check_inputs(&self, x: &Windows, future: Option<&Windows>) -> Result<()> {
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

/// The rows of a stage that every tree of it has without subsampling, and those of each fold's models.
type Fixed = (Arc<Vec<u32>>, Vec<Arc<Vec<u32>>>);

/// The tree rows whose forecasts set the bin edges. They are drawn at random, as rows at regular
/// distances could all be of the same few steps.
fn forecast_sample(n_rows: usize, seed: u64) -> Vec<usize> {
    if n_rows <= BIN_SAMPLE {
        return (0..n_rows).collect();
    }
    let mut rng = Rng::new(seed);
    (0..BIN_SAMPLE).map(|_| rng.below(n_rows)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_of_forecasts_see_every_step() {
        let steps = 24;
        assert_eq!(forecast_sample(48, 0), (0..48).collect::<Vec<_>>());
        // Twice as many rows as are examined, and more.
        for windows in [BIN_SAMPLE / 12, BIN_SAMPLE / 5] {
            let mut seen = vec![0usize; steps];
            for r in forecast_sample(windows * steps, 0) {
                seen[r % steps] += 1;
            }
            let fair = BIN_SAMPLE / steps;
            assert!(
                seen.iter().all(|n| n.abs_diff(fair) < fair / 10),
                "{seen:?}"
            );
        }
    }
}
