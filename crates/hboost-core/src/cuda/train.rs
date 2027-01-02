//! What one GPU does for its part of the rows: gradients, histograms, splits, rows, forecasts and the loss.
//! What leaves hold is in leaves.rs, and trainer.rs puts the parts together.

use super::clock::{self, Cpu};
use super::code;
use super::device::{address, blocks, bound, download, launch, maybe, room, upload, Slot, CHUNK};
use super::leaves::{Job, LeafKernels};
use super::{Start, Tuning};
use crate::binning::Binner;
use crate::booster::FOLDS;
use crate::grower::{better, Column, Draw, Grower, Node, Split, Table, Tree};
use crate::params::{ClassLoss, Objective, Strategy};
use crate::sampling;
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, DeviceRepr, DriverError,
};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Threads of a block that computes what leaves gain, one for each. A block stays on one processor of the
/// GPU, so small ones keep more of them busy.
const ANSWERERS: usize = 8;

/// The room for the edges between the bins of a forecast. There are at most 253.
const EDGES: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Question {
    slot: Slot,
    threshold: u32,
    missing_left: u32,
    steps: u32,
    unused: u32,
}

/// Addresses on the GPU, 0 for what there is not.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Targets {
    y: u64,
    pred: u64,
    weight: u64,
    bag: u64,
    terms: u64,
    outputs: u64,
    targets: u64,
    quantiles: u64,
    width: u32,
    y_width: u32,
    dims: u32,
    each: u32,
    steps: u32,
    delta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Classes {
    weights: u64,
    kind: u32,
    strength: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Search {
    unit: [f64; 18],
    average: [f64; 16],
    l1: f64,
    l2: f64,
    min_gain: f64,
    min_n: f64,
    min_h: f64,
    noise: [f64; 2],
    seed: [u64; 2],
    wanted: [u32; 2],
    columns: u32,
    windowed: u32,
    window_bins: u32,
    step_bins: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Found {
    pub(super) gain: f64,
    key: f64,
    pub(super) left: u32,
    threshold: u32,
    missing_left: u32,
    pub(super) is_split: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DeviceNode {
    question: Question,
    left: i32,
    right: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Spread {
    rates: u64,
    across: u64,
    n_targets: u32,
    each: u32,
    step: u32,
    target: u32,
    chain: u32,
    causal: u32,
    gap_sign: i32,
    constrained: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Folds {
    preds: u64,
    n_folds: u32,
    n_windows: u32,
    steps: u32,
    width: u32,
    first_window: u32,
    unused: u32,
}

// SAFETY: all of them are plain numbers, laid out like the structs in common.h and train.cu.
unsafe impl DeviceRepr for Question {}
unsafe impl DeviceRepr for Targets {}
unsafe impl DeviceRepr for Classes {}
unsafe impl DeviceRepr for Search {}
unsafe impl DeviceRepr for Found {}
unsafe impl DeviceRepr for DeviceNode {}
unsafe impl DeviceRepr for Spread {}
unsafe impl DeviceRepr for Folds {}

pub(super) struct Kernels {
    histogram: CudaFunction,
    count_windows: CudaFunction,
    gather: CudaFunction,
    add_windows: CudaFunction,
    add_sums: CudaFunction,
    class_terms: CudaFunction,
    bid_terms: CudaFunction,
    gradients: CudaFunction,
    measure: CudaFunction,
    quantize: CudaFunction,
    search: CudaFunction,
    question: CudaFunction,
    gains: CudaFunction,
    count_left: CudaFunction,
    move_rows: CudaFunction,
    add_tree: CudaFunction,
    loss: CudaFunction,
    read_forecasts: CudaFunction,
    bin_forecasts: CudaFunction,
    pub(super) eval_forecasts: CudaFunction,
    pub(super) eval_sums: CudaFunction,
    pub(super) eval_keep: CudaFunction,
}

impl Kernels {
    pub(super) fn new(
        train: &Arc<CudaModule>,
        histogram: &Arc<CudaModule>,
        width: usize,
    ) -> Result<Self, DriverError> {
        let by_width = |name: &str| train.load_function(&format!("{name}_{width}"));
        let plain = |name: &str| train.load_function(name);
        Ok(Self {
            histogram: histogram.load_function(&format!("histogram_{width}"))?,
            count_windows: histogram.load_function("count_windows")?,
            gather: histogram.load_function("gather_values")?,
            add_windows: histogram.load_function(&format!("add_windows_{width}"))?,
            add_sums: histogram.load_function("add_sums")?,
            class_terms: plain("class_terms")?,
            bid_terms: plain("bid_terms")?,
            gradients: by_width("gradients")?,
            measure: by_width("measure")?,
            quantize: by_width("quantize")?,
            search: by_width("search")?,
            question: by_width("question")?,
            gains: by_width("gains")?,
            count_left: plain("count_left")?,
            move_rows: plain("move_rows")?,
            add_tree: plain("add_tree")?,
            loss: plain("loss")?,
            read_forecasts: plain("read_forecasts")?,
            bin_forecasts: plain("bin_forecasts")?,
            eval_forecasts: plain("eval_forecasts")?,
            eval_sums: plain("eval_sums")?,
            eval_keep: plain("eval_keep")?,
        })
    }
}

/// What trainings on the same table share on the GPUs, for every part.
#[derive(Default)]
pub(crate) struct Kept(Mutex<Vec<Held>>);

impl Kept {
    pub(super) fn lock(&self) -> MutexGuard<'_, Vec<Held>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Gives it all up.
    pub fn clear(&self) {
        self.lock().clear();
    }

    /// Whether the inputs of the evaluation data are still on the lead.
    #[cfg(test)]
    pub(super) fn holds_eval_inputs(&self) -> bool {
        self.lock().iter().any(|h| h.eval.is_some())
    }

    /// Whether the inputs of every part are still on its GPU.
    #[cfg(test)]
    pub(super) fn holds_inputs(&self) -> bool {
        let held = self.lock();
        !held.is_empty() && held.iter().all(|h| h.inputs.is_some())
    }
}

/// The bins of a table and the values behind them, as the GPU has them.
pub(super) type Inputs = (Arc<CudaSlice<u8>>, Arc<CudaSlice<f32>>);

/// What stays on the GPU of one part between two fits. Dropping it binds the context to the thread, which may not be the one
/// that trained, as freeing `inputs` needs that.
pub(super) struct Held {
    context: Arc<CudaContext>,
    /// The part that this is for: its GPU and its windows among all.
    ordinal: usize,
    windows: Range<usize>,
    /// The table of the part, so that it is not cut again. None if the part is the whole table.
    table: Option<Table>,
    inputs: Option<Inputs>,
    /// Those of the evaluation data, on the lead.
    eval: Option<Inputs>,
}

impl Drop for Held {
    fn drop(&mut self) {
        // Nothing is left to do about a failure.
        let _ = self.context.bind_to_thread();
    }
}

impl Held {
    pub(super) fn new(context: Arc<CudaContext>, windows: Range<usize>) -> Self {
        Self {
            ordinal: context.ordinal(),
            windows,
            table: None,
            inputs: None,
            eval: None,
            context,
        }
    }

    /// Whether this is for a part with these windows on this GPU.
    pub(super) fn is_for(&self, ordinal: usize, windows: &Range<usize>) -> bool {
        self.ordinal == ordinal && self.windows == *windows
    }

    /// The inputs, which are `bins` and `raw`, copied unless they are there. They stay for the next training if
    /// `keep` is set and at least half of the memory of the GPU is still free.
    fn inputs(
        &mut self,
        stream: &Arc<CudaStream>,
        bins: &[u8],
        raw: &[f32],
        keep: bool,
    ) -> Result<Inputs, DriverError> {
        copied(&self.context, &mut self.inputs, stream, bins, raw, keep)
    }

    /// The same for the inputs of the evaluation data, which `neighbors` never write into here.
    pub(super) fn eval_inputs(
        &mut self,
        stream: &Arc<CudaStream>,
        bins: &[u8],
        raw: &[f32],
    ) -> Result<Inputs, DriverError> {
        copied(&self.context, &mut self.eval, stream, bins, raw, true)
    }
}

/// See `Held::inputs`.
fn copied(
    context: &CudaContext,
    held: &mut Option<Inputs>,
    stream: &Arc<CudaStream>,
    bins: &[u8],
    raw: &[f32],
    keep: bool,
) -> Result<Inputs, DriverError> {
    let inputs = match held.take() {
        Some(inputs) => inputs,
        None => (
            Arc::new(upload(stream, bins)?),
            Arc::new(upload(stream, raw)?),
        ),
    };
    let room = || {
        let info = context.mem_get_info();
        info.is_ok_and(|(free, total)| free >= total / 2)
    };
    *held = (keep && room()).then(|| inputs.clone());
    Ok(inputs)
}

/// What a tree of one stage of a round is fitted to, and how it moves the forecasts.
pub(super) struct Stage {
    /// The weight of every row without that of its bag.
    hess: CudaSlice<f32>,
    /// The weights of rows in a line's middle; None if all are equal.
    pub row_weight: Option<CudaSlice<f32>>,
    outputs: CudaSlice<u32>,
    targets: CudaSlice<u32>,
    rates: CudaSlice<f32>,
    /// The first step and target that the tree changes.
    start: (usize, usize),
}

/// The columns of the last search, as the kernels get them.
struct Columns {
    cols: Vec<Column>,
    bins: Vec<usize>,
    /// The first ones are constant within a window.
    windowed: usize,
    slots: CudaSlice<Slot>,
    n_bins: CudaSlice<u32>,
    signs: CudaSlice<i32>,
}

/// Where the values of a leaf's windows are added up, if windows have several rows.
struct Windows {
    list: CudaSlice<u32>,
    values: CudaSlice<u32>,
    found: CudaSlice<u32>,
    /// How often sums are halved, so that they are no larger than the values of a row.
    shift: u32,
}

/// What a histogram adds up: rows, or windows as sums of their rows. These are addresses on the GPU, 0 for
/// what there is not. See `fill` in histogram.cu.
#[derive(Clone, Copy)]
struct Entries {
    rows: u64,
    n: usize,
    found: u64,
    steps: u32,
    values: u64,
    stride: u32,
    by_row: u32,
    shift: u32,
}

/// The histogram of a leaf, with the rows that go left in the split that was found for it. There are no
/// sums if something went wrong.
pub(crate) struct Hist {
    pub(super) sums: Option<CudaSlice<i64>>,
    pub(super) left: usize,
}

impl Drop for Hist {
    fn drop(&mut self) {
        if let Some(sums) = self.sums.take() {
            let stream = Arc::clone(sums.stream());
            bound(&stream, sums);
        }
    }
}

/// A leaf that was divided ahead of time. `own` is the histogram of its smaller child, and `sides` the best
/// splits of the smaller child and of the other one.
pub(super) struct Cached {
    rows: Range<usize>,
    pub(super) own: CudaSlice<i64>,
    pub(super) sides: [Option<(Split, usize)>; 2],
}

/// The search of a speculated child whose result is not downloaded yet.
struct Pending {
    rows: Range<usize>,
    own: CudaSlice<i64>,
    found: CudaSlice<Found>,
    draws: [Option<Draw>; 2],
}

/// The windows of a part, and everything that training changes and reads for their rows, which are numbered
/// from 0.
pub(super) struct Part {
    /// Its first window among those of all parts, and how many those have.
    pub(super) first_window: usize,
    n_windows: usize,
    /// None if the part is the whole table, which is then the one that is given.
    pub(super) table: Option<Table>,
    pub(super) stream: Arc<CudaStream>,
    pub(super) kernels: Arc<Kernels>,
    pub(super) leaf_kernels: Arc<LeafKernels>,
    max_shared: usize,
    pub(super) tuning: Tuning,
    /// Of the sketch.
    width: usize,
    /// The most bins of a column that is constant within a window, and of others.
    window_bins: usize,
    step_bins: usize,
    /// Rows, and how many of them a window has.
    pub(super) n: usize,
    pub(super) steps: usize,
    /// Outputs and targets of a row, outputs of a tree, and quantiles or classes of a target.
    pub(super) row_outputs: usize,
    y_width: usize,
    pub(super) dims: usize,
    each: usize,
    /// What residuals are cut off at.
    delta: f32,
    /// Shared with other trainings, unless `neighbors` write into them.
    bins: Arc<CudaSlice<u8>>,
    /// The values behind them.
    pub(super) raw: Arc<CudaSlice<f32>>,
    y: CudaSlice<f32>,
    weight: Option<CudaSlice<f32>>,
    /// The forecasts of the model, and of those without a fold of the windows each.
    preds: Vec<CudaSlice<f32>>,
    /// Where those that `neighbors` read have their bins, one for each output.
    forecasts: Option<CudaSlice<Slot>>,
    quantiles: Option<CudaSlice<f32>>,
    /// Which loss it is, for the kernels, and what it is divided by.
    loss: u32,
    pub(super) classes: Classes,
    _class_weights: CudaSlice<f32>,
    /// For classes and bids, the derivatives of the loss for every row and output of the tree.
    terms: Option<CudaSlice<f32>>,
    /// What the derivatives of a bid are divided by.
    unit: f32,
    pub(super) stages: Vec<Stage>,
    /// With `gap_sign`, what a change of each target is for the next one.
    across: CudaSlice<f32>,
    chain: Spread,
    /// Gradients and weights of the tree, and the integers that histograms add up.
    grad: CudaSlice<f32>,
    values: CudaSlice<u32>,
    /// The values of the rows of a leaf in its order, for the columns that read them by row.
    gathered: CudaSlice<u32>,
    /// Whether every weight of the tree is one, so that the count is the weight.
    unit_weight: u32,
    windows: Option<Windows>,
    pub(super) bag: Option<CudaSlice<f32>>,
    /// The rows that the last tree of every model started with. They are often the same for the next one.
    first_rows: Vec<CudaSlice<u32>>,
    pub(super) n_rows: usize,
    pub(super) rows: CudaSlice<u32>,
    moved: CudaSlice<u32>,
    /// The rows of a leaf that `speculate` moves, which `rows` keeps in their order until the leaf is divided.
    spec_rows: CudaSlice<u32>,
    counts: CudaSlice<u32>,
    columns: Option<Columns>,
    /// What every search of the tree has in common, and the spread of the gradients.
    search: Search,
    pub(super) spread: f64,
    /// Histogram buffers that are free.
    pub(super) pool: Vec<CudaSlice<i64>>,
    /// The search of a speculated child that is launched, and the leaves whose division is done.
    pending: Option<Pending>,
    cached: Vec<Cached>,
    /// The leaf that `divide` has cached, for the `children` that follow it.
    pub(super) divided: Option<Cached>,
}

impl Drop for Part {
    fn drop(&mut self) {
        // Nothing is left to do about a failure.
        let _ = self.bind();
    }
}

/// The best split over all columns that `draw` allows.
fn best(found: &[Found], draw: &Draw) -> Option<(Split, usize)> {
    let allowed =
        |&(col, f): &(usize, &Found)| f.is_split != 0 && draw.allowed.get(col) != Some(&false);
    let split = |(col, f): (usize, &Found)| Split {
        gain: f.gain,
        key: f.key,
        col,
        threshold: f.threshold as u8,
        missing_left: f.missing_left != 0,
    };
    let all = found.iter().enumerate().filter(allowed).map(split);
    let best = all.fold(None, |best, split| better(best, Some(split)))?;
    Some((best, found[best.col].left as usize))
}

impl Part {
    /// The part of `start` that has these windows.
    pub(super) fn new(
        held: &mut Held,
        start: &Start,
        windows: Range<usize>,
        tuning: Tuning,
    ) -> Result<Part, DriverError> {
        let context = Arc::clone(&held.context);
        let stream = context.default_stream();
        let max_shared = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?;
        let &Start {
            model,
            table: whole,
            targets,
            width,
            ..
        } = start;
        let steps = targets.steps;
        let n_windows = whole.n_rows() / steps;
        // A part of the table is cut when its inputs have to be copied. They are not read otherwise.
        let cut = (windows != (0..n_windows) && held.inputs.is_none())
            .then(|| whole.part(windows.clone()));
        if let Some(cut) = &cut {
            held.table = Some(cut.table.clone());
        }
        let own_table = held.table.clone();
        let table = own_table.as_ref().unwrap_or(whole);
        // Where the rows of the part are among those of the whole.
        let (first, n) = (windows.start * steps, windows.len() * steps);
        let mine = first..first + n;
        let (params, objective) = (&model.params, &model.params.objective);
        let stages = start.hess.iter().enumerate().map(|(stage, hess)| {
            let row_weight = targets.train.weight.map(|given| -> Vec<f32> {
                let rows = mine.clone().into_par_iter();
                rows.map(|r| targets.row_weight(given, r, stage)).collect()
            });
            let both = &targets.outputs[stage];
            let stage_start = model.stage_start(stage);
            let rates = (stage_start.1..model.n_targets).map(|t| model.exchange(stage_start.1, t));
            Ok(Stage {
                hess: upload(&stream, &hess[mine.clone()])?,
                row_weight: row_weight.map(|w| upload(&stream, &w)).transpose()?,
                outputs: upload(
                    &stream,
                    &both.iter().map(|b| b.1 as u32).collect::<Vec<_>>(),
                )?,
                targets: upload(
                    &stream,
                    &both.iter().map(|b| b.0 as u32).collect::<Vec<_>>(),
                )?,
                rates: upload(&stream, &rates.collect::<Vec<_>>())?,
                start: stage_start,
            })
        });
        let stages = stages.collect::<Result<_, DriverError>>()?;
        let across = |t: usize| if t > 0 { model.exchange(t - 1, t) } else { 1.0 };
        let across = upload(
            &stream,
            &(0..model.n_targets).map(across).collect::<Vec<_>>(),
        )?;

        let (kind, strength) = match objective {
            Objective::Classes { loss, .. } => match *loss {
                ClassLoss::LogLoss => (0, 0.0),
                ClassLoss::Focal(gamma) => (1, gamma),
                ClassLoss::OppositePenalty(mu) => (2, mu),
                ClassLoss::WrongSide(mu) => (3, mu),
            },
            Objective::Bid(s) => (0, *s),
            _ => (0, 0.0),
        };
        let class_weights = match objective {
            Objective::Classes { weights, .. } => upload(&stream, weights)?,
            _ => upload(&stream, &[])?,
        };
        let quantiles: Vec<f32> = (0..targets.nq)
            .filter_map(|q| objective.quantile(q))
            .collect();
        let forecast = |output: usize| {
            let col = Column::Forecast {
                output: output as u32,
                offset: 0,
            };
            Slot::new(table, col)
        };
        let forecasts: Option<Vec<Slot>> =
            (start.folds > 0).then(|| (0..model.row_outputs()).map(forecast).collect());
        let models = 0..start.folds + 1;
        let (window_bins, step_bins) = (params.max_bins + 1, model.most_step_bins());

        let (kernels, leaf_kernels) = code::kernels(&held.context, width)?;
        // `neighbors` write the bins of the forecasts into them.
        let (all_bins, all_raw) = match &cut {
            Some(part) => (&part.bins[..], &part.raw[..]),
            None => (whole.bins(), whole.raw()),
        };
        let keep = params.neighbors == (0, 0);
        let (bins, raw) = held.inputs(&stream, all_bins, all_raw, keep)?;
        let y_width = model.row_outputs() / targets.nq;
        let own_targets = first * y_width..(first + n) * y_width;
        let own_pred = first * model.row_outputs()..(first + n) * model.row_outputs();

        Ok(Self {
            first_window: windows.start,
            n_windows,
            table: own_table,
            kernels,
            leaf_kernels,
            max_shared: max_shared as usize,
            tuning,
            width,
            window_bins,
            step_bins,
            n,
            steps,
            row_outputs: model.row_outputs(),
            y_width,
            dims: targets.dims,
            each: targets.nq,
            delta: objective.bound(),
            bins,
            raw,
            y: upload(&stream, &targets.train.y[own_targets.clone()])?,
            weight: (targets.weights.as_deref())
                .map(|w| upload(&stream, &w[own_targets]))
                .transpose()?,
            preds: (models
                .clone()
                .map(|_| upload(&stream, &start.pred[own_pred.clone()])))
            .collect::<Result<_, DriverError>>()?,
            forecasts: forecasts.map(|f| upload(&stream, &f)).transpose()?,
            quantiles: match quantiles.is_empty() {
                true => None,
                false => Some(upload(&stream, &quantiles)?),
            },
            loss: match objective {
                Objective::L2 => 0,
                // The size of targets is among their weights.
                Objective::L1 | Objective::Mape => 1,
                Objective::Huber(_) => 2,
                Objective::Quantile(_) => 3,
                Objective::Classes { .. } => 4,
                Objective::Bid(_) => 5,
            },
            classes: Classes {
                weights: address(&class_weights, &stream),
                kind,
                strength,
            },
            _class_weights: class_weights,
            // SAFETY: all of these are written before anything reads them.
            terms: match objective.has_terms() {
                true => Some(unsafe { room(&stream, n * targets.dims * 2) }?),
                false => None,
            },
            unit: targets.unit,
            grad: unsafe { room(&stream, n * (width + 1)) }?,
            values: unsafe { room(&stream, n * (width + 2)) }?,
            gathered: unsafe { room(&stream, n * (width + 2)) }?,
            unit_weight: 0,
            windows: match steps {
                1 => None,
                _ => Some(Windows {
                    list: unsafe { room(&stream, n / steps) }?,
                    values: unsafe { room(&stream, n / steps * (width + 2)) }?,
                    found: unsafe { room(&stream, 1) }?,
                    shift: steps.next_power_of_two().ilog2(),
                }),
            },
            rows: unsafe { room(&stream, n) }?,
            moved: unsafe { room(&stream, n) }?,
            spec_rows: unsafe { room(&stream, n) }?,
            counts: unsafe { room(&stream, n.div_ceil(CHUNK)) }?,
            first_rows: (models.map(|_| unsafe { room(&stream, n) }))
                .collect::<Result<_, DriverError>>()?,
            n_rows: 0,
            stages,
            chain: Spread {
                rates: 0,
                across: address(&across, &stream),
                n_targets: model.n_targets as u32,
                each: targets.nq as u32,
                step: 0,
                target: 0,
                chain: params.chain.into(),
                causal: (params.strategy == Strategy::Causal).into(),
                gap_sign: params.gap_sign.into(),
                constrained: params.constrained().into(),
            },
            across,
            bag: None,
            columns: None,
            search: Search {
                unit: [0.0; 18],
                average: [0.0; 16],
                l1: 0.0,
                l2: 0.0,
                min_gain: 0.0,
                min_n: 0.0,
                min_h: 0.0,
                noise: [0.0; 2],
                seed: [0; 2],
                wanted: [0; 2],
                columns: 0,
                windowed: 0,
                window_bins: window_bins as u32,
                step_bins: step_bins as u32,
            },
            spread: 0.0,
            pool: vec![],
            pending: None,
            cached: vec![],
            divided: None,
            stream,
        })
    }

    /// Makes the context of this part's GPU the one of the thread, which freeing its buffers needs.
    pub(super) fn bind(&self) -> Result<(), DriverError> {
        self.stream.context().bind_to_thread()
    }

    /// Computes the gradients of a tree of model `of`, and starts to measure them over its `n_rows` rows of the
    /// part. `rows` are those rows, unless they are the ones of the model's last tree. There is nothing to
    /// measure without rows.
    pub(super) fn gradients<const W: usize>(
        &mut self,
        tree: &Grower<W>,
        draw: &sampling::Draw<W>,
        of: usize,
        rows: Option<&[u32]>,
        n_rows: usize,
    ) -> Result<Option<CudaSlice<f64>>, DriverError> {
        assert_eq!(W, self.width);
        // The old bag may be freed before anything else is done here.
        self.bind()?;
        let stream = &self.stream;
        self.bag = match draw.bag.is_empty() {
            true => None,
            false => {
                let own = &draw.bag[self.first_window..][..self.n / self.steps];
                Some(upload(stream, own)?)
            }
        };
        self.n_rows = n_rows;
        // A part that is the whole table has no rows only if the tree has none, and then nothing follows.
        if n_rows == 0 && self.table.is_none() {
            return Ok(None);
        }
        if n_rows > 0 {
            let device_first_rows = &mut self.first_rows[of];
            if let Some(rows) = rows {
                let mut to = device_first_rows.slice_mut(..n_rows);
                let copy = || stream.memcpy_htod(rows, &mut to);
                clock::span(stream, Cpu::Send, Some("copy there"), copy)?;
            }
            let from = device_first_rows.slice(..n_rows);
            let mut to = self.rows.slice_mut(..n_rows);
            let copy = || stream.memcpy_dtod(&from, &mut to);
            clock::span(stream, Cpu::Start, Some("copy within"), copy)?;
        }
        // The forecasts that `neighbors` read have other bins in every round.
        let known = |c: &Columns| c.cols == tree.cols && c.bins == tree.n_bins;
        if !self.columns.as_ref().is_some_and(known) {
            let table = self.table.as_ref().unwrap_or(tree.table);
            let slots: Vec<Slot> = (tree.cols.iter()).map(|&c| Slot::new(table, c)).collect();
            let n_bins: Vec<u32> = tree.n_bins.iter().map(|&n| n as u32).collect();
            let signs: Vec<i32> = tree.signs.iter().map(|&s| s.into()).collect();
            let windowed = tree.cols.partition_point(|c| c.per_window());
            debug_assert!(!tree.cols[windowed..].iter().any(|c| c.per_window()));
            self.columns = Some(Columns {
                cols: tree.cols.to_vec(),
                bins: tree.n_bins.to_vec(),
                windowed,
                slots: upload(stream, &slots)?,
                n_bins: upload(stream, &n_bins)?,
                signs: upload(stream, &signs)?,
            });
        }
        let targets = self.targets(draw.stage, of);
        let n = self.n as u32;
        if let Some(terms) = &mut self.terms {
            let classes = &self.classes;
            if self.loss == 5 {
                launch!(
                    stream,
                    self.kernels.bid_terms,
                    blocks(self.n),
                    &targets,
                    &classes.strength,
                    &self.unit,
                    &n,
                    terms
                )?;
            } else {
                launch!(
                    stream,
                    self.kernels.class_terms,
                    blocks(self.n),
                    &targets,
                    classes,
                    &n,
                    terms
                )?;
            }
        }
        let projection = upload(stream, draw.projection.as_flattened())?;
        launch!(
            stream,
            self.kernels.gradients,
            blocks(self.n),
            &targets,
            &self.stages[draw.stage].hess,
            &projection,
            &n,
            &mut self.grad
        )?;

        if n_rows == 0 {
            return Ok(None);
        }
        let (chunks, chunk) = (n_rows.div_ceil(CHUNK), CHUNK as u32);
        // SAFETY: the kernel writes all of it.
        let mut out = unsafe { room::<f64>(stream, chunks * (W + 3)) }?;
        launch!(
            stream,
            self.kernels.measure,
            (chunks, 1),
            &self.grad,
            &n,
            &self.rows,
            &(n_rows as u32),
            &chunk,
            &mut out
        )?;
        Ok(Some(out))
    }

    /// Turns the gradients into the integers that histograms add up, with what all parts measured, and gets
    /// ready to search splits.
    pub(super) fn quantize<const W: usize>(
        &mut self,
        tree: &Grower<W>,
        scales: [f64; 18],
        unit_weight: u32,
    ) -> Result<(), DriverError> {
        self.bind()?;
        self.unit_weight = unit_weight;
        let windowed = self.columns.as_ref().map_or(0, |c| c.windowed);
        launch!(
            self.stream,
            self.kernels.quantize,
            blocks(self.n),
            &self.grad,
            &(self.n as u32),
            &scales,
            &mut self.values
        )?;
        let mut average = [0.0; 16];
        average[..W].copy_from_slice(&tree.average);
        self.search = Search {
            unit: scales.map(|s| 1.0 / s),
            average,
            l1: tree.l1,
            l2: tree.params.lambda_l2,
            min_gain: tree.params.min_split_gain,
            min_n: tree.params.min_samples_leaf.max(1) as f64,
            min_h: tree.params.min_leaf_weight,
            columns: tree.cols.len() as u32,
            windowed: windowed as u32,
            ..self.search
        };
        Ok(())
    }

    /// What a tree of this stage is fitted to, given the forecasts of model `of`.
    pub(super) fn targets(&self, stage: usize, of: usize) -> Targets {
        let stream = &self.stream;
        Targets {
            y: address(&self.y, stream),
            pred: address(&self.preds[of], stream),
            weight: maybe(&self.weight, stream),
            bag: maybe(&self.bag, stream),
            terms: maybe(&self.terms, stream),
            outputs: address(&self.stages[stage].outputs, stream),
            targets: address(&self.stages[stage].targets, stream),
            quantiles: maybe(&self.quantiles, stream),
            width: self.row_outputs as u32,
            y_width: self.y_width as u32,
            dims: self.dims as u32,
            each: self.each as u32,
            steps: self.steps as u32,
            delta: self.delta,
        }
    }

    /// How many numbers a histogram of the tree has.
    pub(super) fn histogram_len(&self) -> usize {
        let columns = self.columns.as_ref().expect("a tree has begun");
        let others = columns.cols.len() - columns.windowed;
        (columns.windowed * self.window_bins + others * self.step_bins) * (self.width + 2)
    }

    /// A buffer for at least `len` numbers of a histogram, from the pool if the one on top is large enough.
    ///
    /// # Safety
    ///
    /// They have to be written before anything reads them.
    pub(super) unsafe fn buffer(&mut self, len: usize) -> Result<CudaSlice<i64>, DriverError> {
        // A buffer of the pool that is too small is freed before anything else is done here.
        self.bind()?;
        match self.pool.pop().filter(|b| b.len() >= len) {
            Some(buffer) => Ok(buffer),
            // SAFETY: the caller writes them.
            None => unsafe { room(&self.stream, len) },
        }
    }

    /// Starts to add the first `len` numbers of `from` to those of `to`.
    pub(super) fn add_sums(
        &self,
        from: &CudaSlice<i64>,
        len: usize,
        to: &mut CudaSlice<i64>,
    ) -> Result<(), DriverError> {
        launch!(
            self.stream,
            self.kernels.add_sums,
            blocks(len),
            from,
            &(len as u32),
            to
        )
    }

    /// The histogram of these rows, which start at `from` on the GPU. Columns that are constant within a window
    /// come first.
    pub(super) fn histogram(
        &mut self,
        rows: Range<usize>,
        from: u64,
    ) -> Result<CudaSlice<i64>, DriverError> {
        let len = self.histogram_len();
        // SAFETY: set to zero on the next line.
        let mut sums = unsafe { self.buffer(len) }?;
        let columns = self.columns.as_ref().expect("a tree has begun");
        let (values, windowed) = (self.width + 2, columns.windowed);
        let others = columns.cols.len() - windowed;
        let zero = || self.stream.memset_zeros(&mut sums.slice_mut(..len));
        clock::span(&self.stream, Cpu::Start, Some("set to zero"), zero)?;
        // One of several parts may have none of a leaf, and CUDA refuses to start no blocks.
        if rows.is_empty() {
            return Ok(sums);
        }

        let own = Entries {
            rows: from,
            n: rows.len(),
            found: 0,
            steps: self.steps as u32,
            values: address(&self.values, &self.stream),
            stride: self.n as u32,
            by_row: 1,
            shift: 0,
        };
        // Columns that are not all in one block read the values of every row, so they are copied in the order
        // of the leaf once.
        let by_row =
            (windowed > 0 && self.windows.is_none() && windowed > self.per_block(self.window_bins))
                || (others > 0 && others > self.per_block(self.step_bins));
        // `add_windows` still reads by row, so it gets `own` as it is.
        let in_order = match by_row && own.n > 0 {
            true => self.gather(&own)?,
            false => own,
        };
        if windowed > 0 {
            // A window counts as a single row where columns are constant within it.
            let entries = match &self.windows {
                Some(_) => self.add_windows(&own)?,
                None => in_order,
            };
            self.fill(&sums, 0..windowed, 0, self.window_bins, entries)?;
        }
        if others > 0 {
            let start = windowed * self.window_bins * values;
            let columns = windowed..windowed + others;
            self.fill(&sums, columns, start, self.step_bins, in_order)?;
        }
        Ok(sums)
    }

    /// Adds up the rows of every window of a leaf.
    fn add_windows(&mut self, rows: &Entries) -> Result<Entries, DriverError> {
        let w = self.windows.as_mut().expect("windows have several rows");
        let (blocks, chunk) = ((rows.n.div_ceil(CHUNK), 1), CHUNK as u32);
        let (n, all) = (rows.n as u32, self.n / self.steps);
        launch!(
            self.stream,
            self.kernels.count_windows,
            blocks,
            &rows.rows,
            &n,
            &rows.steps,
            &chunk,
            &mut self.counts
        )?;
        launch!(
            self.stream,
            self.kernels.add_windows,
            blocks,
            &rows.rows,
            &n,
            &rows.steps,
            &rows.values,
            &rows.stride,
            &w.shift,
            &chunk,
            &self.counts,
            &mut w.list,
            &mut w.values,
            &(all as u32),
            &mut w.found
        )?;
        Ok(Entries {
            rows: address(&w.list, &self.stream),
            // There may be fewer, but only the GPU knows how many.
            n: rows.n.min(all),
            found: address(&w.found, &self.stream),
            steps: 1,
            values: address(&w.values, &self.stream),
            stride: all as u32,
            by_row: 0,
            shift: w.shift,
        })
    }

    /// Adds these entries to the histograms of some columns, with room for `bins` each. They begin at
    /// `start` in `sums`.
    fn fill(
        &self,
        sums: &CudaSlice<i64>,
        columns: Range<usize>,
        start: usize,
        bins: usize,
        entries: Entries,
    ) -> Result<(), DriverError> {
        let slots = &self.columns.as_ref().expect("a tree has begun").slots;
        // 255 bins of 18 values take 18 KB, and every GPU offers 48 KB.
        let column = bins * (self.width + 2) * size_of::<u32>();
        let per_block = self.per_block(bins).clamp(1, columns.len());
        let slots = slots.slice(columns.clone());
        launch!(
            self.stream,
            self.kernels.histogram,
            (columns.len().div_ceil(per_block), entries.n.div_ceil(CHUNK)),
            shared per_block * column,
            &*self.bins,
            &slots,
            &(columns.len() as u32),
            &entries.rows,
            &(entries.n as u32),
            &entries.found,
            &entries.steps,
            &entries.values,
            &entries.stride,
            &entries.by_row,
            &entries.shift,
            &(bins as u32),
            &(per_block as u32),
            &(CHUNK as u32),
            &self.unit_weight,
            &address(&sums.slice(start..), &self.stream)
        )
    }

    /// How many columns with `bins` bins fit in the shared memory of a block of histograms.
    fn per_block(&self, bins: usize) -> usize {
        let column = bins * (self.width + 2) * size_of::<u32>();
        (self.tuning.shared.min(self.max_shared) / column).max(1)
    }

    /// Copies the values of the rows of a leaf into the order of the leaf, which `fill` reads by position.
    fn gather(&mut self, rows: &Entries) -> Result<Entries, DriverError> {
        let (n, channels) = (rows.n as u32, (self.width + 2) as u32);
        let gathered = address(&self.gathered, &self.stream);
        launch!(
            self.stream,
            self.kernels.gather,
            blocks(rows.n * (self.width + 2)),
            &rows.values,
            &rows.stride,
            &rows.rows,
            &n,
            &channels,
            &gathered
        )?;
        Ok(Entries {
            values: gathered,
            stride: n,
            by_row: 0,
            ..*rows
        })
    }

    /// The threads of a block that searches splits, and the bytes that they share.
    fn searchers(&self) -> (usize, usize) {
        let bins = self.window_bins.max(self.step_bins);
        let numbers = (self.width + 6) * bins + 2;
        (bins.min(self.tuning.searchers), numbers * size_of::<f64>())
    }

    /// Finds the best splits of a leaf and, given the histogram of its parent, of its sibling, which
    /// that histogram becomes.
    pub(super) fn search(
        &mut self,
        own: &CudaSlice<i64>,
        parent: Option<&CudaSlice<i64>>,
        draws: &[Option<Draw>; 2],
    ) -> Result<[Option<(Split, usize)>; 2], DriverError> {
        let found = self.search_launch(own, parent, draws)?;
        self.pick(&found, draws)
    }

    /// Launches the search of `search`, without waiting for it. The splits are in the buffer that it returns.
    fn search_launch(
        &mut self,
        own: &CudaSlice<i64>,
        parent: Option<&CudaSlice<i64>>,
        draws: &[Option<Draw>; 2],
    ) -> Result<CudaSlice<Found>, DriverError> {
        let columns = self.columns.as_ref().expect("a tree has begun");
        let n = columns.cols.len();
        let of = |d: &Option<Draw>| d.as_ref().map_or((0.0, 0, 0), |d| (d.noise, d.seed, 1));
        let [a, b] = draws.each_ref().map(of);
        let search = Search {
            noise: [a.0, b.0],
            seed: [a.1, b.1],
            wanted: [a.2, b.2],
            ..self.search
        };
        let parent = parent.map_or(0, |p| address(p, &self.stream));
        // SAFETY: only what the kernel writes is read, as `wanted` says.
        let mut found = unsafe { room::<Found>(&self.stream, 2 * n) }?;
        let (threads, shared) = self.searchers();
        launch!(
            self.stream,
            self.kernels.search,
            (n, 1),
            threads threads,
            shared shared,
            &search,
            own,
            &parent,
            &columns.n_bins,
            &columns.signs,
            &mut found
        )?;
        Ok(found)
    }

    /// Waits for the splits of a search that `search_launch` started, and picks the best of each side that
    /// has a draw.
    fn pick(
        &self,
        found: &CudaSlice<Found>,
        draws: &[Option<Draw>; 2],
    ) -> Result<[Option<(Split, usize)>; 2], DriverError> {
        if draws.iter().all(Option::is_none) {
            return Ok([None, None]);
        }
        let n = self.columns.as_ref().expect("a tree has begun").cols.len();
        let found = download(&self.stream, found)?;
        let (first, second) = found.split_at(n);
        let best = |draw: &Option<Draw>, found| best(found, draw.as_ref()?);
        Ok([best(&draws[0], first), best(&draws[1], second)])
    }

    /// Waits for the pending search, if any, and caches its results.
    pub(super) fn settle(&mut self) -> Result<(), DriverError> {
        let Some(pending) = self.pending.take() else {
            return Ok(());
        };
        let sides = self.pick(&pending.found, &pending.draws)?;
        self.cached.push(Cached {
            rows: pending.rows,
            own: pending.own,
            sides,
        });
        Ok(())
    }

    /// Moves the rows of the leaf `rows` as if it were split, and searches its smaller child, so that its
    /// `divide` and `children` need no kernels or downloads. `splitting` is the leaf that is split now, and
    /// `parent` the histogram of `rows`.
    pub(super) fn speculate(
        &mut self,
        question: Question,
        splitting: Range<usize>,
        rows: Range<usize>,
        parent: &Hist,
        child_depth_ok: bool,
        min_rows: usize,
    ) -> Result<(), DriverError> {
        self.settle()?;
        if self
            .cached
            .iter()
            .any(|c| c.rows == splitting || c.rows == rows)
        {
            return Ok(());
        }
        let (Some(sums), left) = (parent.sums.as_ref(), parent.left) else {
            return Ok(());
        };
        // As in `Grower::divide`, the left side is the smaller one if it has no more rows than the right.
        let mid = rows.start + left;
        let (small, large) = match left <= rows.len() - left {
            true => (rows.start..mid, mid..rows.end),
            false => (mid..rows.end, rows.start..mid),
        };
        let wanted = |r: &Range<usize>| child_depth_ok && r.len() >= min_rows;
        let draw = |r: &Range<usize>| {
            wanted(r).then(|| Draw {
                seed: 0,
                allowed: vec![],
                noise: 0.0,
            })
        };
        let draws = [draw(&small), draw(&large)];
        if draws.iter().all(Option::is_none) {
            return Ok(());
        }
        // The rows of `rows` are moved into `spec_rows` as `divide` moves them, but `rows` keeps its order.
        let (n, chunk) = (rows.len() as u32, CHUNK as u32);
        let blocks = (rows.len().div_ceil(CHUNK), 1);
        let from: CudaView<u32> = self.rows.slice(rows.clone());
        launch!(
            self.stream,
            self.kernels.count_left,
            blocks,
            &*self.bins,
            &question,
            &from,
            &n,
            &chunk,
            &mut self.counts
        )?;
        let mut to = self.spec_rows.slice_mut(rows.start..);
        launch!(
            self.stream,
            self.kernels.move_rows,
            blocks,
            &*self.bins,
            &question,
            &from,
            &n,
            &chunk,
            &self.counts,
            &(left as u32),
            &mut to
        )?;
        let from = address(&self.spec_rows.slice(small.clone()), &self.stream);
        let own = self.histogram(small, from)?;
        // The search turns `sums` into the sibling's histogram in place, so it is changed before this leaf is
        // split. That is harmless: under leafwise growth it is only used again when this leaf is split.
        let found = self.search_launch(&own, Some(sums), &draws)?;
        self.pending = Some(Pending {
            rows,
            own,
            found,
            draws,
        });
        Ok(())
    }

    /// Frees the histograms of speculation that was not used. Used at the end of a tree.
    pub(super) fn end_speculation(&mut self) {
        // The splits of a search that nobody waited for are freed here. A failure shows at the next kernel.
        let _ = self.bind();
        let mut owns: Vec<CudaSlice<i64>> =
            self.divided.take().map(|c| c.own).into_iter().collect();
        owns.extend(self.cached.drain(..).map(|c| c.own));
        owns.extend(self.pending.take().map(|p| p.own));
        self.pool.extend(owns);
    }

    /// Starts to move the rows of a leaf to the sides that they go to. `left` of them go left.
    pub(super) fn divide(
        &mut self,
        question: Question,
        rows: Range<usize>,
        left: usize,
    ) -> Result<(), DriverError> {
        // The histogram of a child that was not wanted, after a division with no `children` after it.
        if let Some(stale) = self.divided.take() {
            self.pool.push(stale.own);
        }
        if self.pending.as_ref().is_some_and(|p| p.rows == rows) {
            self.settle()?;
        }
        if let Some(at) = self.cached.iter().position(|c| c.rows == rows) {
            // The rows were moved ahead of time into `spec_rows`, which they are copied from.
            let entry = self.cached.swap_remove(at);
            let from = self.spec_rows.slice(rows.clone());
            let mut to = self.rows.slice_mut(rows);
            let copy = || self.stream.memcpy_dtod(&from, &mut to);
            clock::span(&self.stream, Cpu::Start, Some("copy within"), copy)?;
            self.divided = Some(entry);
            return Ok(());
        }
        self.count_left(&question, rows.clone())?;
        self.move_rows(&question, rows, left)
    }

    /// Starts to count the rows of a leaf that go left, one number for each block.
    fn count_left(&mut self, question: &Question, rows: Range<usize>) -> Result<(), DriverError> {
        let (n, chunk) = (rows.len() as u32, CHUNK as u32);
        let blocks = (rows.len().div_ceil(CHUNK), 1);
        let from: CudaView<u32> = self.rows.slice(rows);
        launch!(
            self.stream,
            self.kernels.count_left,
            blocks,
            &*self.bins,
            question,
            &from,
            &n,
            &chunk,
            &mut self.counts
        )
    }

    /// Starts to move the rows of a leaf, which `count_left` has counted.
    fn move_rows(
        &mut self,
        question: &Question,
        rows: Range<usize>,
        left: usize,
    ) -> Result<(), DriverError> {
        let (n, chunk) = (rows.len() as u32, CHUNK as u32);
        let blocks = (rows.len().div_ceil(CHUNK), 1);
        let from: CudaView<u32> = self.rows.slice(rows.clone());
        launch!(
            self.stream,
            self.kernels.move_rows,
            blocks,
            &*self.bins,
            question,
            &from,
            &n,
            &chunk,
            &self.counts,
            &(left as u32),
            &mut self.moved
        )?;
        let moved = self.moved.slice(..rows.len());
        let mut to = self.rows.slice_mut(rows);
        let copy = || self.stream.memcpy_dtod(&moved, &mut to);
        clock::span(&self.stream, Cpu::Start, Some("copy within"), copy)
    }

    /// The question of a node for one of several parts, whose slots are those of its own table.
    fn own_question(&self, node: &Node) -> Question {
        let table = self.table.as_ref();
        let table = table.expect("one of several parts has its own table");
        question(table, self.steps, node)
    }

    /// Starts to count the rows that the part has of a leaf and that `node` sends left.
    pub(super) fn count(&mut self, node: &Node, rows: Range<usize>) -> Result<(), DriverError> {
        if rows.is_empty() {
            return Ok(());
        }
        self.count_left(&self.own_question(node), rows)
    }

    /// Waits for `count` of these rows, and adds up what its blocks found.
    pub(super) fn counted(&self, rows: Range<usize>) -> Result<usize, DriverError> {
        if rows.is_empty() {
            return Ok(0);
        }
        let counts = download(&self.stream, &self.counts)?;
        // The blocks behind those of these rows have numbers of other leaves.
        let own = &counts[..rows.len().div_ceil(CHUNK)];
        Ok(own.iter().map(|&c| c as usize).sum())
    }

    /// Starts to move the rows that the part has of a leaf, of which `count` found `left` to go left.
    pub(super) fn divide_at(
        &mut self,
        node: &Node,
        rows: Range<usize>,
        left: usize,
    ) -> Result<(), DriverError> {
        if rows.is_empty() {
            return Ok(());
        }
        self.move_rows(&self.own_question(node), rows, left)
    }

    /// The addresses of histograms, on the GPU.
    fn addresses<'h>(
        &self,
        hists: impl Iterator<Item = &'h Hist>,
    ) -> Result<CudaSlice<u64>, DriverError> {
        let sums = hists.filter_map(|h| h.sums.as_ref());
        let addresses: Vec<u64> = sums.map(|s| address(s, &self.stream)).collect();
        upload(&self.stream, &addresses)
    }

    pub(super) fn ask(
        &mut self,
        leaves: &[&Hist],
        draw: &Draw,
    ) -> Result<Option<Split>, DriverError> {
        if leaves.is_empty() {
            return Ok(None);
        }
        let addresses = self.addresses(leaves.iter().copied())?;
        let columns = self.columns.as_ref().expect("a tree has begun");
        let n = columns.cols.len();
        let search = Search {
            noise: [draw.noise, 0.0],
            seed: [draw.seed, 0],
            ..self.search
        };
        // SAFETY: the kernel writes all of it.
        let mut found = unsafe { room::<Found>(&self.stream, n) }?;
        let (threads, shared) = self.searchers();
        launch!(
            self.stream,
            self.kernels.question,
            (n, 1),
            threads threads,
            shared shared,
            &search,
            &addresses,
            &(leaves.len() as u32),
            &columns.n_bins,
            &columns.signs,
            &mut found
        )?;
        let found = download(&self.stream, &found)?;
        Ok(best(&found, draw).map(|(split, _)| split))
    }

    /// What `split` does to each of these leaves.
    pub(super) fn answers<const W: usize>(
        &mut self,
        tree: &Grower<W>,
        leaves: &[&mut Hist],
        split: Split,
    ) -> Result<Vec<Found>, DriverError> {
        let addresses = self.addresses(leaves.iter().map(|l| &**l))?;
        // SAFETY: the kernel writes all of it.
        let mut found = unsafe { room::<Found>(&self.stream, leaves.len()) }?;
        launch!(
            self.stream,
            self.kernels.gains,
            (leaves.len().div_ceil(ANSWERERS), 1),
            threads ANSWERERS,
            &self.search,
            &addresses,
            &(leaves.len() as u32),
            &(split.col as u32),
            &(tree.n_bins[split.col] as u32),
            &i32::from(tree.signs[split.col]),
            &u32::from(split.threshold),
            &u32::from(split.missing_left),
            &mut found
        )?;
        download(&self.stream, &found)
    }

    /// Starts to add a tree of this stage to the forecasts of model `of`.
    pub(super) fn add(
        &mut self,
        table: &Table,
        tree: &Tree,
        stage: usize,
        of: usize,
    ) -> Result<(), DriverError> {
        let table = self.table.as_ref().unwrap_or(table);
        let pred = address(&self.preds[of], &self.stream);
        self.add_into(table, tree, stage, &self.bins, &self.raw, pred, self.n)
    }

    /// Starts to add a tree of this stage to the forecasts at `pred`, of the `n` rows of `table`, whose
    /// inputs are `bins` and `raw`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_into(
        &self,
        table: &Table,
        tree: &Tree,
        stage: usize,
        bins: &CudaSlice<u8>,
        raw: &CudaSlice<f32>,
        pred: u64,
        n: usize,
    ) -> Result<(), DriverError> {
        let stream = &self.stream;
        let node = |node: &Node| DeviceNode {
            question: question(table, self.steps, node),
            left: node.left,
            right: node.right,
        };
        let nodes: Vec<DeviceNode> = tree.nodes.iter().map(node).collect();
        let n_nodes = nodes.len() as u32;
        let nodes = upload(stream, &nodes)?;
        let line = |leaf: usize| match tree.lines.get(leaf) {
            Some(Some(line)) => Job::of(table, self.steps, 0, line),
            _ => Job::default(),
        };
        let lines: Vec<Job> = (0..tree.values.len() / self.dims).map(line).collect();
        let slopes = match tree.slopes.is_empty() {
            true => &vec![0.0; tree.values.len()],
            false => &tree.slopes,
        };
        let stage = &self.stages[stage];
        let spread = Spread {
            rates: address(&stage.rates, stream),
            across: address(&self.across, stream),
            step: stage.start.0 as u32,
            target: stage.start.1 as u32,
            ..self.chain
        };
        launch!(
            stream,
            self.kernels.add_tree,
            blocks(n),
            bins,
            raw,
            &nodes,
            &n_nodes,
            &upload(stream, &lines)?,
            &upload(stream, &tree.values)?,
            &upload(stream, slopes)?,
            &pred,
            &(n as u32),
            &(self.row_outputs as u32),
            &(self.dims as u32),
            &spread
        )
    }

    /// Where the levels of the quantiles are, 0 without any.
    pub(super) fn levels(&self) -> u64 {
        maybe(&self.quantiles, &self.stream)
    }

    /// Starts to add up the weighted losses over observed targets, one sum for each block of rows.
    pub(super) fn losses(&mut self) -> Result<CudaSlice<f64>, DriverError> {
        let chunks = self.n.div_ceil(CHUNK);
        let targets = Targets {
            bag: 0,
            ..self.targets(0, 0)
        };
        // SAFETY: the kernel writes all of it.
        let mut out = unsafe { room::<f64>(&self.stream, chunks) }?;
        launch!(
            self.stream,
            self.kernels.loss,
            (chunks, 1),
            &targets,
            &self.classes,
            &self.loss,
            &(self.n as u32),
            &(CHUNK as u32),
            &mut out
        )?;
        Ok(out)
    }

    /// Models that never saw the targets of a row, by its fold. The addresses must outlive the kernel.
    fn folds(&self) -> Result<(Folds, CudaSlice<u64>), DriverError> {
        let without = self.preds[1..].iter();
        let preds: Vec<u64> = without.map(|p| address(p, &self.stream)).collect();
        assert_eq!(preds.len(), FOLDS);
        let preds = upload(&self.stream, &preds)?;
        let folds = Folds {
            preds: address(&preds, &self.stream),
            n_folds: FOLDS as u32,
            n_windows: self.n_windows as u32,
            steps: self.steps as u32,
            width: self.row_outputs as u32,
            first_window: self.first_window as u32,
            unused: 0,
        };
        Ok((folds, preds))
    }

    /// Starts to read the forecasts of these rows of the part. The addresses of the models are freed in the
    /// order of the stream, after the kernel.
    pub(super) fn read_forecasts(&mut self, rows: &[u32]) -> Result<CudaSlice<f32>, DriverError> {
        let (folds, _preds) = self.folds()?;
        // SAFETY: the kernel writes all of it.
        let mut out = unsafe { room::<f32>(&self.stream, rows.len() * self.row_outputs) }?;
        launch!(
            self.stream,
            self.kernels.read_forecasts,
            blocks(rows.len()),
            &folds,
            &upload(&self.stream, rows)?,
            &(rows.len() as u32),
            &mut out
        )?;
        Ok(out)
    }

    /// Starts to write the bins of the forecasts of those models to where `Column::Forecast` reads.
    pub(super) fn bin_forecasts(&mut self, binners: &[Binner]) -> Result<(), DriverError> {
        let (folds, _preds) = self.folds()?;
        let slots = self.forecasts.as_ref().expect("neighbours are in use");
        let mut edges = vec![0.0; binners.len() * EDGES];
        for (to, binner) in edges.as_chunks_mut::<EDGES>().0.iter_mut().zip(binners) {
            to[..binner.edges.len()].copy_from_slice(&binner.edges);
        }
        let n_edges: Vec<u32> = binners.iter().map(|b| b.edges.len() as u32).collect();
        launch!(
            self.stream,
            self.kernels.bin_forecasts,
            blocks(self.n),
            &folds,
            &(self.n as u32),
            slots,
            &upload(&self.stream, &edges)?,
            &upload(&self.stream, &n_edges)?,
            Arc::get_mut(&mut self.bins).expect("bins with forecasts are not shared")
        )
    }
}

pub(super) fn question(table: &Table, steps: usize, node: &Node) -> Question {
    Question {
        slot: Slot::new(table, node.col),
        threshold: node.threshold.into(),
        missing_left: node.missing_left.into(),
        steps: steps as u32,
        unused: 0,
    }
}
