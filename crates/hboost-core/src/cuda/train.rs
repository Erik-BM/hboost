//! Whole boosting rounds on the GPU.
//!
//! The binned inputs, targets and forecasts are copied once. From then on the CPU only decides: which
//! leaf to split next, among the best splits of every column, and what leaves hold, from the sums over
//! their rows.

use super::clock::{self, Cpu};
use super::gpu::{connect, failed, scale, DeviceSlot, CHUNK, THREADS};
use super::{Start, Tuning};
use crate::booster::Model;
use crate::grower::{
    better, split_inputs, Column, Draw, Grower, Line, Node, Place, Reach, Split, Table, Tree,
};
use crate::leaves::{best_line, LeafFit, MIN_LINE_ROWS};
use crate::objective::{level_of, slope_of};
use crate::params::Objective;
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, DevicePtr, DeviceRepr,
    DriverError, LaunchConfig, PushKernelArg,
};
use std::ops::Range;
use std::sync::Arc;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/train.ptx"));
const HISTOGRAM: &str = include_str!(concat!(env!("OUT_DIR"), "/histogram.ptx"));

/// Threads of a block that computes what leaves gain, one for each. A block stays on one processor of the
/// GPU, so small ones keep more of them busy.
const ANSWERERS: usize = 8;

/// `LANES` in train.cu.
const LANES: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Question {
    slot: DeviceSlot,
    threshold: u32,
    missing_left: u32,
}

/// Addresses on the GPU, 0 for what there is not.
#[repr(C)]
#[derive(Clone, Copy)]
struct Targets {
    y: u64,
    pred: u64,
    weight: u64,
    bag: u64,
    outputs: u64,
    width: u32,
    dims: u32,
    delta: f32,
    unused: u32,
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
    max_bins: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Found {
    gain: f64,
    key: f64,
    left: u32,
    threshold: u32,
    missing_left: u32,
    is_split: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Job {
    slot: DeviceSlot,
    start: u32,
    from: f32,
    above: u32,
    low: f32,
    high: f32,
    middle: f32,
    has_line: u32,
    unused: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Unit {
    job: u32,
    start: u32,
    end: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DeviceNode {
    question: Question,
    left: i32,
    right: i32,
}

// SAFETY: all of them are plain numbers, laid out like the structs in train.cu.
unsafe impl DeviceRepr for Question {}
unsafe impl DeviceRepr for Targets {}
unsafe impl DeviceRepr for Search {}
unsafe impl DeviceRepr for Found {}
unsafe impl DeviceRepr for Job {}
unsafe impl DeviceRepr for Unit {}
unsafe impl DeviceRepr for DeviceNode {}

struct Kernels {
    histogram: CudaFunction,
    gradients: CudaFunction,
    measure: CudaFunction,
    quantize: CudaFunction,
    search: CudaFunction,
    question: CudaFunction,
    gains: CudaFunction,
    count_left: CudaFunction,
    move_rows: CudaFunction,
    extent: CudaFunction,
    middle: CudaFunction,
    level: CudaFunction,
    pull: CudaFunction,
    add_tree: CudaFunction,
    loss: CudaFunction,
}

impl Kernels {
    fn load(context: &Arc<CudaContext>, width: usize) -> Result<Self, DriverError> {
        let train: Arc<CudaModule> = context.load_module(PTX.into())?;
        let histogram = context.load_module(HISTOGRAM.into())?;
        let by_width = |name: &str| train.load_function(&format!("{name}_{width}"));
        let plain = |name: &str| train.load_function(name);
        Ok(Self {
            histogram: histogram.load_function(&format!("histogram_{width}"))?,
            gradients: by_width("gradients")?,
            measure: by_width("measure")?,
            quantize: by_width("quantize")?,
            search: by_width("search")?,
            question: by_width("question")?,
            gains: by_width("gains")?,
            count_left: plain("count_left")?,
            move_rows: plain("move_rows")?,
            extent: plain("extent")?,
            middle: plain("middle")?,
            level: plain("level")?,
            pull: plain("pull")?,
            add_tree: plain("add_tree")?,
            loss: plain("loss")?,
        })
    }
}

/// What a tree of one stage of a round is fitted to.
struct Stage {
    /// The weight of every window without that of its bag.
    hess: CudaSlice<f32>,
    /// The weights of windows in a line's middle; None if all are equal.
    row_weight: Option<CudaSlice<f32>>,
    outputs: CudaSlice<u32>,
    first: usize,
}

/// The columns of the last search, as the kernels get them.
struct Columns {
    cols: Vec<Column>,
    slots: CudaSlice<DeviceSlot>,
    n_bins: CudaSlice<u32>,
    signs: CudaSlice<i32>,
}

/// The histogram of a leaf, with the rows that go left in the split that was found for it. There are no
/// sums if something went wrong.
pub(crate) struct Hist {
    sums: Option<CudaSlice<i64>>,
    left: usize,
}

/// Everything that training changes and reads.
pub(crate) struct Trainer {
    stream: Arc<CudaStream>,
    kernels: Kernels,
    max_shared: usize,
    tuning: Tuning,
    width: usize,
    max_bins: usize,
    n: usize,
    /// Outputs of a window, and of a tree.
    row_outputs: usize,
    dims: usize,
    /// What residuals are cut off at, and whether that also changes the loss.
    delta: f32,
    is_huber: bool,
    bins: CudaSlice<u8>,
    /// The values behind them.
    raw: CudaSlice<f32>,
    y: CudaSlice<f32>,
    weight: Option<CudaSlice<f32>>,
    pred: CudaSlice<f32>,
    stages: Vec<Stage>,
    /// Gradients and weights of the tree, and the integers that histograms add up.
    grad: CudaSlice<f32>,
    values: CudaSlice<u32>,
    bag: Option<CudaSlice<f32>>,
    /// The rows that a tree starts with, here and there. They are often the same for the next tree.
    first_rows: Vec<u32>,
    device_first_rows: CudaSlice<u32>,
    rows: CudaSlice<u32>,
    moved: CudaSlice<u32>,
    counts: CudaSlice<u32>,
    columns: Option<Columns>,
    /// What every search of the tree has in common, and the spread of the gradients.
    search: Search,
    spread: f64,
    /// Histogram buffers that are free.
    pool: Vec<CudaSlice<i64>>,
    /// The first thing that went wrong, after which nothing is done any more.
    error: Option<String>,
}

/// Starts blocks of `THREADS`, or of as many threads as given. The arguments follow the kernel.
macro_rules! launch {
    ($stream:expr, $kernel:expr, $grid:expr, shared $shared:expr, $($arg:expr),+ $(,)?) => {
        launch!($stream, $kernel, $grid, THREADS, $shared; $($arg),+)
    };
    ($stream:expr, $kernel:expr, $grid:expr, threads $threads:expr, shared $shared:expr, $($arg:expr),+ $(,)?) => {
        launch!($stream, $kernel, $grid, $threads, $shared; $($arg),+)
    };
    ($stream:expr, $kernel:expr, $grid:expr, threads $threads:expr, $($arg:expr),+ $(,)?) => {
        launch!($stream, $kernel, $grid, $threads, 0; $($arg),+)
    };
    ($stream:expr, $kernel:expr, $grid:expr, $($arg:expr),+ $(,)?) => {
        launch!($stream, $kernel, $grid, THREADS, 0; $($arg),+)
    };
    ($stream:expr, $kernel:expr, $grid:expr, $threads:expr, $shared:expr; $($arg:expr),+) => {{
        let (x, y): (usize, usize) = $grid;
        let config = LaunchConfig {
            grid_dim: (x as u32, y as u32, 1),
            block_dim: ($threads as u32, 1, 1),
            shared_mem_bytes: $shared as u32,
        };
        clock::span(&$stream, Cpu::Start, Some(stringify!($kernel)), || {
            // SAFETY: the arguments are those of the kernel in train.cu or histogram.cu. It stays within
            // the buffers because windows, columns, bins and leaves are those of the table and the tree.
            unsafe { $stream.launch_builder(&$kernel)$(.arg($arg))+.launch(config) }.map(|_| ())
        })
    }};
}

/// Blocks for `n` things, one for each thread.
fn blocks(n: usize) -> (usize, usize) {
    (n.div_ceil(THREADS as usize), 1)
}

/// A buffer for `n` numbers.
///
/// # Safety
///
/// They have to be written before anything reads them.
unsafe fn room<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    n: usize,
) -> Result<CudaSlice<T>, DriverError> {
    clock::span(stream, Cpu::Reserve, None, || unsafe { stream.alloc(n) })
}

/// Copies numbers to the GPU. There is always at least one, as buffers cannot be empty.
fn upload<T: DeviceRepr + Default>(
    stream: &Arc<CudaStream>,
    from: &[T],
) -> Result<CudaSlice<T>, DriverError> {
    let nothing = [T::default()];
    let from = if from.is_empty() { &nothing } else { from };
    // SAFETY: written on the next line.
    let mut to = unsafe { room(stream, from.len()) }?;
    clock::span(stream, Cpu::Send, Some("copy there"), || {
        stream.memcpy_htod(from, &mut to)
    })?;
    Ok(to)
}

/// Waits for the GPU, and copies numbers back.
fn download<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    from: &CudaSlice<T>,
) -> Result<Vec<T>, DriverError> {
    clock::span(stream, Cpu::Wait, Some("copy back"), || {
        stream.clone_dtoh(from)
    })
}

/// The address of a buffer. It stays the same while the buffer lives, and there is only one stream.
fn address<T>(buffer: &impl DevicePtr<T>, stream: &CudaStream) -> u64 {
    buffer.device_ptr(stream).0
}

fn maybe<T>(buffer: &Option<CudaSlice<T>>, stream: &CudaStream) -> u64 {
    buffer.as_ref().map_or(0, |b| address(b, stream))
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

/// Cuts jobs over these rows into units for one block each.
fn units(rows: impl Iterator<Item = Range<usize>>) -> Vec<Unit> {
    let units = |(job, rows): (usize, Range<usize>)| {
        let starts = rows.clone().step_by(CHUNK);
        starts.map(move |start| Unit {
            job: job as u32,
            start: start as u32,
            end: rows.end.min(start + CHUNK) as u32,
        })
    };
    rows.enumerate().flat_map(units).collect()
}

impl Trainer {
    pub fn new(start: Start, tuning: Tuning) -> Result<Self, String> {
        let context = connect()?;
        Self::on(&context, start, tuning).map_err(failed)
    }

    fn on(context: &Arc<CudaContext>, start: Start, tuning: Tuning) -> Result<Self, DriverError> {
        let stream = context.default_stream();
        let max_shared = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?;
        let (n, width) = (start.table.n_rows(), start.width);
        let stages = start.stages.iter().map(|stage| {
            Ok(Stage {
                hess: upload(&stream, stage.hess)?,
                row_weight: match stage.row_weight.is_empty() {
                    true => None,
                    false => Some(upload(&stream, &stage.row_weight)?),
                },
                outputs: upload(&stream, &stage.outputs)?,
                first: stage.first,
            })
        });
        Ok(Self {
            kernels: Kernels::load(context, width)?,
            max_shared: max_shared as usize,
            tuning,
            width,
            max_bins: start.max_bins,
            n,
            row_outputs: start.pred.len() / n,
            dims: start.stages[0].outputs.len(),
            delta: start.objective.bound(),
            is_huber: matches!(start.objective, Objective::Huber(_)),
            bins: upload(&stream, start.table.window_bins())?,
            raw: upload(&stream, start.table.window_values())?,
            y: upload(&stream, start.y)?,
            weight: start.weight.map(|w| upload(&stream, w)).transpose()?,
            pred: upload(&stream, start.pred)?,
            stages: stages.collect::<Result<_, DriverError>>()?,
            // SAFETY: all of these are written before anything reads them.
            grad: unsafe { room(&stream, n * (width + 1)) }?,
            values: unsafe { room(&stream, n * (width + 2)) }?,
            rows: unsafe { room(&stream, n) }?,
            moved: unsafe { room(&stream, n) }?,
            counts: unsafe { room(&stream, n.div_ceil(CHUNK)) }?,
            device_first_rows: unsafe { room(&stream, n) }?,
            first_rows: vec![],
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
                max_bins: start.max_bins as u32,
            },
            spread: 0.0,
            pool: vec![],
            error: None,
            stream,
        })
    }

    /// Why the GPU stopped working, if it did.
    pub fn error(&self) -> Option<String> {
        self.error.clone()
    }

    /// Does `work`, unless something went wrong before. None if anything did.
    fn attempt<T>(&mut self, work: impl FnOnce(&mut Self) -> Result<T, String>) -> Option<T> {
        if self.error.is_some() {
            return None;
        }
        work(self).map_err(|e| self.error = Some(e)).ok()
    }

    /// The nodes of the tree that `tree` grows from `rows` in this stage, what its leaves hold and the
    /// weights of their rows. `bag` has the weights of the windows, if they differ.
    pub fn fit_tree<const W: usize>(
        &mut self,
        model: &Model,
        tree: &Grower<W>,
        stage: usize,
        projection: &[[f32; W]],
        bag: &[f32],
        rows: Vec<u32>,
    ) -> Option<(Vec<Node>, Vec<LeafFit>, Vec<f64>)> {
        self.attempt(|t| t.begin_tree(tree, stage, projection, bag, rows))?;
        let n_rows = self.first_rows.len();
        let mut place = OnGpu {
            trainer: self,
            n_rows,
        };
        let (nodes, leaves) = tree.grow_in(&mut place);
        let fitted = self.attempt(|t| t.fit_leaves(model, tree.table, stage, &nodes, &leaves));
        let (fits, weights) = fitted?;
        Some((nodes, fits, weights))
    }

    /// Computes the gradients.
    fn begin_tree<const W: usize>(
        &mut self,
        tree: &Grower<W>,
        stage: usize,
        projection: &[[f32; W]],
        bag: &[f32],
        rows: Vec<u32>,
    ) -> Result<(), String> {
        assert_eq!(W, self.width);
        let stream = &self.stream;
        let wrong = failed;
        self.bag = match bag.is_empty() {
            true => None,
            false => Some(upload(stream, bag).map_err(wrong)?),
        };
        if self.first_rows != rows {
            let mut to = self.device_first_rows.slice_mut(..rows.len());
            let copy = || stream.memcpy_htod(&rows, &mut to);
            clock::span(stream, Cpu::Send, Some("copy there"), copy).map_err(wrong)?;
            self.first_rows = rows;
        }
        let n_rows = self.first_rows.len();
        if n_rows == 0 {
            self.spread = 0.0;
            return Ok(());
        }
        let from = self.device_first_rows.slice(..n_rows);
        let mut to = self.rows.slice_mut(..n_rows);
        let copy = || stream.memcpy_dtod(&from, &mut to);
        clock::span(stream, Cpu::Start, Some("copy within"), copy).map_err(wrong)?;
        if self.columns.as_ref().is_none_or(|c| c.cols != tree.cols) {
            let slots: Vec<DeviceSlot> = tree.cols.iter().map(|&c| slot(tree.table, c)).collect();
            let n_bins: Vec<u32> = tree.n_bins.iter().map(|&n| n as u32).collect();
            let signs: Vec<i32> = tree.signs.iter().map(|&s| s.into()).collect();
            self.columns = Some(Columns {
                cols: tree.cols.to_vec(),
                slots: upload(stream, &slots).map_err(wrong)?,
                n_bins: upload(stream, &n_bins).map_err(wrong)?,
                signs: upload(stream, &signs).map_err(wrong)?,
            });
        }
        let projection = upload(stream, projection.as_flattened()).map_err(wrong)?;
        let (n, hess) = (self.n as u32, &self.stages[stage].hess);
        let targets = self.targets(stage);
        launch!(
            stream,
            self.kernels.gradients,
            blocks(self.n),
            &targets,
            hess,
            &projection,
            &n,
            &mut self.grad
        )
        .map_err(wrong)?;

        let (chunks, chunk) = (n_rows.div_ceil(CHUNK), CHUNK as u32);
        // SAFETY: the kernel writes all of it.
        let mut out = unsafe { room::<f64>(stream, chunks * (W + 3)) }.map_err(wrong)?;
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
        )
        .map_err(wrong)?;
        let parts = download(stream, &out).map_err(wrong)?;
        let mut all = [0.0; 19];
        for part in parts.chunks_exact(W + 3) {
            for (k, (all, &part)) in all.iter_mut().zip(part).enumerate() {
                *all = if k <= W {
                    f64::max(*all, part)
                } else {
                    *all + part
                };
            }
        }
        if !all.iter().all(|v| v.is_finite()) {
            return Err("gradients and weights must be finite to train on a GPU".into());
        }
        self.spread = (all[W + 2] / all[W + 1].max(f64::MIN_POSITIVE)).sqrt();

        // The sums over a block have 32 bits.
        let limit = ((1 << 31) / CHUNK - 1) as f64;
        let mut scales = [1.0; 18];
        for (k, scales) in scales[..W + 2].iter_mut().enumerate() {
            *scales = scale(if k <= W { all[k] } else { 1.0 }, limit);
        }
        launch!(
            stream,
            self.kernels.quantize,
            blocks(self.n),
            &self.grad,
            &n,
            &scales,
            &mut self.values
        )
        .map_err(wrong)?;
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
            ..self.search
        };
        Ok(())
    }

    fn targets(&self, stage: usize) -> Targets {
        let stream = &self.stream;
        Targets {
            y: address(&self.y, stream),
            pred: address(&self.pred, stream),
            weight: maybe(&self.weight, stream),
            bag: maybe(&self.bag, stream),
            outputs: address(&self.stages[stage].outputs, stream),
            width: self.row_outputs as u32,
            dims: self.dims as u32,
            delta: self.delta,
            unused: 0,
        }
    }

    /// The histogram of these rows.
    fn histogram(&mut self, rows: Range<usize>) -> Result<CudaSlice<i64>, DriverError> {
        let columns = self.columns.as_ref().expect("a tree has begun");
        let (n_columns, values) = (columns.cols.len(), self.width + 2);
        let len = n_columns * self.max_bins * values;
        let mut sums = match self.pool.pop().filter(|b| b.len() >= len) {
            Some(buffer) => buffer,
            // SAFETY: set to zero on the next line.
            None => unsafe { room(&self.stream, len) }?,
        };
        let zero = || self.stream.memset_zeros(&mut sums.slice_mut(..len));
        clock::span(&self.stream, Cpu::Start, Some("set to zero"), zero)?;
        // As in gpu.rs.
        let column = self.max_bins * values * size_of::<u32>();
        let per_block = self.tuning.shared_whole.min(self.max_shared) / column;
        let per_block = per_block.clamp(1, n_columns);
        let view: CudaView<u32> = self.rows.slice(rows.clone());
        launch!(
            self.stream,
            self.kernels.histogram,
            (n_columns.div_ceil(per_block), rows.len().div_ceil(CHUNK)),
            shared per_block * column,
            &self.bins,
            &columns.slots,
            &(n_columns as u32),
            &view,
            &(rows.len() as u32),
            &self.values,
            &(self.n as u32),
            &1_u32,
            &(self.max_bins as u32),
            &(per_block as u32),
            &(CHUNK as u32),
            &mut sums,
        )?;
        Ok(sums)
    }

    /// The threads of a block that searches splits, and the bytes that they share.
    fn searchers(&self) -> (usize, usize) {
        let numbers = (self.width + 6) * self.max_bins + 2;
        (
            self.max_bins.min(self.tuning.searchers),
            numbers * size_of::<f64>(),
        )
    }

    /// Finds the best splits of a leaf and, given the histogram of its parent, of its sibling, which
    /// that histogram becomes.
    fn search(
        &mut self,
        own: &CudaSlice<i64>,
        parent: Option<&CudaSlice<i64>>,
        draws: &[Option<Draw>; 2],
    ) -> Result<[Option<(Split, usize)>; 2], DriverError> {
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
        if draws.iter().all(Option::is_none) {
            return Ok([None, None]);
        }
        let found = download(&self.stream, &found)?;
        let (first, second) = found.split_at(n);
        let best = |draw: &Option<Draw>, found| best(found, draw.as_ref()?);
        Ok([best(&draws[0], first), best(&draws[1], second)])
    }

    /// Starts to move the rows of a leaf to the sides that they go to. `left` of them go left.
    fn divide(
        &mut self,
        question: Question,
        rows: Range<usize>,
        left: usize,
    ) -> Result<(), DriverError> {
        let (n, chunk) = (rows.len() as u32, CHUNK as u32);
        let blocks = (rows.len().div_ceil(CHUNK), 1);
        let from: CudaView<u32> = self.rows.slice(rows.clone());
        launch!(
            self.stream,
            self.kernels.count_left,
            blocks,
            &self.bins,
            &question,
            &from,
            &n,
            &chunk,
            &mut self.counts
        )?;
        launch!(
            self.stream,
            self.kernels.move_rows,
            blocks,
            &self.bins,
            &question,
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

    /// The addresses of histograms, on the GPU.
    fn addresses<'h>(
        &self,
        hists: impl Iterator<Item = &'h Hist>,
    ) -> Result<CudaSlice<u64>, DriverError> {
        let sums = hists.filter_map(|h| h.sums.as_ref());
        let addresses: Vec<u64> = sums.map(|s| address(s, &self.stream)).collect();
        upload(&self.stream, &addresses)
    }

    fn ask(&mut self, leaves: &[&Hist], draw: &Draw) -> Result<Option<Split>, DriverError> {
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
    fn answers<const W: usize>(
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

    /// What the leaves of a grown tree hold, and the weights of their rows. The counterpart on the CPU
    /// is `LeafFitter::fit`.
    fn fit_leaves(
        &mut self,
        model: &Model,
        table: &Table,
        stage: usize,
        nodes: &[Node],
        leaves: &[Range<usize>],
    ) -> Result<(Vec<LeafFit>, Vec<f64>), String> {
        let (params, dims) = (&model.params, self.dims);
        let penalty = params.objective.l1_penalty(params.lambda_l1);
        // Weights and weighted sums, three numbers per output, into the values of leaves.
        let values_of = |sums: &[f64]| -> Vec<f32> {
            let value = |s: &[f64; 3]| {
                let (v, h) = level_of(s[1], s[0], penalty);
                (v * model.shrink(h)) as f32
            };
            sums.as_chunks::<3>().0.iter().map(value).collect()
        };
        if self.first_rows.is_empty() {
            return Ok((vec![(vec![0.0; dims], None)], vec![0.0]));
        }
        let zeros = vec![0.0; leaves.len() * dims];
        let whole = |rows: &Range<usize>| Job {
            start: rows.start as u32,
            ..Job::default()
        };
        let jobs: Vec<Job> = leaves.iter().map(whole).collect();
        let sums = self.level(stage, &jobs, leaves, false, &zeros, &zeros)?;
        let mut values = values_of(&sums);
        let weight = |sums: &[f64]| sums.iter().step_by(3).sum::<f64>() / dims as f64;
        let weights: Vec<f64> = sums.chunks_exact(3 * dims).map(weight).collect();

        let inputs = match params.extrapolate || params.linear_leaves {
            true => split_inputs(nodes),
            false => vec![],
        };
        let mut lines: Vec<Placed> = vec![];
        for (leaf, inputs) in inputs.into_iter().enumerate() {
            let lines_of_leaf = model.line_inputs(inputs).into_iter();
            lines.extend(lines_of_leaf.filter_map(|(input, edge)| {
                Some(Placed {
                    leaf,
                    input,
                    edge,
                    line: model.open_line(input, edge)?,
                    range: (0.0, 0.0),
                })
            }));
        }
        self.place(stage, model, table, leaves, &mut lines)?;
        let slopes = self.slopes(stage, model, table, leaves, &lines, &values)?;

        let mut fits: Vec<Option<(Line, Vec<f32>)>> = vec![None; leaves.len()];
        let mut from = 0;
        for lines in lines.chunk_by(|a, b| a.leaf == b.leaf) {
            let slopes = &slopes[from * dims..][..lines.len() * dims];
            let gains = slopes.chunks_exact(dims);
            if let Some(best) = best_line(gains.map(|s| s.iter().map(|s| s.1).sum())) {
                let slopes = slopes[best * dims..][..dims].iter();
                let slopes = slopes.map(|s| s.0 as f32).collect();
                fits[lines[best].leaf] = Some((lines[best].line, slopes));
            }
            from += lines.len();
        }
        if params.linear_leaves && fits.iter().any(Option::is_some) {
            // The values move once the leaves are tilted.
            let job = |(rows, fit): (&Range<usize>, &Option<(Line, Vec<f32>)>)| match fit {
                Some((line, _)) => job(table, rows, line),
                None => whole(rows),
            };
            let jobs: Vec<Job> = leaves.iter().zip(&fits).map(job).collect();
            let mut slopes = zeros.clone();
            for (to, fit) in slopes.chunks_exact_mut(dims).zip(&fits) {
                if let Some((_, slopes)) = fit {
                    to.copy_from_slice(slopes);
                }
            }
            values = values_of(&self.level(stage, &jobs, leaves, false, &zeros, &slopes)?);
        }
        let fits = values.chunks_exact(dims).map(<[f32]>::to_vec).zip(fits);
        Ok((fits.collect(), weights))
    }

    /// Finds out how far lines reach and where their middles are. Lines with too few rows go.
    fn place(
        &mut self,
        stage: usize,
        model: &Model,
        table: &Table,
        leaves: &[Range<usize>],
        lines: &mut Vec<Placed>,
    ) -> Result<(), String> {
        if lines.is_empty() {
            return Ok(());
        }
        let work = Work::new(&self.stream, table, leaves, lines).map_err(failed)?;
        let mut out = work.room(&self.stream, 3).map_err(failed)?;
        launch!(
            self.stream,
            self.kernels.extent,
            (work.units.len(), 1),
            &self.raw,
            &work.device_jobs,
            &work.device_units,
            &self.rows,
            &mut out
        )
        .map_err(failed)?;
        let add = |k: usize, a: f64, b: f64| if k < 2 { a.max(b) } else { a + b };
        let extents = work.read(&self.stream, &out, 3, add).map_err(failed)?;
        let mut extents = extents.as_chunks::<3>().0.iter();
        lines.retain_mut(|placed| {
            let extent = extents.next().unwrap();
            let (low, high) = (-extent[0] as f32, extent[1] as f32);
            let enough = extent[2] >= MIN_LINE_ROWS as f64;
            if enough {
                model.stretch(&mut placed.line, placed.input, low, high);
                placed.range = placed.line.range;
            }
            enough
        });
        if lines.is_empty() {
            return Ok(());
        }
        let work = Work::new(&self.stream, table, leaves, lines).map_err(failed)?;
        let mut out = work.room(&self.stream, 2).map_err(failed)?;
        launch!(
            self.stream,
            self.kernels.middle,
            (work.units.len(), 1),
            &self.raw,
            &work.device_jobs,
            &work.device_units,
            &self.rows,
            &maybe(&self.stages[stage].row_weight, &self.stream),
            &maybe(&self.bag, &self.stream),
            &mut out
        )
        .map_err(failed)?;
        let middles = work.read(&self.stream, &out, 2, |_, a, b| a + b);
        let middles = middles.map_err(failed)?;
        for (placed, sums) in lines.iter_mut().zip(middles.as_chunks::<2>().0.iter()) {
            let middle = (sums[0] / sums[1]) as f32;
            model.center(&mut placed.line, placed.edge, middle);
        }
        Ok(())
    }

    /// The slope and the gain of every output along each of these lines, around the `values` of leaves.
    fn slopes(
        &mut self,
        stage: usize,
        model: &Model,
        table: &Table,
        leaves: &[Range<usize>],
        lines: &[Placed],
        values: &[f32],
    ) -> Result<Vec<(f64, f64)>, String> {
        if lines.is_empty() {
            return Ok(vec![]);
        }
        let dims = self.dims;
        let values: Vec<f32> = (lines.iter())
            .flat_map(|l| &values[l.leaf * dims..][..dims])
            .copied()
            .collect();
        let jobs: Vec<Job> = (lines.iter())
            .map(|l| {
                let mut line = l.line;
                line.range = l.range;
                job(table, &leaves[l.leaf], &line)
            })
            .collect();
        let rows: Vec<Range<usize>> = lines.iter().map(|l| leaves[l.leaf].clone()).collect();
        let zeros = vec![0.0; values.len()];
        let sums = self.level(stage, &jobs, &rows, true, &values, &zeros)?;
        let mean = |at: usize| -> Vec<f32> {
            let mean = |s: &[f64; 3]| (s[at] / s[0]) as f32;
            sums.as_chunks::<3>().0.iter().map(mean).collect()
        };
        // Outputs without any weight have no mean. Their rows count nothing below.
        let known = |mut v: Vec<f32>| {
            v.iter_mut().filter(|v| v.is_nan()).for_each(|v| *v = 0.0);
            v
        };
        let (levels, middles) = (known(mean(1)), known(mean(2)));

        let stream = &self.stream;
        let work = Work::of(stream, jobs, &rows).map_err(failed)?;
        let mut out = work.room(stream, 2 * dims).map_err(failed)?;
        let values = upload(stream, &values).map_err(failed)?;
        let levels = upload(stream, &levels).map_err(failed)?;
        let middles = upload(stream, &middles).map_err(failed)?;
        launch!(
            stream,
            self.kernels.pull,
            (work.units.len(), dims.div_ceil(LANES)),
            &self.raw,
            &work.device_jobs,
            &work.device_units,
            &self.rows,
            &self.targets(stage),
            &values,
            &levels,
            &middles,
            &mut out
        )
        .map_err(failed)?;
        let pulls = work.read(stream, &out, 2 * dims, |_, a, b| a + b);
        let pulls = pulls.map_err(failed)?;
        let slope = |(i, (pull, sums)): (usize, (&[f64; 2], &[f64; 3]))| {
            let found = slope_of(pull[0], pull[1], sums[0]);
            model.settle(lines[i / dims].line.col, found)
        };
        let both = pulls
            .as_chunks::<2>()
            .0
            .iter()
            .zip(sums.as_chunks::<3>().0.iter());
        Ok(both.enumerate().map(slope).collect())
    }

    /// Three sums for every job and output; see the kernel.
    fn level(
        &mut self,
        stage: usize,
        jobs: &[Job],
        rows: &[Range<usize>],
        only_line: bool,
        values: &[f32],
        slopes: &[f32],
    ) -> Result<Vec<f64>, String> {
        let (stream, dims) = (&self.stream, self.dims);
        let work = Work::of(stream, jobs.to_vec(), rows).map_err(failed)?;
        let mut out = work.room(stream, 3 * dims).map_err(failed)?;
        let values = upload(stream, values).map_err(failed)?;
        let slopes = upload(stream, slopes).map_err(failed)?;
        launch!(
            stream,
            self.kernels.level,
            (work.units.len(), dims.div_ceil(LANES)),
            &self.raw,
            &work.device_jobs,
            &work.device_units,
            &self.rows,
            &self.targets(stage),
            &u32::from(only_line),
            &values,
            &slopes,
            &mut out
        )
        .map_err(failed)?;
        let sums = work.read(stream, &out, 3 * dims, |_, a, b| a + b);
        sums.map_err(failed)
    }

    /// Adds a tree of this stage to the forecasts.
    pub fn add_tree(&mut self, table: &Table, tree: &Tree, stage: usize) {
        self.attempt(|t| {
            t.add(table, tree, stage).map_err(failed)?;
            Ok(())
        });
    }

    fn add(&mut self, table: &Table, tree: &Tree, stage: usize) -> Result<(), DriverError> {
        let stream = &self.stream;
        let node = |node: &Node| DeviceNode {
            question: question(table, node),
            left: node.left,
            right: node.right,
        };
        let nodes: Vec<DeviceNode> = tree.nodes.iter().map(node).collect();
        let n_nodes = nodes.len() as u32;
        let nodes = upload(stream, &nodes)?;
        let n_leaves = tree.values.len() / self.dims;
        let line = |leaf: usize| match tree.lines.get(leaf) {
            Some(Some(line)) => job(table, &(0..0), line),
            _ => Job::default(),
        };
        let lines: Vec<Job> = (0..n_leaves).map(line).collect();
        let slopes = match tree.slopes.is_empty() {
            true => &vec![0.0; tree.values.len()],
            false => &tree.slopes,
        };
        launch!(
            stream,
            self.kernels.add_tree,
            blocks(self.n),
            &self.bins,
            &self.raw,
            &nodes,
            &n_nodes,
            &upload(stream, &lines)?,
            &upload(stream, &tree.values)?,
            &upload(stream, slopes)?,
            &mut self.pred,
            &(self.n as u32),
            &(self.row_outputs as u32),
            &(self.dims as u32),
            &(self.stages[stage].first as u32)
        )
    }

    /// Weighted mean loss over observed targets, NaN if something went wrong.
    pub fn loss(&mut self) -> f64 {
        let sums = self.attempt(|t| t.losses().map_err(failed));
        sums.map_or(f64::NAN, |(sum, n)| sum / n)
    }

    fn losses(&mut self) -> Result<(f64, f64), DriverError> {
        let chunks = self.n.div_ceil(CHUNK);
        // SAFETY: the kernel writes all of it.
        let mut out = unsafe { room::<f64>(&self.stream, 2 * chunks) }?;
        launch!(
            self.stream,
            self.kernels.loss,
            (chunks, 1),
            &self.y,
            &self.pred,
            &maybe(&self.weight, &self.stream),
            &(self.row_outputs as u32),
            &(self.n as u32),
            &(CHUNK as u32),
            &u32::from(self.is_huber),
            &self.delta,
            &mut out
        )?;
        let parts = download(&self.stream, &out)?;
        let add = |a: (f64, f64), b: &[f64; 2]| (a.0 + b[0], a.1 + b[1]);
        Ok(parts.as_chunks::<2>().0.iter().fold((0.0, 0.0), add))
    }
}

/// Where a column that is constant within a window reads its values.
fn slot(table: &Table, col: Column) -> DeviceSlot {
    let (first, stride) = table.line(col);
    DeviceSlot {
        first: first as u64,
        stride: stride as u64,
    }
}

fn question(table: &Table, node: &Node) -> Question {
    Question {
        slot: slot(table, node.col),
        threshold: node.threshold.into(),
        missing_left: node.missing_left.into(),
    }
}

/// Rows with a line through them.
fn job(table: &Table, rows: &Range<usize>, line: &Line) -> Job {
    Job {
        slot: slot(table, line.col),
        start: rows.start as u32,
        from: line.from,
        above: line.above.into(),
        low: line.range.0,
        high: line.range.1,
        middle: line.middle,
        has_line: 1,
        unused: 0,
    }
}

/// A line that a leaf may follow.
struct Placed {
    leaf: usize,
    input: Reach,
    edge: Option<bool>,
    line: Line,
    /// The range of the line before its middle was known, which its points are cut off at.
    range: (f32, f32),
}

/// Jobs on the GPU, cut into units.
struct Work {
    jobs: usize,
    units: Vec<Unit>,
    device_jobs: CudaSlice<Job>,
    device_units: CudaSlice<Unit>,
}

impl Work {
    fn of(
        stream: &Arc<CudaStream>,
        jobs: Vec<Job>,
        rows: &[Range<usize>],
    ) -> Result<Self, DriverError> {
        let units = units(rows.iter().cloned());
        Ok(Self {
            jobs: jobs.len(),
            device_jobs: upload(stream, &jobs)?,
            device_units: upload(stream, &units)?,
            units,
        })
    }

    fn new(
        stream: &Arc<CudaStream>,
        table: &Table,
        leaves: &[Range<usize>],
        lines: &[Placed],
    ) -> Result<Self, DriverError> {
        let jobs = lines.iter().map(|l| job(table, &leaves[l.leaf], &l.line));
        let rows: Vec<Range<usize>> = lines.iter().map(|l| leaves[l.leaf].clone()).collect();
        Self::of(stream, jobs.collect(), &rows)
    }

    /// For `per` numbers from every unit, all of which the kernel has to write.
    fn room(&self, stream: &Arc<CudaStream>, per: usize) -> Result<CudaSlice<f64>, DriverError> {
        // SAFETY: it is only read after the kernel.
        unsafe { room(stream, self.units.len() * per) }
    }

    /// Adds up what the units of every job returned, `per` numbers each, with `add`.
    fn read(
        &self,
        stream: &Arc<CudaStream>,
        out: &CudaSlice<f64>,
        per: usize,
        add: impl Fn(usize, f64, f64) -> f64,
    ) -> Result<Vec<f64>, DriverError> {
        let parts = download(stream, out)?;
        let mut all = Vec::with_capacity(self.jobs * per);
        let parts = parts.chunks_exact(per);
        for (i, (unit, part)) in self.units.iter().zip(parts).enumerate() {
            if i == 0 || self.units[i - 1].job != unit.job {
                all.extend_from_slice(part);
                continue;
            }
            let from = all.len() - per;
            for (k, (all, &part)) in all[from..].iter_mut().zip(part).enumerate() {
                *all = add(k, *all, part);
            }
        }
        Ok(all)
    }
}

/// The rows of one tree.
struct OnGpu<'a> {
    trainer: &'a mut Trainer,
    n_rows: usize,
}

impl<const W: usize> Place<W> for OnGpu<'_> {
    type Hist = Hist;

    fn n_rows(&self) -> usize {
        self.n_rows
    }

    fn spread(&mut self) -> f64 {
        self.trainer.spread
    }

    fn root(&mut self, _: &Grower<W>, draw: Option<Draw>) -> (Hist, Option<Split>) {
        let rows = 0..self.n_rows;
        let done = self.trainer.attempt(|t| {
            let sums = t.histogram(rows).map_err(failed)?;
            let found = match draw {
                Some(_) => t.search(&sums, None, &[draw, None]).map_err(failed)?[0],
                None => None,
            };
            Ok((sums, found))
        });
        let (sums, found) = done.map_or((None, None), |(sums, found)| (Some(sums), found));
        hist(sums, found)
    }

    fn divide(&mut self, tree: &Grower<W>, rows: Range<usize>, node: &Node, of: &Hist) -> usize {
        let question = question(tree.table, node);
        let start = rows.start;
        let trainer = &mut *self.trainer;
        trainer.attempt(|t| t.divide(question, rows, of.left).map_err(failed));
        start + of.left
    }

    fn children(
        &mut self,
        _: &Grower<W>,
        rows: Range<usize>,
        parent: Hist,
        draws: [Option<Draw>; 2],
    ) -> [(Hist, Option<Split>); 2] {
        let done = self.trainer.attempt(|t| {
            let own = t.histogram(rows).map_err(failed)?;
            let found = t
                .search(&own, parent.sums.as_ref(), &draws)
                .map_err(failed)?;
            Ok((own, found))
        });
        match done {
            Some((own, [a, b])) => [hist(Some(own), a), hist(parent.sums, b)],
            None => [hist(None, None), hist(None, None)],
        }
    }

    fn question(&mut self, _: &Grower<W>, leaves: &[&Hist], draw: &Draw) -> Option<Split> {
        let trainer = &mut *self.trainer;
        trainer.attempt(|t| t.ask(leaves, draw).map_err(failed))?
    }

    fn gains(
        &mut self,
        tree: &Grower<W>,
        leaves: &mut [&mut Hist],
        split: Split,
    ) -> Vec<Option<f64>> {
        let trainer = &mut *self.trainer;
        let found = trainer.attempt(|t| t.answers(tree, leaves, split).map_err(failed));
        let Some(found) = found else {
            return vec![None; leaves.len()];
        };
        let gain = |(leaf, found): (&mut &mut Hist, Found)| {
            leaf.left = found.left as usize;
            (found.is_split != 0).then_some(found.gain)
        };
        leaves.iter_mut().zip(found).map(gain).collect()
    }

    fn recycle(&mut self, hist: Hist) {
        self.trainer.pool.extend(hist.sums);
    }
}

fn hist(sums: Option<CudaSlice<i64>>, found: Option<(Split, usize)>) -> (Hist, Option<Split>) {
    let left = found.map_or(0, |(_, left)| left);
    (Hist { sums, left }, found.map(|(split, _)| split))
}
