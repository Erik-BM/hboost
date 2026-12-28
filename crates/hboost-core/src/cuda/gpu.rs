use super::{Tuning, Values};
use crate::grower::{Cell, Column, Table};
use cudarc::driver::sys::{self, CUdevice_attribute};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig,
    PinnedHostSlice, PushKernelArg,
};
use rayon::prelude::*;
use std::sync::Arc;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/histogram.ptx"));

/// Threads of a block.
pub(super) const THREADS: u32 = 256;

/// Windows of a block. More would overflow the 32-bit sums.
pub(super) const CHUNK: usize = 8192;

/// Values that one thread of the CPU prepares at a time.
const PIECE: usize = 16_384;

/// Where a column reads its bins, as the kernel gets it.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct DeviceSlot {
    pub first: u64,
    pub stride: u64,
}

unsafe impl DeviceRepr for DeviceSlot {}

/// A table on the GPU, with buffers that are kept from leaf to leaf.
pub(crate) struct Gpu {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    /// Bytes that a block can have at most.
    max_shared: usize,
    tuning: Tuning,
    width: usize,
    max_bins: usize,
    rows_per_window: usize,
    bins: CudaSlice<u8>,
    /// Those that `device_slots` holds.
    slots: Vec<DeviceSlot>,
    device_slots: CudaSlice<DeviceSlot>,
    /// The windows of the leaf. `sent` ones are the pinned memory that the GPU copies from.
    sent_windows: PinnedHostSlice<u32>,
    windows: CudaSlice<u32>,
    /// The integers of each gradient, of the weights and of the counts.
    sent_values: PinnedHostSlice<u32>,
    values: CudaSlice<u32>,
    /// What the values were multiplied with.
    scales: Vec<f64>,
    /// Whether `values` are those of the current tree.
    has_tree: bool,
    /// Per column and bin the sums of the gradients, the weights and the counts.
    sums: CudaSlice<i64>,
    received: PinnedHostSlice<i64>,
    /// The first thing that went wrong, after which nothing is done any more.
    error: Option<String>,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // After an error, copies from or to the pinned memory may still be under way. If the driver
        // fails here too, there is nothing left to save.
        let _ = self.stream.synchronize();
    }
}

/// The histograms of a leaf.
pub(crate) struct Filled<'a> {
    sums: &'a [i64],
    scales: &'a [f64],
    max_bins: usize,
}

impl Filled<'_> {
    /// Writes the histogram of the column at place `col` among those that were filled.
    pub fn read<const W: usize>(&self, col: usize, cells: &mut [Cell<W>]) {
        let values = W + 2;
        let sums = &self.sums[col * self.max_bins * values..][..cells.len() * values];
        for (cell, sums) in cells.iter_mut().zip(sums.chunks_exact(values)) {
            let value = |v: usize| sums[v] as f64 / self.scales[v];
            *cell = Cell {
                g: std::array::from_fn(value),
                h: value(W),
                n: value(W + 1),
            };
        }
    }
}

pub(super) fn failed(e: DriverError) -> String {
    format!("the GPU failed: {e}")
}

/// Pinned memory that the CPU reads. The default of cudarc, write-combined, is very slow to read.
///
/// # Safety
///
/// It must be written before it is read.
unsafe fn readable(
    context: &Arc<CudaContext>,
    len: usize,
) -> Result<PinnedHostSlice<i64>, DriverError> {
    context.alloc_pinned_with_flags(len, 0)
}

/// A power of two that brings numbers up to `max` close to `limit`, but not beyond. Whole numbers
/// up to `limit` stay whole.
pub(super) fn scale(max: f64, limit: f64) -> f64 {
    if max == 0.0 {
        return 1.0;
    }
    // Without its fraction, a number is the power of two below it.
    f64::from_bits((limit / max).to_bits() & !((1 << (f64::MANTISSA_DIGITS - 1)) - 1))
}

/// The closest integer, for numbers that fit into 32 bits. Unlike `f64::round`, this takes no function
/// call on any processor.
#[inline(always)]
fn to_integer(v: f64) -> u32 {
    // At this size, the last bit of a number stands for one.
    const SHIFT: f64 = (3_u64 << 51) as f64;
    (v + SHIFT).to_bits() as u32
}

/// The first GPU, if it is new enough.
pub(super) fn connect() -> Result<Arc<CudaContext>, String> {
    // cudarc panics without a driver.
    // SAFETY: loading the library of the driver has no preconditions.
    if !unsafe { sys::is_culib_present() } {
        return Err("found no NVIDIA driver".into());
    }
    let context = CudaContext::new(0).map_err(|e| format!("found no NVIDIA GPU: {e}"))?;
    let (major, minor) = context.compute_capability().map_err(failed)?;
    if (major, minor) < (7, 5) {
        let name = context.name().map_err(failed)?;
        return Err(format!(
            "{name} is too old: it needs compute capability 7.5, and has {major}.{minor}"
        ));
    }
    Ok(context)
}

/// The largest absolute value, or None if any is not finite.
fn largest(n: usize, value: impl Fn(usize) -> f64 + Sync) -> Option<f64> {
    let of_piece = |piece: usize| {
        let (mut max, mut finite) = (0.0, true);
        for i in piece * PIECE..n.min((piece + 1) * PIECE) {
            let size = value(i).abs();
            max = if size > max { size } else { max };
            finite &= size < f64::INFINITY;
        }
        finite.then_some(max)
    };
    let pieces = (0..n.div_ceil(PIECE)).into_par_iter().map(of_piece);
    pieces.reduce(|| Some(0.0), |a, b| Some(a?.max(b?)))
}

/// At least `len` places in a buffer of the GPU. They hold nothing that can be used.
///
/// # Safety
///
/// It must be written before it is read.
unsafe fn reserve<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<T>,
    len: usize,
) -> Result<(), DriverError> {
    if buffer.len() < len {
        *buffer = stream.alloc(len)?;
    }
    Ok(())
}

impl Gpu {
    /// Copies the bins of `table`. Gradients will have `width` numbers, and no column more than
    /// `max_bins` bins.
    pub fn new(
        table: &Table,
        width: usize,
        max_bins: usize,
        tuning: Tuning,
    ) -> Result<Self, String> {
        let context = connect()?;
        Self::on(&context, table, width, max_bins, tuning).map_err(failed)
    }

    fn on(
        context: &Arc<CudaContext>,
        table: &Table,
        width: usize,
        max_bins: usize,
        tuning: Tuning,
    ) -> Result<Self, DriverError> {
        let stream = context.default_stream();
        let module = context.load_module(PTX.into())?;
        let max_shared = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?;
        Ok(Self {
            kernel: module.load_function(&format!("histogram_{width}"))?,
            max_shared: max_shared as usize,
            tuning,
            width,
            max_bins,
            rows_per_window: table.rows_per_window(),
            bins: stream.clone_htod(table.window_bins())?,
            slots: vec![],
            // SAFETY: all of these are written before anything reads them.
            device_slots: unsafe { stream.alloc(1) }?,
            windows: unsafe { stream.alloc(1) }?,
            values: unsafe { stream.alloc(1) }?,
            sums: unsafe { stream.alloc(1) }?,
            sent_windows: unsafe { context.alloc_pinned(1) }?,
            sent_values: unsafe { context.alloc_pinned(1) }?,
            received: unsafe { readable(context, 1) }?,
            scales: vec![],
            has_tree: false,
            error: None,
            stream,
        })
    }

    /// The gradients change.
    pub fn begin_tree(&mut self) {
        self.has_tree = false;
    }

    /// Why the GPU stopped working, if it did.
    pub fn error(&self) -> Option<String> {
        self.error.clone()
    }

    /// Whether to give a leaf to the GPU.
    pub fn is_worth(&self, windows: usize, columns: usize) -> bool {
        columns > 0 && windows > 0 && windows * columns >= self.tuning.least
    }

    /// Starts on the histograms of `columns`, all of which are constant within a window. `rows` has
    /// one row of each window of the leaf.
    pub fn start<const W: usize>(
        &mut self,
        table: &Table,
        columns: &[Column],
        rows: &[u32],
        values: Values<W>,
    ) {
        if self.error.is_none() {
            let done = self.send(table, columns, rows, values);
            let done = done.and_then(|(stride, by_window)| {
                self.launch(rows.len(), stride, by_window).map_err(failed)
            });
            self.error = done.err();
        }
    }

    /// Waits for the histograms. None if something went wrong, now or before.
    pub fn finish(&mut self) -> Option<Filled<'_>> {
        if self.error.is_none() {
            self.error = self.receive().map_err(failed).err();
        }
        if self.error.is_some() {
            return None;
        }
        Some(Filled {
            sums: self.received.as_slice().ok()?,
            scales: &self.scales,
            max_bins: self.max_bins,
        })
    }

    /// Copies a leaf to the GPU, without what is already there. Returns the length of a block of
    /// `values`, and whether these belong to all windows.
    pub(super) fn send<const W: usize>(
        &mut self,
        table: &Table,
        columns: &[Column],
        rows: &[u32],
        values: Values<W>,
    ) -> Result<(usize, bool), String> {
        assert_eq!(W, self.width);
        // An error may have ended the last call before its copies.
        self.stream.synchronize().map_err(failed)?;
        self.send_leaf(table, columns, rows).map_err(failed)?;
        match values {
            Values::OfLeaf(cells) => {
                assert_eq!(rows.len(), cells.len());
                self.has_tree = false;
                self.send_values(cells.len(), |i, v| match v.checked_sub(W) {
                    None => cells[i].g[v],
                    Some(0) => cells[i].h,
                    Some(_) => cells[i].n,
                })?;
                Ok((cells.len(), false))
            }
            Values::OfTree { grad, hess } => {
                if !self.has_tree {
                    self.send_values(hess.len(), |i, v| match v.checked_sub(W) {
                        None => f64::from(grad[i][v]),
                        Some(0) => f64::from(hess[i]),
                        Some(_) => 1.0,
                    })?;
                    self.has_tree = true;
                }
                Ok((hess.len(), true))
            }
        }
    }

    /// Copies the windows, and the slots if they are not those of the last leaf.
    fn send_leaf(
        &mut self,
        table: &Table,
        columns: &[Column],
        rows: &[u32],
    ) -> Result<(), DriverError> {
        let slot = |&col: &Column| {
            let (first, stride) = table.line(col);
            DeviceSlot {
                first: first as u64,
                stride: stride as u64,
            }
        };
        let slots: Vec<DeviceSlot> = columns.iter().map(slot).collect();
        if self.slots != slots {
            self.slots.clear();
            // SAFETY: written on the next line.
            unsafe { reserve(&self.stream, &mut self.device_slots, slots.len()) }?;
            self.stream.memcpy_htod(&slots, &mut self.device_slots)?;
            // `slots` must outlive the copy.
            self.stream.synchronize()?;
            self.slots = slots;
        }
        let (n, steps) = (rows.len(), self.rows_per_window as u32);
        if self.sent_windows.len() < n {
            // SAFETY: written below, as far as it is sent.
            self.sent_windows = unsafe { self.stream.context().alloc_pinned(n) }?;
        }
        let sent = &mut self.sent_windows.as_mut_slice()?[..n];
        let pieces = sent.par_chunks_mut(PIECE).zip(rows.par_chunks(PIECE));
        pieces.for_each(|(to, rows)| match steps {
            1 => to.copy_from_slice(rows),
            _ => to.iter_mut().zip(rows).for_each(|(w, r)| *w = r / steps),
        });
        // SAFETY: written on the next line, as far as the kernel reads.
        unsafe { reserve(&self.stream, &mut self.windows, n) }?;
        // `send` and `drop` wait for the copy before they touch `sent_windows`.
        self.stream.memcpy_htod(&*sent, &mut self.windows)
    }

    /// Turns `n` times `width + 2` values into integers and copies them to the GPU.
    fn send_values(
        &mut self,
        n: usize,
        value: impl Fn(usize, usize) -> f64 + Sync,
    ) -> Result<(), String> {
        let values = self.width + 2;
        let limit = ((1 << 31) / CHUNK - 1) as f64;
        let scales = (0..values).map(|v| largest(n, |i| value(i, v)).map(|m| scale(m, limit)));
        self.scales = scales
            .collect::<Option<_>>()
            .ok_or("gradients and weights must be finite to train on a GPU")?;
        if self.sent_values.len() < n * values {
            // SAFETY: written below, as far as it is sent.
            let sent = unsafe { self.stream.context().alloc_pinned(n * values) };
            self.sent_values = sent.map_err(failed)?;
        }
        let sent = &mut self.sent_values.as_mut_slice().map_err(failed)?[..n * values];
        sent.par_chunks_mut(n.max(1))
            .zip(&self.scales)
            .enumerate()
            .for_each(|(v, (to, scale))| {
                to.par_chunks_mut(PIECE)
                    .enumerate()
                    .for_each(|(piece, to)| {
                        for (k, to) in to.iter_mut().enumerate() {
                            *to = to_integer(value(piece * PIECE + k, v) * scale);
                        }
                    });
            });
        // SAFETY: written on the next line, as far as the kernel reads.
        unsafe { reserve(&self.stream, &mut self.values, n * values) }.map_err(failed)?;
        // `send` and `drop` wait for the copy before they touch `sent_values`.
        self.stream
            .memcpy_htod(&*sent, &mut self.values)
            .map_err(failed)
    }

    /// Integers in the histograms of all columns.
    fn n_sums(&self) -> usize {
        self.slots.len() * self.max_bins * (self.width + 2)
    }

    /// Adds up the `n` windows that were sent, with what `send` returned.
    pub(super) fn launch(
        &mut self,
        n: usize,
        stride: usize,
        by_window: bool,
    ) -> Result<(), DriverError> {
        let (len, values) = (self.n_sums(), self.width + 2);
        if len == 0 || n == 0 {
            return Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE));
        }
        // SAFETY: set to zero on the next line.
        unsafe { reserve(&self.stream, &mut self.sums, len) }?;
        self.stream.memset_zeros(&mut self.sums.slice_mut(..len))?;
        // 255 bins of 18 values take 18 KB, and every GPU offers 48 KB.
        let column = self.max_bins * values * size_of::<u32>();
        let per_block = self.tuning.shared.min(self.max_shared) / column;
        let per_block = per_block.clamp(1, self.slots.len());
        let config = LaunchConfig {
            grid_dim: (
                self.slots.len().div_ceil(per_block) as u32,
                n.div_ceil(CHUNK) as u32,
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: (per_block * column) as u32,
        };
        let (columns, n, stride) = (self.slots.len() as u32, n as u32, stride as u32);
        let (by_window, max_bins) = (u32::from(by_window), self.max_bins as u32);
        let (per_block, chunk) = (per_block as u32, CHUNK as u32);
        // SAFETY: the arguments are those of `KERNEL` in histogram.cu. Its reads stay within the
        // buffers because the windows and slots are those of the table, and its writes within `len`
        // because no bin reaches `max_bins`.
        unsafe {
            self.stream
                .launch_builder(&self.kernel)
                .arg(&self.bins)
                .arg(&self.device_slots)
                .arg(&columns)
                .arg(&self.windows)
                .arg(&n)
                .arg(&self.values)
                .arg(&stride)
                .arg(&by_window)
                .arg(&max_bins)
                .arg(&per_block)
                .arg(&chunk)
                .arg(&mut self.sums)
                .launch(config)
        }?;
        Ok(())
    }

    /// Copies the histograms back, and waits for them.
    fn receive(&mut self) -> Result<(), DriverError> {
        let len = self.n_sums();
        if self.received.len() < len {
            // SAFETY: written below, as far as it is read.
            self.received = unsafe { readable(self.stream.context(), len) }?;
        }
        let to = &mut self.received.as_mut_slice()?[..len];
        self.stream.memcpy_dtoh(&self.sums.slice(..len), to)?;
        self.stream.synchronize()
    }

    /// Waits for everything that was started.
    #[cfg(test)]
    pub(super) fn wait(&self) {
        self.stream.synchronize().unwrap();
    }
}
