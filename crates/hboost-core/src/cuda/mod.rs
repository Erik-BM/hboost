//! Histograms on an NVIDIA GPU.
//!
//! The bins are copied once. For every leaf its rows and gradients go over, and its histogram comes
//! back. The GPU adds up integers, whose sum does not depend on the order of its threads.

// Nothing trains with it yet.
#![allow(dead_code)]

use crate::grower::{Cell, Slot, Table};
use cudarc::driver::sys::{self, CUdevice_attribute};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig,
    PinnedHostSlice, PushKernelArg,
};
use rayon::prelude::*;
use std::sync::Arc;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/histogram.ptx"));

/// Threads of a block.
const THREADS: u32 = 256;

/// Values that one thread of the CPU prepares at a time.
const PIECE: usize = 16_384;

/// How the kernel does its work. The best choice has to be measured.
#[derive(Debug, Clone, Copy)]
struct Tuning {
    /// 64-bit sums in shared memory instead of 32-bit ones. Gradients then keep 30 bits, not 18.
    wide: bool,
    /// Shared memory of a block in bytes, which decides how many columns it does.
    shared: usize,
}

impl Tuning {
    /// Rows of a block. More would overflow the 32-bit sums.
    const CHUNK: usize = 8192;

    /// The largest integer that a gradient, weight or count may become.
    fn limit(self) -> f64 {
        match self.wide {
            true => (1 << 30) as f64,
            false => ((1 << 31) / Self::CHUNK - 1) as f64,
        }
    }
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            wide: false,
            shared: 16 << 10,
        }
    }
}

/// `Slot` as the kernel reads it.
#[repr(C)]
#[derive(Clone, Copy)]
struct DeviceSlot {
    offset: u64,
    anchor: u32,
    unused: u32,
}

unsafe impl DeviceRepr for DeviceSlot {}

/// A table on the GPU, with buffers that are kept from leaf to leaf.
pub(crate) struct Gpu {
    stream: Arc<CudaStream>,
    /// With 32-bit and with 64-bit sums in shared memory.
    kernels: [CudaFunction; 2],
    /// Bytes that a block can have at most.
    max_shared: usize,
    tuning: Tuning,
    width: usize,
    max_bins: usize,
    table_rows: usize,
    bins: CudaSlice<u8>,
    /// One after the other, `table_rows` each.
    anchors: CudaSlice<u32>,
    /// The columns that `device_slots` holds.
    slots: Vec<Slot>,
    device_slots: CudaSlice<DeviceSlot>,
    /// The rows of the leaf, then the integers of each gradient, the weights and the counts.
    sent: PinnedHostSlice<u32>,
    input: CudaSlice<u32>,
    /// What the values were multiplied with.
    scales: Vec<f64>,
    /// Per column and bin the sums of the gradients, the weights and the counts.
    sums: CudaSlice<i64>,
    received: PinnedHostSlice<i64>,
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
        let values = self.scales.len();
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

fn failed(e: DriverError) -> String {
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
fn scale(max: f64, limit: f64) -> f64 {
    if max == 0.0 {
        return 1.0;
    }
    // Without its fraction, a number is the power of two below it.
    f64::from_bits((limit / max).to_bits() & !((1 << (f64::MANTISSA_DIGITS - 1)) - 1))
}

impl Gpu {
    /// Copies the bins of `table`. Gradients will have `width` numbers, and no column more than
    /// `max_bins` bins.
    pub fn new(table: &Table, width: usize, max_bins: usize) -> Result<Self, String> {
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
        Self::on(&context, table, width, max_bins).map_err(failed)
    }

    fn on(
        context: &Arc<CudaContext>,
        table: &Table,
        width: usize,
        max_bins: usize,
    ) -> Result<Self, DriverError> {
        let stream = context.default_stream();
        let module = context.load_module(PTX.into())?;
        let kernel = |sums: &str| module.load_function(&format!("{sums}_{width}"));
        let max_shared = context
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?;
        Ok(Self {
            kernels: [kernel("narrow")?, kernel("wide")?],
            max_shared: max_shared as usize,
            tuning: Tuning::default(),
            width,
            max_bins,
            table_rows: table.n_rows(),
            bins: stream.clone_htod(&table.bins)?,
            anchors: stream.clone_htod(&table.anchors.concat())?,
            slots: vec![],
            // SAFETY: all of these are written before anything reads them.
            device_slots: unsafe { stream.alloc(1) }?,
            input: unsafe { stream.alloc(1) }?,
            sums: unsafe { stream.alloc(1) }?,
            sent: unsafe { context.alloc_pinned(1) }?,
            received: unsafe { readable(context, 1) }?,
            scales: vec![],
            stream,
        })
    }

    /// The histograms of `columns` for a leaf with these `rows`, whose gradients, weights and counts
    /// are in `cells`.
    pub fn fill<const W: usize>(
        &mut self,
        columns: &[Slot],
        rows: &[u32],
        cells: &[Cell<W>],
    ) -> Result<Filled<'_>, String> {
        self.prepare(rows, cells)?;
        self.send(columns, rows.len()).map_err(failed)?;
        self.launch(rows.len()).map_err(failed)?;
        self.receive().map_err(failed)
    }

    /// Turns the values into integers, in the memory that the GPU copies from.
    fn prepare<const W: usize>(&mut self, rows: &[u32], cells: &[Cell<W>]) -> Result<(), String> {
        assert_eq!((W, rows.len()), (self.width, cells.len()));
        // An error may have ended the last call before its copies.
        self.stream.synchronize().map_err(failed)?;
        let (n, values) = (rows.len(), W + 2);
        if self.sent.len() < n * (values + 1) {
            // SAFETY: written below, as far as it is sent.
            let sent = unsafe { self.stream.context().alloc_pinned(n * (values + 1)) };
            self.sent = sent.map_err(failed)?;
        }
        let value = |cell: &Cell<W>, v: usize| match v.checked_sub(W) {
            None => cell.g[v],
            Some(0) => cell.h,
            Some(_) => cell.n,
        };
        let limit = self.tuning.limit();
        // Unlike `f64::max`, this keeps NaN.
        let larger = |a: f64, b: f64| if b > a || b.is_nan() { b } else { a };
        let largest = |v: usize| {
            let of_piece = |cells: &[Cell<W>]| {
                let sizes = cells.iter().map(|c| value(c, v).abs());
                sizes.fold(0.0, larger)
            };
            let pieces = cells.par_chunks(PIECE).map(of_piece);
            pieces.reduce(|| 0.0, larger)
        };
        let largest: Vec<f64> = (0..values).into_par_iter().map(largest).collect();
        if !largest.iter().all(|m| m.is_finite()) {
            return Err("gradients and weights must be finite to train on a GPU".into());
        }
        self.scales = largest.iter().map(|&m| scale(m, limit)).collect();
        if n == 0 {
            return Ok(());
        }
        let sent = self.sent.as_mut_slice().map_err(failed)?;
        let (to_rows, to_values) = sent[..n * (values + 1)].split_at_mut(n);
        to_rows
            .par_chunks_mut(PIECE)
            .zip(rows.par_chunks(PIECE))
            .for_each(|(to, from)| to.copy_from_slice(from));
        to_values
            .par_chunks_mut(n)
            .zip(&self.scales)
            .enumerate()
            .for_each(|(v, (to, scale))| {
                to.par_chunks_mut(PIECE)
                    .zip(cells.par_chunks(PIECE))
                    .for_each(|(to, cells)| {
                        for (to, cell) in to.iter_mut().zip(cells) {
                            *to = (value(cell, v) * scale).round_ties_even() as i32 as u32;
                        }
                    });
            });
        Ok(())
    }

    /// Copies the prepared leaf to the GPU, and `columns` if they are not those of the last leaf.
    fn send(&mut self, columns: &[Slot], n: usize) -> Result<(), DriverError> {
        if self.slots != columns {
            self.slots.clear();
            let slots: Vec<DeviceSlot> = columns
                .iter()
                .map(|s| DeviceSlot {
                    offset: s.offset as u64,
                    anchor: s.anchor,
                    unused: 0,
                })
                .collect();
            if self.device_slots.len() < slots.len() {
                // SAFETY: written on the next line.
                self.device_slots = unsafe { self.stream.alloc(slots.len()) }?;
            }
            self.stream.memcpy_htod(&slots, &mut self.device_slots)?;
            // `slots` must outlive the copy.
            self.stream.synchronize()?;
            self.slots.extend(columns);
        }
        let len = n * (self.width + 3);
        if self.input.len() < len {
            // SAFETY: written on the next line, as far as the kernel reads.
            self.input = unsafe { self.stream.alloc(len) }?;
        }
        // `prepare` and `drop` wait for the copy before they touch `sent`.
        self.stream
            .memcpy_htod(&self.sent.as_slice()?[..len], &mut self.input)
    }

    /// Integers in the histograms of all columns.
    fn n_sums(&self) -> usize {
        self.slots.len() * self.max_bins * (self.width + 2)
    }

    fn launch(&mut self, n: usize) -> Result<(), DriverError> {
        let (len, values, wide) = (self.n_sums(), self.width + 2, self.tuning.wide);
        if self.sums.len() < len {
            // SAFETY: set to zero on the next line.
            self.sums = unsafe { self.stream.alloc(len) }?;
        }
        if len == 0 {
            return Ok(());
        }
        self.stream.memset_zeros(&mut self.sums.slice_mut(..len))?;
        if n == 0 {
            return Ok(());
        }
        // 255 bins of 18 values with 64 bits take 36 KB, and every GPU offers 48 KB.
        let column = self.max_bins * values * if wide { 8 } else { 4 };
        let per_block = self.tuning.shared.min(self.max_shared) / column;
        let per_block = per_block.clamp(1, self.slots.len());
        let config = LaunchConfig {
            grid_dim: (
                self.slots.len().div_ceil(per_block) as u32,
                n.div_ceil(Tuning::CHUNK) as u32,
                1,
            ),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: (per_block * column) as u32,
        };
        let (table_rows, columns) = (self.table_rows as u32, self.slots.len() as u32);
        let (n, max_bins) = (n as u32, self.max_bins as u32);
        let (per_block, chunk) = (per_block as u32, Tuning::CHUNK as u32);
        // SAFETY: the arguments are those of `KERNEL` in histogram.cu. Its reads stay within the
        // buffers because the rows and slots are those of the table, and its writes within `len`
        // because no bin reaches `max_bins`.
        unsafe {
            self.stream
                .launch_builder(&self.kernels[usize::from(wide)])
                .arg(&self.bins)
                .arg(&self.anchors)
                .arg(&table_rows)
                .arg(&self.device_slots)
                .arg(&columns)
                .arg(&self.input)
                .arg(&n)
                .arg(&max_bins)
                .arg(&per_block)
                .arg(&chunk)
                .arg(&mut self.sums)
                .launch(config)
        }?;
        Ok(())
    }

    /// Copies the histograms back, and waits for them.
    fn receive(&mut self) -> Result<Filled<'_>, DriverError> {
        let len = self.n_sums();
        if self.received.len() < len {
            // SAFETY: written below, as far as it is read.
            self.received = unsafe { readable(self.stream.context(), len) }?;
        }
        if len > 0 {
            let to = &mut self.received.as_mut_slice()?[..len];
            self.stream.memcpy_dtoh(&self.sums.slice(..len), to)?;
        }
        self.stream.synchronize()?;
        Ok(Filled {
            sums: &self.received.as_slice()?[..len],
            scales: &self.scales,
            max_bins: self.max_bins,
        })
    }
}

#[cfg(test)]
mod tests;
