//! What everything on the GPU needs: a connection to it, buffers, and a way to start kernels.

use super::clock::{self, Cpu};
use super::code;
use super::Gpus;
use crate::grower::{Column, Table};
use cudarc::driver::sys;
use cudarc::driver::{
    CudaContext, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, DriverError,
};
use std::sync::Arc;

/// Threads of a block.
pub(super) const THREADS: u32 = 256;

/// Rows of a block. More would overflow the 32-bit sums of histograms.
pub(super) const CHUNK: usize = 8192;

/// Where a column reads, as the kernels get it.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct Slot {
    first: u64,
    stride: u32,
    period: u32,
}

// SAFETY: plain numbers, laid out like the struct in common.h.
unsafe impl DeviceRepr for Slot {}

impl Slot {
    pub fn new(table: &Table, col: Column) -> Self {
        let (first, stride, period) = table.line(col);
        Self {
            first: first as u64,
            stride: stride as u32,
            period: period as u32,
        }
    }
}

pub(super) fn failed(e: DriverError) -> String {
    format!("the GPU failed: {e}")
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

/// The GPUs that `gpus` names, in ascending order, if all of them are there and new enough.
pub(super) fn connect(gpus: Gpus) -> Result<Vec<Arc<CudaContext>>, String> {
    // cudarc panics without a driver.
    // SAFETY: loading the library of the driver has no preconditions.
    if !unsafe { sys::is_culib_present() } {
        return Err("found no NVIDIA driver".into());
    }
    let none = |e: DriverError| format!("found no NVIDIA GPU: {e}");
    let count = CudaContext::device_count().map_err(none)? as usize;
    // Without any GPU, connecting to one says why.
    let numbers: Vec<usize> = match gpus {
        Gpus::All => (0..count.max(1)).collect(),
        Gpus::These(bits) => (0..64).filter(|&n| bits >> n & 1 == 1).collect(),
    };
    if let Some(n) = numbers.iter().find(|&&n| count > 0 && n >= count) {
        let s = if count == 1 { "" } else { "s" };
        return Err(format!(
            "found {count} NVIDIA GPU{s}, so there is no cuda:{n}"
        ));
    }
    let one = |n: usize| {
        // A GPU that fails here is broken, so what is loaded on it is given up.
        let forget = |e| {
            code::forget(n);
            e
        };
        let context = CudaContext::new(n).map_err(forget).map_err(none)?;
        let (major, minor) = (context.compute_capability())
            .map_err(forget)
            .map_err(failed)?;
        if (major, minor) < (7, 5) {
            let name = context.name().map_err(failed)?;
            return Err(format!(
                "{name} is too old: it needs compute capability 7.5, and has {major}.{minor}"
            ));
        }
        Ok(context)
    };
    numbers.into_iter().map(one).collect()
}

/// Starts blocks of `THREADS`, or of as many threads as given. The arguments follow the kernel.
macro_rules! launch {
    ($stream:expr, $kernel:expr, $grid:expr, shared $shared:expr, $($arg:expr),+ $(,)?) => {
        $crate::cuda::device::launch!($stream, $kernel, $grid, $crate::cuda::device::THREADS, $shared; $($arg),+)
    };
    ($stream:expr, $kernel:expr, $grid:expr, threads $threads:expr, shared $shared:expr, $($arg:expr),+ $(,)?) => {
        $crate::cuda::device::launch!($stream, $kernel, $grid, $threads, $shared; $($arg),+)
    };
    ($stream:expr, $kernel:expr, $grid:expr, threads $threads:expr, $($arg:expr),+ $(,)?) => {
        $crate::cuda::device::launch!($stream, $kernel, $grid, $threads, 0; $($arg),+)
    };
    ($stream:expr, $kernel:expr, $grid:expr, $($arg:expr),+ $(,)?) => {
        $crate::cuda::device::launch!($stream, $kernel, $grid, $crate::cuda::device::THREADS, 0; $($arg),+)
    };
    ($stream:expr, $kernel:expr, $grid:expr, $threads:expr, $shared:expr; $($arg:expr),+) => {{
        let (x, y): (usize, usize) = $grid;
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (x as u32, y as u32, 1),
            block_dim: ($threads as u32, 1, 1),
            shared_mem_bytes: $shared as u32,
        };
        use $crate::cuda::clock::{span, Cpu};
        span(&$stream, Cpu::Start, Some(stringify!($kernel)), || {
            use cudarc::driver::PushKernelArg as _;
            // SAFETY: the arguments are those of the kernel. It stays within the buffers because rows, columns,
            // bins and leaves are those of the table and the tree.
            unsafe { $stream.launch_builder(&$kernel)$(.arg($arg))+.launch(config) }.map(|_| ())
        })
    }};
}

pub(super) use launch;

/// Blocks for `n` things, one for each thread.
pub(super) fn blocks(n: usize) -> (usize, usize) {
    (n.div_ceil(THREADS as usize), 1)
}

/// A buffer for `n` numbers.
///
/// # Safety
///
/// They have to be written before anything reads them.
pub(super) unsafe fn room<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    n: usize,
) -> Result<CudaSlice<T>, DriverError> {
    clock::span(stream, Cpu::Reserve, None, || unsafe { stream.alloc(n) })
}

/// Copies numbers to the GPU. There is always at least one, as buffers cannot be empty.
pub(super) fn upload<T: DeviceRepr + Default>(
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
pub(super) fn download<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    from: &CudaSlice<T>,
) -> Result<Vec<T>, DriverError> {
    clock::span(stream, Cpu::Wait, Some("copy back"), || {
        stream.clone_dtoh(from)
    })
}

/// Drops what is on the GPU of `stream`. cudarc frees a buffer on the stream of the context that the thread has,
/// so with several GPUs that has to be the buffer's own, or it is freed before the kernels that use it are done.
pub(super) fn bound<T>(stream: &CudaStream, value: T) {
    // Nothing is left to do about a failure.
    let _ = stream.context().bind_to_thread();
    drop(value);
}

/// What is on the GPU of one part, for a `Vec` over parts. As `bound`, but also when an error leaves early.
pub(super) struct Bound<T> {
    stream: Arc<CudaStream>,
    pub(super) value: T,
}

impl<T> Bound<T> {
    pub fn new(stream: &Arc<CudaStream>, value: T) -> Self {
        Self {
            stream: Arc::clone(stream),
            value,
        }
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
}

impl<T> Drop for Bound<T> {
    fn drop(&mut self) {
        // The fields are dropped after this. Nothing is left to do about a failure.
        let _ = self.stream.context().bind_to_thread();
    }
}

/// Copies a buffer to another part, after the work that both streams have. Both wait for the copy, so that the
/// destination does not read before it arrives, and the source is not written again before it was read. Between
/// two GPUs cudarc queues the copy on the source's GPU: our streams are the default ones, which stand for those of
/// the context that the thread has, and cudarc has made that the source's when it starts the copy.
pub(super) fn carry<T>(
    from: &impl DevicePtr<T>,
    from_stream: &Arc<CudaStream>,
    to: &mut impl DevicePtrMut<T>,
    to_stream: &Arc<CudaStream>,
) -> Result<(), DriverError> {
    from_stream.join(to_stream)?;
    to_stream.memcpy_dtod(from, to)?;
    to_stream.join(from_stream)?;
    from_stream.join(to_stream)
}

/// The address of a buffer. It stays the same while the buffer lives, and there is only one stream.
pub(super) fn address<T>(buffer: &impl DevicePtr<T>, stream: &CudaStream) -> u64 {
    buffer.device_ptr(stream).0
}

pub(super) fn maybe<T>(buffer: &Option<CudaSlice<T>>, stream: &CudaStream) -> u64 {
    buffer.as_ref().map_or(0, |b| address(b, stream))
}
