//! The compiled kernels, which are loaded once on every GPU and stay there for every later training.
//! Loading can take seconds, as drivers compile for GPUs without precompiled code.

use super::leaves::LeafKernels;
use super::train::Kernels;
use cudarc::driver::{CudaContext, CudaModule, DriverError};
use cudarc::nvrtc::Ptx;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

const TRAIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/train.fatbin"));
const HISTOGRAM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/histogram.fatbin"));
const LEAVES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/leaves.fatbin"));

/// What is loaded on one GPU.
struct Loaded {
    /// Keeps the primary context of the GPU, which the modules are in. Every other `CudaContext` of this GPU
    /// wraps the same one, so their streams can start these functions.
    context: Arc<CudaContext>,
    train: Arc<CudaModule>,
    histogram: Arc<CudaModule>,
    /// For every width of the sketch that was asked for.
    kernels: Vec<(usize, Arc<Kernels>)>,
    leaf_kernels: Arc<LeafKernels>,
}

impl Loaded {
    fn new(context: &Arc<CudaContext>) -> Result<Self, DriverError> {
        let load = |image: &[u8]| context.load_module(Ptx::from_binary(image.to_vec()));
        Ok(Self {
            context: Arc::clone(context),
            train: load(TRAIN)?,
            histogram: load(HISTOGRAM)?,
            kernels: vec![],
            leaf_kernels: Arc::new(LeafKernels::new(&load(LEAVES)?)?),
        })
    }
}

static LOADED: Mutex<Vec<Loaded>> = Mutex::new(Vec::new());

fn lock() -> MutexGuard<'static, Vec<Loaded>> {
    LOADED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The kernels for a sketch of this width, and those of the leaves, on the GPU of `context`. Loads what is not
/// there yet, while other threads wait.
pub(super) fn kernels(
    context: &Arc<CudaContext>,
    width: usize,
) -> Result<(Arc<Kernels>, Arc<LeafKernels>), DriverError> {
    let mut all = lock();
    let at = match all
        .iter()
        .position(|l| l.context.ordinal() == context.ordinal())
    {
        Some(at) => at,
        None => {
            all.push(Loaded::new(context)?);
            all.len() - 1
        }
    };
    let loaded = &mut all[at];
    let kernels = match loaded.kernels.iter().find(|k| k.0 == width) {
        Some((_, kernels)) => Arc::clone(kernels),
        None => {
            let kernels = Arc::new(Kernels::new(&loaded.train, &loaded.histogram, width)?);
            loaded.kernels.push((width, Arc::clone(&kernels)));
            kernels
        }
    };
    Ok((kernels, Arc::clone(&loaded.leaf_kernels)))
}

/// Gives up what is loaded on a GPU after it failed. The driver only makes a new context once nothing holds
/// the broken one.
pub(super) fn forget(ordinal: usize) {
    lock().retain(|l| l.context.ordinal() != ordinal);
}
