//! Where the time of whole rounds goes, for `time_of_whole_rounds`. Outside of tests, nothing is measured.

use cudarc::driver::CudaStream;
#[cfg(test)]
use cudarc::driver::{sys::CUevent_flags, CudaEvent, DriverError};
#[cfg(test)]
use std::sync::{Arc, Mutex};
#[cfg(test)]
use std::time::Instant;

/// What the CPU does meanwhile.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Cpu {
    Reserve,
    Send,
    Start,
    Wait,
}

/// Does `work` for the CPU, which gives the GPU the work `gpu`, if it has a name.
#[cfg(not(test))]
#[inline(always)]
pub(super) fn span<T>(_: &CudaStream, _: Cpu, _: Option<&str>, work: impl FnOnce() -> T) -> T {
    work()
}

#[cfg(test)]
pub(super) fn span<T>(
    stream: &Arc<CudaStream>,
    cpu: Cpu,
    gpu: Option<&'static str>,
    work: impl FnOnce() -> T,
) -> T {
    if CLOCK.lock().unwrap().is_none() {
        return work();
    }
    let event = || stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT));
    let from = gpu.map(|name| (name, event().unwrap()));
    let start = Instant::now();
    let done = work();
    let took = start.elapsed().as_secs_f64() * 1e3;
    let on_gpu = from.map(|(name, from)| (name, from, event().unwrap()));
    let mut clock = CLOCK.lock().unwrap();
    let clock = clock.as_mut().unwrap();
    clock.cpu.push((cpu, took));
    clock.gpu.extend(on_gpu);
    done
}

/// Everything since the clock was started. Only one training may run meanwhile.
#[cfg(test)]
#[derive(Default)]
pub(super) struct Clock {
    /// In ms.
    pub cpu: Vec<(Cpu, f64)>,
    gpu: Vec<(&'static str, CudaEvent, CudaEvent)>,
}

#[cfg(test)]
static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);

#[cfg(test)]
impl Clock {
    pub fn start() {
        *CLOCK.lock().unwrap() = Some(Self::default());
    }

    /// Ends it, if it was started.
    pub fn stop() -> Option<Self> {
        CLOCK.lock().unwrap().take()
    }

    /// The ms that every piece of work took on the GPU.
    pub fn gpu(&self) -> Result<Vec<(&'static str, f64)>, DriverError> {
        let took = |(name, from, to): &(&'static str, CudaEvent, CudaEvent)| {
            let name = name.rsplit('.').next().unwrap();
            Ok((name, from.elapsed_ms(to)?.into()))
        };
        self.gpu.iter().map(took).collect()
    }
}
