//! Thin PyO3 layer; validation of shapes and parameters lives in the core or in Python.

#[cfg(feature = "cuda")]
use hboost_core::{fit_prepared_on_gpu as core_fit, Failure};
use hboost_core::{EvalUnits, FitData, Model, Params, Prepared, Progress, Windows};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

fn invalid(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[cfg(not(feature = "cuda"))]
use invalid as failed;

// `_model.py` only passes GPUs to hboost-cuda, so this build ignores them.
#[cfg(not(feature = "cuda"))]
fn core_fit(
    params: &Params,
    prepared: &Prepared,
    train: &FitData,
    eval: Option<&FitData>,
    on_round: &mut dyn FnMut(Progress) -> bool,
    _gpus: Option<&[u32]>,
) -> Result<Model, hboost_core::Error> {
    hboost_core::fit_prepared(params, prepared, train, eval, on_round)
}

#[cfg(feature = "cuda")]
fn failed(e: Failure) -> PyErr {
    match e {
        Failure::Invalid(e) => invalid(e),
        Failure::Gpu(e) => pyo3::exceptions::PyRuntimeError::new_err(e),
    }
}

/// `(values, n_features, n_samples, length, stride)`
type RawWindows<'py> = (PyReadonlyArray1<'py, f32>, usize, usize, usize, usize);
/// `(x, future, y, weight, init)`
type RawData<'py> = (
    RawWindows<'py>,
    Option<RawWindows<'py>>,
    PyReadonlyArray1<'py, f32>,
    Option<PyReadonlyArray1<'py, f32>>,
    Option<PyReadonlyArray1<'py, f32>>,
);

fn windows(raw: &RawWindows) -> PyResult<Windows> {
    let (values, n_features, n_samples, length, stride) = raw;
    Windows::new(
        values.as_slice()?.to_vec(),
        *n_features,
        *n_samples,
        *length,
        *stride,
    )
    .map_err(invalid)
}

fn optional(values: &Option<PyReadonlyArray1<f32>>) -> PyResult<Option<Vec<f32>>> {
    let copy = |v: &PyReadonlyArray1<f32>| Ok(v.as_slice()?.to_vec());
    values.as_ref().map(copy).transpose()
}

/// Runs `work` on `n_jobs` threads, or on all cores if that is 0. In the first case this thread
/// waits and looks out for signals such as Ctrl-C, which only the main thread hears of. One that
/// raises sets `stop` and is returned once `work` has ended.
fn with_threads<T: Send>(
    n_jobs: usize,
    stop: &AtomicBool,
    work: impl FnOnce() -> T + Send,
) -> PyResult<T> {
    if n_jobs == 0 {
        return Ok(work());
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(n_jobs).build();
    let pool = pool.map_err(invalid)?;
    std::thread::scope(|scope| {
        let (done, waiting) = mpsc::channel::<()>();
        let worker = scope.spawn(|| {
            let _done = done; // Dropping it ends the wait.
            pool.install(work)
        });
        let mut raised = Ok(());
        while let Err(RecvTimeoutError::Timeout) = waiting.recv_timeout(Duration::from_millis(50)) {
            if raised.is_ok() {
                raised = Python::attach(|py| py.check_signals());
                stop.store(raised.is_err(), Ordering::Relaxed);
            }
        }
        let out = worker
            .join()
            .unwrap_or_else(|e| std::panic::resume_unwind(e));
        raised.map(|()| out)
    })
}

/// `(y, weight, center, scale, order, events)`, see `EvalUnits`.
type RawUnits<'py> = (
    Option<PyReadonlyArray1<'py, f32>>,
    Option<PyReadonlyArray1<'py, f32>>,
    Option<PyReadonlyArray1<'py, f64>>,
    Option<PyReadonlyArray1<'py, f64>>,
    i8,
    Vec<Vec<bool>>,
);

fn units(raw: &RawUnits) -> PyResult<EvalUnits> {
    let (y, weight, center, scale, order, events) = raw;
    let doubles = |v: &Option<PyReadonlyArray1<f64>>| {
        let copy = |v: &PyReadonlyArray1<f64>| Ok::<_, PyErr>(v.as_slice()?.to_vec());
        v.as_ref()
            .map(copy)
            .transpose()
            .map(Option::unwrap_or_default)
    };
    Ok(EvalUnits {
        y: optional(y)?.unwrap_or_default(),
        weight: optional(weight)?,
        center: doubles(center)?,
        scale: doubles(scale)?,
        order: *order,
        events: events.clone(),
    })
}

struct Owned {
    x: Windows,
    future: Option<Windows>,
    y: Vec<f32>,
    weight: Option<Vec<f32>>,
    init: Option<Vec<f32>>,
}

impl Owned {
    fn new(raw: &RawData) -> PyResult<Self> {
        Ok(Self {
            x: windows(&raw.0)?,
            future: raw.1.as_ref().map(windows).transpose()?,
            y: raw.2.as_slice()?.to_vec(),
            weight: optional(&raw.3)?,
            init: optional(&raw.4)?,
        })
    }

    fn borrow(&self, horizon: usize, n_targets: usize) -> FitData<'_> {
        FitData {
            x: &self.x,
            future: self.future.as_ref(),
            y: &self.y,
            weight: self.weight.as_deref(),
            init: self.init.as_deref(),
            horizon,
            n_targets,
        }
    }
}

#[pyclass(frozen, name = "Model")]
struct PyModel(Model);

fn parse(params: &str) -> PyResult<Params> {
    serde_json::from_str(params).map_err(|e| invalid(format!("invalid parameter: {e}")))
}

/// The data of a training and what the core made of it before the first tree.
#[pyclass(frozen, name = "Prepared")]
struct PyPrepared {
    train: Owned,
    eval: Option<Owned>,
    horizon: usize,
    n_targets: usize,
    core: Prepared,
}

/// Bins the inputs. `fit` trains from the result, any number of times, with parameters that agree
/// with these in all that shapes the bins.
#[pyfunction]
#[pyo3(signature = (params, train, eval, horizon, n_targets, n_jobs, judged=None))]
#[allow(clippy::too_many_arguments)]
fn prepare(
    py: Python<'_>,
    params: &str,
    train: RawData,
    eval: Option<RawData>,
    horizon: usize,
    n_targets: usize,
    n_jobs: usize,
    judged: Option<RawUnits>,
) -> PyResult<PyPrepared> {
    let params = parse(params)?;
    let train = Owned::new(&train)?;
    let eval = eval.as_ref().map(Owned::new).transpose()?;
    let stop = AtomicBool::new(false);
    let core = py.detach(|| {
        with_threads(n_jobs, &stop, || {
            Prepared::new(
                &params,
                &train.borrow(horizon, n_targets),
                eval.as_ref().map(|e| e.borrow(horizon, n_targets)).as_ref(),
            )
        })
    })?;
    let mut core = core.map_err(invalid)?;
    if let Some(raw) = &judged {
        core.judge_in(units(raw)?).map_err(invalid)?;
    }
    Ok(PyPrepared {
        core,
        train,
        eval,
        horizon,
        n_targets,
    })
}

/// Train; `on_round(round, train_loss, eval_loss)` runs after each round. It may return `False` to
/// stop and keep the model so far, or raise to give it up.
#[pyfunction]
#[pyo3(signature = (params, prepared, n_jobs, on_round, gpus=None))]
fn fit(
    py: Python<'_>,
    params: &str,
    prepared: &Bound<'_, PyPrepared>,
    n_jobs: usize,
    on_round: Py<PyAny>,
    gpus: Option<Vec<u32>>,
) -> PyResult<PyModel> {
    let params = parse(params)?;
    let prepared = prepared.get();
    let (horizon, n_targets) = (prepared.horizon, prepared.n_targets);
    let (train, eval) = (&prepared.train, &prepared.eval);
    let mut raised = None;
    let stop = AtomicBool::new(false);
    let model = py.detach(|| {
        with_threads(n_jobs, &stop, || {
            core_fit(
                &params,
                &prepared.core,
                &train.borrow(horizon, n_targets),
                eval.as_ref().map(|e| e.borrow(horizon, n_targets)).as_ref(),
                &mut |p: Progress| {
                    Python::attach(|py| {
                        let called = py.check_signals().and_then(|()| {
                            on_round
                                .call1(py, (p.round, p.train_loss, p.eval_loss))?
                                .extract::<bool>(py)
                        });
                        let another = *called.as_ref().unwrap_or(&false);
                        raised = called.err();
                        another && !stop.load(Ordering::Relaxed)
                    })
                },
                gpus.as_deref(),
            )
        })
    })?;
    match raised {
        Some(e) => Err(e),
        None => model.map(PyModel).map_err(failed),
    }
}

#[pymethods]
impl PyModel {
    #[staticmethod]
    fn from_json(s: &str) -> PyResult<Self> {
        Model::from_json(s).map(Self).map_err(invalid)
    }

    fn to_json(&self) -> String {
        self.0.to_json()
    }

    fn importance_json(&self) -> String {
        serde_json::to_string(&self.0.importance()).expect("importances always serialise")
    }

    #[getter]
    fn n_trees(&self) -> usize {
        self.0.n_trees()
    }

    #[getter]
    fn n_rounds(&self) -> usize {
        self.0.n_rounds()
    }

    #[getter]
    fn best_rounds(&self) -> Vec<usize> {
        self.0.best_rounds().to_vec()
    }

    #[getter]
    fn kept_loss(&self) -> Option<f64> {
        self.0.kept_loss()
    }

    #[getter]
    fn start_loss(&self) -> Option<f64> {
        self.0.start_loss()
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: RawWindows,
        future: Option<RawWindows>,
        init: Option<PyReadonlyArray1<'py, f32>>,
        n_jobs: usize,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let x = windows(&x)?;
        let future = future.as_ref().map(windows).transpose()?;
        let init = optional(&init)?;
        let run = || self.0.predict_from(&x, future.as_ref(), init.as_deref());
        let out = py
            .detach(|| with_threads(n_jobs, &AtomicBool::new(false), run))?
            .map_err(invalid)?;
        Ok(out.into_pyarray(py))
    }

    /// `(base, values, forecast)`
    #[allow(clippy::too_many_arguments)]
    fn explain<'py>(
        &self,
        py: Python<'py>,
        x: RawWindows,
        future: Option<RawWindows>,
        init: Option<PyReadonlyArray1<'py, f32>>,
        groups: Vec<Option<usize>>,
        n_groups: usize,
        n_jobs: usize,
    ) -> PyResult<[Bound<'py, PyArray1<f32>>; 3]> {
        let x = windows(&x)?;
        let future = future.as_ref().map(windows).transpose()?;
        let init = optional(&init)?;
        let (future, init) = (future.as_ref(), init.as_deref());
        let run = || self.0.explain(&x, future, init, &groups, n_groups);
        let out = py
            .detach(|| with_threads(n_jobs, &AtomicBool::new(false), run))?
            .map_err(invalid)?;
        Ok([out.base, out.values, out.forecast].map(|v| v.into_pyarray(py)))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModel>()?;
    m.add_class::<PyPrepared>()?;
    m.add_function(wrap_pyfunction!(prepare, m)?)?;
    m.add_function(wrap_pyfunction!(fit, m)?)
}
