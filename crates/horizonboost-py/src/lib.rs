//! Thin PyO3 layer; validation of shapes and parameters lives in the core or in Python.

use horizonboost_core::{fit as core_fit, FitData, Model, Params, Progress, Windows};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn invalid(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// `(values, n_features, n_samples, length, stride)`
type RawWindows<'py> = (PyReadonlyArray1<'py, f32>, usize, usize, usize, usize);
/// `(x, future, y, weight)`
type RawData<'py> = (
    RawWindows<'py>,
    Option<RawWindows<'py>>,
    PyReadonlyArray1<'py, f32>,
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

struct Owned {
    x: Windows,
    future: Option<Windows>,
    y: Vec<f32>,
    weight: Option<Vec<f32>>,
}

impl Owned {
    fn new(raw: &RawData) -> PyResult<Self> {
        Ok(Self {
            x: windows(&raw.0)?,
            future: raw.1.as_ref().map(windows).transpose()?,
            y: raw.2.as_slice()?.to_vec(),
            weight: raw
                .3
                .as_ref()
                .map(|w| w.as_slice().map(<[f32]>::to_vec))
                .transpose()?,
        })
    }

    fn borrow(&self, horizon: usize, n_targets: usize) -> FitData<'_> {
        FitData {
            x: &self.x,
            future: self.future.as_ref(),
            y: &self.y,
            weight: self.weight.as_deref(),
            horizon,
            n_targets,
        }
    }
}

#[pyclass(frozen, name = "Model")]
struct PyModel(Model);

/// Train; `on_round(round, train_loss, eval_loss)` runs after each round and may raise to stop.
#[pyfunction]
fn fit(
    py: Python<'_>,
    params: &str,
    train: RawData,
    eval: Option<RawData>,
    horizon: usize,
    n_targets: usize,
    on_round: Py<PyAny>,
) -> PyResult<PyModel> {
    let params: Params =
        serde_json::from_str(params).map_err(|e| invalid(format!("invalid parameter: {e}")))?;
    let train = Owned::new(&train)?;
    let eval = eval.as_ref().map(Owned::new).transpose()?;
    let mut raised = None;
    let model = py.detach(|| {
        core_fit(
            &params,
            &train.borrow(horizon, n_targets),
            eval.as_ref().map(|e| e.borrow(horizon, n_targets)).as_ref(),
            &mut |p: Progress| {
                Python::attach(|py| {
                    let called = py
                        .check_signals()
                        .and_then(|()| on_round.call1(py, (p.round, p.train_loss, p.eval_loss)));
                    raised = called.err();
                    raised.is_none()
                })
            },
        )
    });
    match raised {
        Some(e) => Err(e),
        None => model.map(PyModel).map_err(invalid),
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

    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: RawWindows,
        future: Option<RawWindows>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let x = windows(&x)?;
        let future = future.as_ref().map(windows).transpose()?;
        let out = py
            .detach(|| self.0.predict(&x, future.as_ref()))
            .map_err(invalid)?;
        Ok(out.into_pyarray(py))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModel>()?;
    m.add_function(wrap_pyfunction!(fit, m)?)
}
