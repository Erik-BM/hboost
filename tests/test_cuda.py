"""Training with hboost-cuda. CI has no GPU, so run these by hand before a release."""

import ctypes
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest
from hboost import HBoost, HBoostClassifier, make_windows

from test_eval_metric import LEVELS, assert_true, data, fitted, labels, model, scored

pytest.importorskip("hboost_cuda")

N, LOOKBACK, HORIZON = 10_000, 48, 6
MODELS = {
    "trajectory": {},
    "step": {"strategy": "step", "seasonal_lags": [24]},
    "neighbors": {"strategy": "step", "neighbors": 1},
    "causal": {"strategy": "causal"},
    "recursive": {"strategy": "recursive"},
    "l1": {"objective": "l1"},
    "mape": {"objective": "mape"},
    "quantiles": {"objective": "quantile", "quantiles": [0.1, 0.5, 0.9]},
    "line_trim": {"line_trim": 0.02},
}


def gpu_count():
    """How many GPUs the CUDA driver shows this process, and 0 without a driver."""
    try:
        driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    except OSError:
        return 0
    count = ctypes.c_int(0)
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)):
        return 0
    return count.value


two_gpus = pytest.mark.skipif(gpu_count() < 2, reason="needs two NVIDIA GPUs")


@pytest.fixture(scope="module")
def windows():
    rng = np.random.default_rng(0)
    t = np.arange(N + LOOKBACK + HORIZON - 1)
    wind = np.convolve(rng.normal(size=len(t) + 23), np.ones(24), "valid") / 5
    price = np.sin(2 * np.pi * t / 24) - wind + 0.2 * rng.normal(size=len(t))
    return make_windows(np.column_stack([price, wind]), LOOKBACK, HORIZON, targets=[0], future=wind[:, None])


def fit(w, **params):
    return HBoost(n_estimators=10, **params).fit(w.X, w.y, X_future=w.X_future)


@pytest.mark.gpu
@pytest.mark.parametrize("name", MODELS)
def test_forecasts_are_close_to_those_of_the_cpu(windows, name):
    cpu, gpu = (fit(windows, **MODELS[name], device=device) for device in ("cpu", "cuda"))
    # Where two splits are almost equally good, the rounding can change the choice, and all trees after it differ.
    assert gpu.evals_result_["train"] == pytest.approx(cpu.evals_result_["train"], rel=5e-3)
    inputs = windows.X[-500:], windows.X_future[-500:]
    apart = np.abs(gpu.predict(inputs[0], X_future=inputs[1]) - cpu.predict(inputs[0], X_future=inputs[1]))
    assert apart.mean() < 0.02 * windows.y.std()
    if name == "trajectory":
        # Its rounding shows in the gains. Without it, the GPU had nothing to do.
        assert gpu.feature_importances() != cpu.feature_importances()


@pytest.mark.gpu
def test_classes_and_chains_of_targets_are_close_to_those_of_the_cpu(windows):
    inputs = windows.X[-500:], windows.X_future[-500:]
    direction = np.sign(np.round(windows.y[..., 0]))
    pair = np.concatenate([windows.y, windows.y + np.abs(windows.X[:, -HORIZON:, 1:])], axis=2)
    for kind, y, params in [
        (HBoostClassifier, direction, {"objective": "wrong_side"}),
        (HBoost, pair, {"target_order": "ascending", "nonnegative_gaps": True}),
    ]:
        cpu, gpu = (
            kind(n_estimators=10, device=device, **params).fit(windows.X, y, X_future=windows.X_future)
            for device in ("cpu", "cuda")
        )
        assert gpu.evals_result_["train"] == pytest.approx(cpu.evals_result_["train"], rel=5e-3)
        a, b = (getattr(m, "predict_proba", m.predict)(inputs[0], X_future=inputs[1]) for m in (cpu, gpu))
        assert np.abs(a - b).mean() < 0.02 * y.std()


@pytest.mark.gpu
def test_a_model_from_the_gpu_can_be_saved_and_explained(windows, tmp_path):
    model = fit(windows, device="cuda")
    X, known = windows.X[:20], windows.X_future[:20]
    want = model.predict(X, X_future=known)
    model.save(tmp_path / "m.json")
    for copy in (HBoost.load(tmp_path / "m.json"), pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(copy.predict(X, X_future=known), want)
    assert model.explain(X, X_future=known) is not None


JUDGED = [
    dict(eval_metric="mae", normalize="mean"),
    dict(eval_metric="rmse", target_order="descending"),
    dict(eval_metric="wape", strategy="step", drop_rate=0.2),
    dict(eval_metric="crps", objective="quantile", quantiles=LEVELS, normalize="median"),
]


@pytest.mark.gpu
@pytest.mark.parametrize("params", JUDGED)
def test_the_metric_from_the_gpu_is_that_of_the_fitted_model(params):
    X, y, weight = data()
    est = fitted(model(device="cuda", **params), X, y, weight)
    assert_true(est, params["eval_metric"], X, y, weight)


@pytest.mark.gpu
def test_a_metric_of_classes_and_outputs_that_stop_on_their_own_are_judged_on_the_gpu():
    X, y, weight = labels()
    est = fitted(model(HBoostClassifier, eval_metric="brier", device="cuda"), X, y, weight)
    assert_true(est, "brier", X, y, weight)
    X, y, weight = data()
    est = fitted(model(eval_metric="mae", early_stopping_per_output=True, device="cuda"), X, y, weight)
    assert est._kept_loss == pytest.approx(scored("mae", est, X, y, weight), rel=1e-5)


@pytest.mark.gpu
def test_two_runs_give_the_same_model(windows):
    first, second = (fit(windows, device="cuda", subsample=0.7).__getstate__()["_model"] for _ in range(2))
    assert first == second


@pytest.mark.gpu
def test_a_callback_that_raises_ends_training(windows):
    def stop(*_):
        raise KeyError("enough")

    with pytest.raises(KeyError, match="enough"):
        HBoost(device="cuda").fit(windows.X, windows.y, X_future=windows.X_future, callback=stop)


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["cuda:63", "cuda:0,63"])
def test_a_gpu_that_does_not_exist_is_refused_and_leaves_the_model_as_it_was(windows, device):
    model = fit(windows)
    X, known = windows.X[-500:], windows.X_future[-500:]
    want = model.predict(X, X_future=known)
    count = gpu_count()
    there = f"found {count} NVIDIA GPU{'' if count == 1 else 's'}, so there is no cuda:63"
    with pytest.raises(RuntimeError, match=there):
        model.set_params(device=device).fit(windows.X, windows.y + 9, X_future=windows.X_future)
    np.testing.assert_array_equal(model.predict(X, X_future=known), want)


@pytest.mark.gpu
@two_gpus
def test_forecasts_from_two_gpus_are_close_to_those_of_the_cpu(windows):
    cpu, gpu = (fit(windows, device=device) for device in ("cpu", "cuda:0,1"))
    assert gpu.evals_result_["train"] == pytest.approx(cpu.evals_result_["train"], rel=5e-3)
    X, known = windows.X[-500:], windows.X_future[-500:]
    apart = np.abs(gpu.predict(X, X_future=known) - cpu.predict(X, X_future=known))
    assert apart.mean() < 0.02 * windows.y.std()


@pytest.mark.gpu
@two_gpus
def test_two_fits_on_two_gpus_give_the_same_forecasts(windows):
    X, known = windows.X[-500:], windows.X_future[-500:]
    first, second = (fit(windows, device="cuda:0,1", subsample=0.7).predict(X, X_future=known) for _ in range(2))
    np.testing.assert_array_equal(first, second)


def test_a_fit_without_a_gpu_leaves_the_model_as_it_was():
    """Another process, since the driver reads this variable only once."""
    code = """
import numpy as np
from hboost import HBoost
X = np.random.default_rng(0).normal(size=(200, 12, 1))
model = HBoost(n_estimators=3).fit(X, X[:, :2])
want = model.predict(X)
try:
    model.set_params(device="cuda").fit(X, X[:, :2] + 9)
except RuntimeError as e:
    assert "found no NVIDIA" in str(e), e
else:
    raise SystemExit("trained without a GPU")
np.testing.assert_array_equal(model.predict(X), want)
"""
    subprocess.run([sys.executable, "-c", code], env=os.environ | {"CUDA_VISIBLE_DEVICES": ""}, check=True)
