"""Training with hboost-cuda. CI has no GPU, so run these by hand before a release."""

import os
import pickle
import subprocess
import sys

import numpy as np
import pytest
from hboost import HBoost, make_windows

pytest.importorskip("hboost_cuda")

# Large enough for the GPU to get the first leaves of every tree.
N, LOOKBACK, HORIZON = 24_000, 96, 6
STRATEGIES = ("trajectory", "step", "causal")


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
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_forecasts_are_close_to_those_of_the_cpu(windows, strategy):
    cpu, gpu = (fit(windows, strategy=strategy, device=device) for device in ("cpu", "cuda"))
    # Where two splits are almost equally good, the rounding can change the choice, and all trees after it differ.
    assert gpu.evals_result_["train"] == pytest.approx(cpu.evals_result_["train"], rel=5e-3)
    inputs = windows.X[-500:], windows.X_future[-500:]
    apart = np.abs(gpu.predict(inputs[0], X_future=inputs[1]) - cpu.predict(inputs[0], X_future=inputs[1]))
    assert apart.mean() < 0.02 * windows.y.std()
    # Its rounding shows in the gains. Without it, the GPU had nothing to do.
    assert gpu.feature_importances() != cpu.feature_importances()


@pytest.mark.gpu
def test_a_model_from_the_gpu_can_be_saved_and_explained(windows, tmp_path):
    model = fit(windows, device="cuda")
    X, known = windows.X[:20], windows.X_future[:20]
    want = model.predict(X, X_future=known)
    model.save(tmp_path / "m.json")
    for copy in (HBoost.load(tmp_path / "m.json"), pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(copy.predict(X, X_future=known), want)
    assert model.explain(X, X_future=known) is not None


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
