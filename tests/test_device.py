"""Choosing where to train, on machines without a GPU too."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from hboost import Ensembler, HBoost, HBoostClassifier, Thief, _core, tune

SMALL = dict(n_estimators=3, max_leaves=4, min_samples_leaf=5)


@pytest.fixture
def data():
    X = np.random.default_rng(0).normal(size=(120, 12, 2)).astype(np.float32)
    return X, X[:, -4:, 0] * 2 + 1


def pretend(monkeypatch, version=None, **core):
    """Install a hboost-cuda with this version, or by default with that of hboost."""
    from hboost import __version__

    package = SimpleNamespace(__version__=version or __version__, _core=SimpleNamespace(**core))
    monkeypatch.setitem(sys.modules, "hboost_cuda", package)


def test_an_unknown_device_is_refused(data):
    for device in ("gpu", "cuda:0", None):
        with pytest.raises(ValueError, match="device"):
            HBoost(device=device, **SMALL).fit(*data)


def test_a_missing_package_is_named(data, monkeypatch):
    monkeypatch.setitem(sys.modules, "hboost_cuda", None)
    with pytest.raises(ImportError, match=r"hboost\[cuda\]"):
        HBoost(device="cuda", **SMALL).fit(*data)


def test_another_version_is_refused(data, monkeypatch):
    pretend(monkeypatch, version="0.0.1", fit=_core.fit, prepare=_core.prepare)
    with pytest.raises(ImportError, match="0.0.1"):
        HBoost(device="cuda", **SMALL).fit(*data)


def test_a_failure_of_the_gpu_leaves_the_model_as_it_was(data, monkeypatch):
    def fit(*_):
        raise RuntimeError("found no NVIDIA GPU")

    X, y = data
    model = HBoost(**SMALL).fit(X, y)
    want = model.predict(X)
    pretend(monkeypatch, fit=fit, prepare=_core.prepare)
    with pytest.raises(RuntimeError, match="no NVIDIA GPU"):
        model.set_params(device="cuda").fit(X, y + 100)
    np.testing.assert_array_equal(model.predict(X), want)


def test_every_model_passes_the_device_on(data, monkeypatch):
    X, y = data
    calls = []

    def fit(*args):
        calls.append(1)
        return _core.fit(*args)

    pretend(monkeypatch, fit=fit, prepare=_core.prepare)
    HBoost(device="cuda", **SMALL).fit(X, y, budget=0.2)
    assert len(calls) == 2  # The trial, and training itself.
    calls.clear()
    HBoostClassifier(device="cuda", classes=(0, 1), **SMALL).fit(X, (y > 1).astype(int))
    assert len(calls) == 1
    one = HBoost(device="cuda", **SMALL)
    for model in (Thief(one, list("aabb"), period=4), Ensembler(one, list("aabb"), period=4)):
        calls.clear()
        model.fit(X, y)
        assert len(calls) > 1


def test_tuning_scores_a_model_without_trees(monkeypatch):
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(300, 6, 1)), rng.normal(size=(300, 1))  # Every tree makes the forecast worse.
    pretend(monkeypatch, fit=_core.fit, prepare=_core.prepare)
    params = SMALL | dict(learning_rate=1.0, min_samples_leaf=2)
    given = dict(method="grid", space={"max_leaves": [4]}, cv=3, refit=False)
    cpu, gpu = (tune(HBoost(device=device, **params), X, y, **given) for device in ("cpu", "cuda"))
    assert 0 in gpu.trials_[0]["rounds"]
    assert gpu.trials_[0]["score"] == cpu.trials_[0]["score"]


def test_forecasts_do_not_need_the_package(data, monkeypatch, tmp_path):
    X, y = data
    pretend(monkeypatch, fit=_core.fit, prepare=_core.prepare)
    model = HBoost(device="cuda", **SMALL).fit(X, y)
    model.save(tmp_path / "m.json")
    monkeypatch.setitem(sys.modules, "hboost_cuda", None)
    copy = HBoost.load(tmp_path / "m.json")
    assert copy.device == "cuda"
    np.testing.assert_array_equal(copy.predict(X), HBoost(**SMALL).fit(X, y).predict(X))
    np.testing.assert_array_equal(copy.predict(X), model.predict(X))


def test_older_models_load_on_the_cpu(data):
    X, y = data
    model = HBoost(**SMALL).fit(X, y)
    state = model._state()
    del state["device"]
    old = HBoost._from_state(state)
    assert old.device == "cpu"
    np.testing.assert_array_equal(old.predict(X), model.predict(X))
