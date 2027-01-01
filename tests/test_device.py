"""Choosing where to train, on machines without a GPU too."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from hboost import Ensembler, HBoost, HBoostClassifier, Thief, _core, _device, tune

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


def recording(monkeypatch):
    """Install a pretended hboost-cuda that trains on the CPU and records the GPUs of every call of ``fit``."""
    calls = []

    def fit(*args):
        calls.append(args[4] if len(args) > 4 else None)
        return _core.fit(*args[:4])

    pretend(monkeypatch, fit=fit, prepare=_core.prepare)
    return calls


def test_an_unknown_device_is_refused(data):
    for device in ("gpu", "cuda:", "cuda:x", "cuda:0,0", "cuda:-1", "cuda:64", "cuda:0,", None):
        with pytest.raises(ValueError, match="device"):
            HBoost(device=device, **SMALL).fit(*data)


@pytest.mark.parametrize(
    "device, gpus",
    [
        ("cpu", None),
        ("cuda", None),
        ("cuda:all", []),
        ("cuda:0", [0]),
        ("cuda:1", [1]),
        ("cuda:0,1", [0, 1]),
        ("cuda:3,0,2", [0, 2, 3]),
        ("cuda:63", [63]),
    ],
)
def test_a_device_names_its_gpus_in_order(device, gpus):
    assert _device.gpus(device) == gpus


@pytest.mark.parametrize(
    "device",
    [
        "gpu",
        "CUDA:0",
        "cpu:0",
        "cuda:",
        "cuda:x",
        "cuda:-1",
        "cuda:64",
        "cuda:0,64",
        "cuda:0,0",
        "cuda:1,0,1",
        "cuda:1,01",
        "cuda:0,",
        "cuda:,0",
        "cuda:0,,1",
        "cuda:0, 1",
        "cuda:0\n",
        "cuda:all,0",
        "cuda:\u0661",  # A digit, but not one of ASCII.
        None,
        0,
    ],
)
def test_other_ways_to_name_gpus_are_refused(device):
    message = 'device must be "cpu", "cuda", "cuda:all" or GPUs such as "cuda:0,1", got '
    with pytest.raises(ValueError, match=message):
        _device.gpus(device)


def test_the_device_is_checked_before_the_data_is_read(monkeypatch):
    recording(monkeypatch)
    for device in ("cuda:0,0", "cuda:64"):
        with pytest.raises(ValueError, match="device"):
            HBoost(device=device, **SMALL).fit("not data", None)


@pytest.mark.parametrize(
    "device, gpus",
    [("cuda", None), ("cuda:1", [1]), ("cuda:1,0", [0, 1]), ("cuda:all", [])],
)
def test_training_gets_the_gpus_of_the_device(data, monkeypatch, device, gpus):
    calls = recording(monkeypatch)
    HBoost(device=device, **SMALL).fit(*data)
    assert calls == [gpus]


def test_a_missing_package_is_named_for_chosen_gpus(data, monkeypatch):
    monkeypatch.setitem(sys.modules, "hboost_cuda", None)
    for device in ("cuda:1", "cuda:0,1", "cuda:all"):
        with pytest.raises(ImportError, match=r"hboost\[cuda\]"):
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


def test_every_model_passes_the_chosen_gpus_on(data, monkeypatch):
    X, y = data
    calls = recording(monkeypatch)
    HBoost(device="cuda:0,1", **SMALL).fit(X, y, budget=0.2)
    assert calls == [[0, 1]] * 2  # The trial, and training itself.
    calls.clear()
    HBoostClassifier(device="cuda:0,1", classes=(0, 1), **SMALL).fit(X, (y > 1).astype(int))
    assert calls == [[0, 1]]
    one = HBoost(device="cuda:0,1", **SMALL)
    for model in (Thief(one, list("aabb"), period=4), Ensembler(one, list("aabb"), period=4)):
        calls.clear()
        model.fit(X, y)
        assert len(calls) > 1
        assert all(gpus == [0, 1] for gpus in calls)


def test_tuning_passes_the_chosen_gpus_on(data, monkeypatch):
    pytest.importorskip("sklearn")
    calls = recording(monkeypatch)
    model = HBoost(device="cuda:0,1", **SMALL)
    result = tune(model, *data, method="grid", space={"max_leaves": [4, 8]}, cv=2)
    assert len(calls) > 4  # Two trials on two splits, and the refit.
    assert all(gpus == [0, 1] for gpus in calls)
    assert result.best_model_.device == "cuda:0,1"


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


@pytest.mark.parametrize("device", ["cuda:1", "cuda:0,1", "cuda:all"])
@pytest.mark.parametrize("kind", [HBoost, HBoostClassifier, Thief, Ensembler])
def test_a_saved_model_keeps_its_gpus_and_forecasts_without_them(data, monkeypatch, tmp_path, device, kind):
    X, y = data
    recording(monkeypatch)
    if kind is HBoostClassifier:
        y = (y > 1).astype(int)
        model = kind(device=device, classes=(0, 1), **SMALL)
    elif kind is HBoost:
        model = kind(device=device, **SMALL)
    else:
        model = kind(HBoost(device=device, **SMALL), list("aabb"), period=4)
    model.fit(X, y)
    model.save(tmp_path / "m.json")
    monkeypatch.setitem(sys.modules, "hboost_cuda", None)
    copy = kind.load(tmp_path / "m.json")
    assert (copy.model if kind in (Thief, Ensembler) else copy).device == device
    np.testing.assert_array_equal(copy.predict(X), model.predict(X))


def test_older_models_load_on_the_cpu(data):
    X, y = data
    model = HBoost(**SMALL).fit(X, y)
    state = model._state()
    del state["device"]
    old = HBoost._from_state(state)
    assert old.device == "cpu"
    np.testing.assert_array_equal(old.predict(X), model.predict(X))
