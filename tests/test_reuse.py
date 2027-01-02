"""Training several times from data that the core prepared once."""

import json
import pickle
import weakref
from importlib.util import find_spec

import numpy as np
import pytest
from hboost import HBoost, HBoostClassifier, HBoostExceedance, _core, tune
from hboost._model import _FREE, _key, _Reuse

HORIZON = 4
FOLD = [(np.arange(150), np.arange(160, 200))]
FREE_SPACE = {"learning_rate": [0.05, 0.2], "max_leaves": [4, 8]}

needs_sklearn = pytest.mark.skipif(find_spec("sklearn") is None, reason="the default split needs scikit-learn")


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 12, 2)).astype(np.float32)
    return X, X[:, -4:, 0] * 2 + rng.normal(size=(200, 4))


def recorded(monkeypatch):
    """The arguments of every preparation that follows."""
    calls = []
    real = _core.prepare

    def prepare(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(_core, "prepare", prepare)
    return calls


def test_a_budget_prepares_once(data, monkeypatch):
    calls = recorded(monkeypatch)
    HBoost(max_leaves=4).fit(*data, budget=0.2)
    assert len(calls) == 1


def test_one_preparation_serves_fits_with_other_trees(data, monkeypatch):
    calls = recorded(monkeypatch)
    HBoost(n_estimators=3, early_stopping_rounds=0).fit(*data)
    params, *rest, n_jobs = calls[0]
    prepared = _core.prepare(params, *rest, n_jobs)
    for leaves in (4, 8):
        changed = json.dumps(json.loads(params) | {"max_leaves": leaves})
        shared = _core.fit(changed, prepared, 0, lambda *_: True)
        own = _core.fit(changed, _core.prepare(changed, *rest, n_jobs), 0, lambda *_: True)
        assert shared.to_json() == own.to_json()
    with pytest.raises(ValueError, match="max_bins"):
        _core.fit(json.dumps(json.loads(params) | {"max_bins": 16}), prepared, 0, lambda *_: True)


def small(**params):
    return HBoost(**{"n_estimators": 10, "max_leaves": 4, "learning_rate": 0.2} | params)


def searched(model, X, y, reuse, **kwargs):
    given = {"method": "grid", "space": FREE_SPACE, "cv": 2, "refit": False} | kwargs
    return [t["fold_scores"] for t in tune(model, X, y, reuse=reuse, **given).trials_]


def windows(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12, 3)).astype(np.float32)
    X[:, :, 2] = rng.integers(0, 4, size=(n, 12))
    return X, X[:, -HORIZON:, 0] * 2 + X[:, -1:, 2] + rng.normal(size=(n, HORIZON))


def signs(y):
    return np.sign(np.round(y / 2))


@pytest.mark.parametrize(
    "model",
    [
        small(),
        small(strategy="step", neighbors=1),
        small(strategy="causal"),
        small(strategy="recursive"),
        small(normalize="mean"),
        small(strategy="recursive", normalize="mean"),
        small(categorical=[2], monotone={0: 1}),
        small(transform=(np.arcsinh, np.sinh)),
    ],
    ids=repr,
)
@needs_sklearn
def test_reuse_does_not_change_the_scores(model):
    X, y = windows()
    assert searched(model, X, y, True) == searched(model, X, y, False)


@pytest.mark.parametrize(
    "model, labels",
    [
        (HBoostClassifier(n_estimators=10, max_leaves=4, class_weight="balanced"), signs),
        (HBoostExceedance([-1.0, 1.0], n_estimators=10, max_leaves=4), np.asarray),
    ],
    ids=["classifier", "exceedance"],
)
@needs_sklearn
def test_reuse_does_not_change_the_scores_of_classes(model, labels):
    X, y = windows()
    assert searched(model, X, labels(y), True) == searched(model, X, labels(y), False)


@needs_sklearn
def test_reuse_does_not_change_the_scores_when_preparation_is_searched():
    X, y = windows()
    space = {"max_bins": [16, 64], "seed": [0, 1], "linear_leaves": [False, True]}
    assert searched(small(), X, y, True, space=space) == searched(small(), X, y, False, space=space)


@needs_sklearn
def test_reuse_works_with_screening(monkeypatch):
    X, y = windows(600)
    kwargs = {"cv": 2, "screen": 0.2, "finalists": 2}
    want = searched(small(), X, y, False, **kwargs)
    calls = recorded(monkeypatch)
    assert searched(small(), X, y, True, **kwargs) == want
    assert len(calls) == 4  # Two splits, screened and in full.


@pytest.mark.parametrize("reuse, prepared", [(True, 2), (False, 8)])
@needs_sklearn
def test_preparation_runs_once_per_split_when_only_free_parameters_change(monkeypatch, reuse, prepared):
    calls = recorded(monkeypatch)
    searched(small(), *windows(), reuse)
    assert len(calls) == prepared


@needs_sklearn
def test_tune_keeps_nothing_by_default(monkeypatch):
    calls = recorded(monkeypatch)
    result = tune(small(), *windows(), method="grid", space=FREE_SPACE, cv=2, refit=False)
    assert len(calls) == 2 * len(result.trials_)


@pytest.mark.parametrize("reuse", [1, 0, None, "yes"])
def test_reuse_must_be_true_or_false(reuse):
    with pytest.raises(ValueError, match="reuse"):
        tune(small(), *windows(), n_trials=1, method="random", reuse=reuse)


def test_every_parameter_that_is_not_free_changes_the_key():
    other = {
        "objective": "l1",
        "quantiles": [0.5],
        "huber_delta": 2.0,
        "bid_smoothing": 0.2,
        "strategy": "step",
        "max_bins": 32,
        "subsample_block": 3,
        "lags": [0],
        "rolling_windows": (3,),
        "rolling_stats": ("min",),
        "seasonal_lags": (4,),
        "neighbors": 1,
        "extrapolate": True,
        "linear_leaves": False,
        "monotone": [1],
        "monotone_future": [1],
        "baseline": "last",
        "boost_from": "mean",
        "transform": (np.arcsinh, np.sinh),
        "normalize": "mean",
        "normalize_future": {0: 0},
        "categorical": [0],
        "categorical_future": [0],
        "fourier_dim": 4,
        "missing": None,
        "target_features": [1],
        "balance_targets": True,
        "target_order": "ascending",
        "chain_targets": False,
        "nonnegative_gaps": True,
        "early_stopping_rounds": 5,
        "eval_metric": "mae",
        "validation_fraction": 0.2,
        "seed": 1,
        "device": "cuda",
    }
    assert other.keys() == HBoost._defaults().keys() - _FREE
    for name, value in other.items():
        assert _key(HBoost(**{name: value})) != _key(HBoost()), name
    for name in _FREE:
        assert _key(HBoost(**{name: 3})) == _key(HBoost()), name


def test_the_key_compares_whole_arrays_and_not_how_they_print():
    long = np.zeros(2000, int)
    changed = long.copy()
    changed[1000] = 1
    assert _key(HBoost(monotone=long)) != _key(HBoost(monotone=changed))


def attributes(model):
    names = "n_train_ n_validation_ n_rounds_ n_trees_ evals_result_ _start_loss _kept_loss _sizes".split()
    state = {name: getattr(model, name) for name in names}
    return state | {k: model.__getstate__()[k] for k in ("_scaler", "_encoders", "_model")}


@pytest.mark.parametrize(
    "params, held_out",
    [
        ({"normalize": "mean", "categorical": [2], "early_stopping_rounds": 3}, False),
        ({"categorical": [2], "monotone": {0: 1}}, True),
        ({"strategy": "recursive", "early_stopping_rounds": 3}, True),
    ],
)
def test_a_reused_fit_sets_what_a_fit_of_its_own_sets(params, held_out, monkeypatch):
    X, y = windows()
    kwargs = {"eval_set": (X[150:], y[150:])} if held_out else {}
    shared = small(**params)
    shared._reuse = _Reuse()
    shared.fit(X, y, **kwargs)
    calls = recorded(monkeypatch)
    shared.set_params(max_leaves=8).fit(X, y, **kwargs)
    assert not calls
    assert attributes(shared) == attributes(small(**params).set_params(max_leaves=8).fit(X, y, **kwargs))


def test_early_stopping_turned_on_holds_windows_out():
    model = small()
    model._reuse = _Reuse()
    model.fit(*windows())
    assert model.n_validation_ == 0
    model.set_params(early_stopping_rounds=3).fit(*windows())
    assert model.n_validation_ == 20


@needs_sklearn
def test_what_is_kept_is_not_part_of_the_model():
    model = small()
    model._reuse = _Reuse()
    model.fit(*windows())
    assert "_reuse" not in model.get_params() and "_reuse" not in model.__getstate__()
    assert pickle.loads(pickle.dumps(model))._reuse is None
    assert tune(small(), *windows(), method="grid", space=FREE_SPACE, cv=2, reuse=True).best_model_._reuse is None


def kept(monkeypatch):
    """What is still alive of all that was prepared, when each preparation starts."""
    made, alive = [], []
    real_prepare, real_inputs = _core.prepare, HBoost._prepare_inputs

    def prepare(*args):
        alive.append(sum(ref() is not None for ref in made))
        return real_prepare(*args)

    def inputs(*args):
        out = real_inputs(*args)
        made.append(weakref.ref(out))
        return out

    monkeypatch.setattr(_core, "prepare", prepare)
    monkeypatch.setattr(HBoost, "_prepare_inputs", inputs)
    return made, alive


def test_a_split_keeps_one_preparation_and_none_after_screening_or_tune(monkeypatch):
    made, alive = kept(monkeypatch)
    space = {"max_bins": [16, 32, 64]}
    tune(small(), *windows(600), method="grid", space=space, cv=FOLD, screen=0.2, finalists=2, reuse=True)
    assert len(alive) > 4 and not any(alive)
    assert not any(ref() is not None for ref in made)


@needs_sklearn
def test_tune_keeps_nothing_after_it_raises(monkeypatch):
    made, _ = kept(monkeypatch)
    seen = []

    def fails(y, forecast):
        seen.append(None)
        if len(seen) > 2:
            raise KeyError("boom")
        return 1.0

    with pytest.raises(KeyError):
        searched(small(), *windows(), True, scoring=fails)
    assert made and not any(ref() is not None for ref in made)
