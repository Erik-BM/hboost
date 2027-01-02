"""Saved and pickled models are the same as before. How older files load is tested with what they lack."""

import pickle

import numpy as np
import pytest
from hboost import Ensembler, HBoost, HBoostClassifier, HBoostExceedance, Thief

PEAK = [0] * 8 + [1] * 12 + [0] * 4
KEY = np.arange(3)  # Its entries are NumPy integers, which JSON does not take as keys.


def data(n=160):
    """Two targets of very different sizes, whose past comes first; the last inputs are categories."""
    rng = np.random.default_rng(0)
    X = np.dstack([rng.normal(size=(n, 48, 2)) * [1, 100], np.repeat(rng.integers(0, 4, (n, 1)), 48, axis=1)])
    F = np.dstack([rng.normal(size=(n, 24)), np.repeat(rng.integers(0, 4, (n, 1)), 24, axis=1)])
    y = np.dstack([X[:, :24, 0] + F[:, :, 0], X[:, 24:, 1] + 50 * F[:, :, 1]])
    return X.astype(np.float32), y.astype(np.float32), F.astype(np.float32)


def small(kind=HBoost, *args, **params):
    return kind(*args, **dict(n_estimators=6, learning_rate=0.3, max_leaves=4) | params)


def same(y):
    return y


def first(y):
    return y[:, :, 0]


def names(labels):
    return lambda y: np.array(labels)[np.digitize(y[:, :, 0], [-1, 1]) % len(labels)]


CODES = dict(categorical=(2,), categorical_future={KEY[1]: "onehot"})
CUSTOM = dict(categorical={KEY[2]: np.negative})
MODELS = {
    "one target": (small(baseline=("seasonal", 24)), first),
    "two sizes": (small(), same),
    "neighbors": (small(strategy="step", neighbors=(2, 1), seasonal_lags=(24,), extrapolate=True), same),
    "causal": (small(strategy="causal", monotone_future={KEY[0]: 1}, n_estimators=2), same),
    "recursive": (small(strategy="recursive", normalize="mean", lags=(0, 23)), same),
    "ordered": (small(strategy="step", target_order="descending", neighbors=1), same),
    "quantiles": (small(objective="quantile", quantiles=(0.1, 0.9), normalize="median"), same),
    "bids": (small(objective="bid", bid_smoothing=0.2), same),
    "scaled": (small(normalize="mean", normalize_future={KEY[0]: KEY[1]}), first),
    "start": (small(boost_from=2.5, line_trim=0.1, missing=-1.0), first),
    "categories": (small(**CODES), same),
    "own encoding": (small(**CUSTOM), same),
    "held out": (small(early_stopping_rounds=2), same),
    "watched": (small(early_stopping_rounds=2, eval_metric="mae", normalize="mean"), same),
    "stopped per output": (small(early_stopping_rounds=2, early_stopping_per_output=True), same),
    "rounds per output": (small(rounds_per_output=([2], [3])), same),
    "words": (small(HBoostClassifier, class_weight={"up": 2.0}), names(["down", "flat", "up"])),
    "numbers": (small(HBoostClassifier, class_weight={KEY[2]: 2.0}), names([0, 1, 2])),
    "yes or no": (small(HBoostClassifier, normalize="mean", boost_from="minority"), names([False, True])),
    "thresholds": (small(HBoostExceedance, (-1, 1), boost_from="majority"), first),
    "thief": (Thief(small(normalize="mean"), PEAK, levels={"steps": {"n_estimators": 3}}), same),
    "thief of categories": (Thief(small(**CODES), PEAK), same),
    "thief with own encoding": (Thief(small(**CUSTOM), PEAK), same),
    "ensembler": (Ensembler(small(normalize_future={KEY[0]: KEY[0], KEY[1]: KEY[1]}), PEAK), same),
    "ensembler of categories": (Ensembler(small(**CODES), PEAK), first),
    "ensembler with own encoding": (Ensembler(small(**CUSTOM), PEAK), first),
}


def forecasts(model, *inputs):
    X, F = (*inputs, None)[:2]
    ways = [model.predict] + ([model.predict_proba] if hasattr(model, "predict_proba") else [])
    return [way(X) if F is None else way(X, X_future=F) for way in ways]


def assert_same(copy, model, *inputs):
    for got, want in zip(forecasts(copy, *inputs), forecasts(model, *inputs), strict=True):
        np.testing.assert_array_equal(got, want)
    learnt = [name for name in vars(model) if name.endswith("_") and name != "models_"]
    assert type(copy) is type(model)
    for name in learnt:
        np.testing.assert_equal(getattr(copy, name), getattr(model, name))
    if isinstance(model, HBoost):
        np.testing.assert_array_equal(copy.feature_importances_, model.feature_importances_)


def copies(model, path):
    model.save(path)
    return type(model).load(path), pickle.loads(pickle.dumps(model))


@pytest.mark.parametrize("name", MODELS)
def test_saved_and_pickled_models_are_the_same_and_can_train_again(name, tmp_path):
    model, target = MODELS[name]
    X, y, F = data()
    model.fit(X, target(y), X_future=F)
    for copy in copies(model, tmp_path / "model.json"):
        assert_same(copy, model, X, F)
        if "own encoding" in name:
            continue  # A file does not hold the function.
        if isinstance(model, HBoost):
            assert copy.get_params() == model.get_params()
        assert_same(copy.fit(X, target(y), X_future=F), model, X, F)


def test_a_saved_table_model_keeps_its_budget(tmp_path):
    X, y, _ = data()
    model = small().fit(X[:, 0], y[:, 0], budget=0.2)
    assert model.budget_params_
    for copy in copies(model, tmp_path / "model.json"):
        assert_same(copy, model, X[:, 0])


def test_a_file_is_only_loaded_by_the_class_that_saved_it(tmp_path):
    X, y, F = data(40)
    models = [
        small(),
        small(HBoostClassifier),
        small(HBoostExceedance, [1]),
        Thief(small(), PEAK),
        Ensembler(small(), PEAK),
    ]
    for model in models:
        labels = isinstance(model, HBoostClassifier)
        model.fit(X, np.sign(y) if labels else y, X_future=F).save(tmp_path / "model.json")
        for other in map(type, models):
            if other is type(model):
                other.load(tmp_path / "model.json")
                continue
            with pytest.raises(ValueError, match=f"with {type(model).__name__}.load"):
                other.load(tmp_path / "model.json")
