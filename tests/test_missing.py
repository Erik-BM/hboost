import json

import numpy as np
import pytest
from hboost import Ensembler, HBoost, HBoostClassifier, HBoostExceedance, Thief, make_windows
from hboost._windows import compact, without

PEAK = [0] * 8 + [1] * 12 + [0] * 4


def series(hole, days=80, seed=0):
    """Overlapping windows of a price, a load and a known load, with ``hole`` where values are missing."""
    rng = np.random.default_rng(seed)
    hours = 24 * days
    load = 50 + 10 * np.sin(2 * np.pi * np.arange(hours) / 24) + rng.normal(0, 3, hours)
    price = load + rng.normal(0, 1, hours)
    table = np.column_stack([price, load]).astype(np.float32)
    known = np.column_stack([load, rng.integers(0, 5, hours)]).astype(np.float32)
    table[rng.uniform(size=table.shape) < 0.003] = hole
    known[rng.uniform(size=known.shape) < 0.003] = hole
    return make_windows(table, 48, 24, stride=12, targets=[0], future=known)


def small(kind=HBoost, *args, **params):
    return kind(*args, **dict(strategy="step", n_estimators=5, learning_rate=0.3, max_leaves=6) | params)


MODELS = {
    "plain": lambda **p: small(**p),
    "last": lambda **p: small(baseline="last", **p),
    "normalized": lambda **p: small(normalize="mean", normalize_future={0: 1}, **p),
    "transformed": lambda **p: small(transform=(np.arcsinh, np.sinh), **p),
    "categorical": lambda **p: small(categorical_future=[1], **p),
    "classes": lambda **p: small(HBoostClassifier, **p),
    "exceedance": lambda **p: small(HBoostExceedance, [45, 55], **p),
    "thief": lambda **p: Thief(small(**p), PEAK),
    "ensembler": lambda **p: Ensembler(small(normalize_future={0: 1, 1: 0}, **p), PEAK),
}


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("hole", [-99999, np.inf, -np.inf])
def test_codes_for_missing_and_infinities_count_as_missing(name, hole):
    def run(w):
        y = w.y
        if name == "classes":
            y = np.where(np.isfinite(y) & (y != -99999), np.round(y / 20), y)
        held_out = (w.X[100:], y[100:], w.X_future[100:])
        model = MODELS[name]().fit(w.X[:100], y[:100], X_future=w.X_future[:100], eval_set=held_out)
        return model.predict(w.X, X_future=w.X_future)

    got, want = run(series(hole)), run(series(np.nan))
    assert not np.isnan(want.astype(float)).any()
    np.testing.assert_array_equal(got, want)


def test_the_code_can_be_changed_and_turned_off():
    w = series(-1)
    want = small().fit(series(np.nan).X, series(np.nan).y).predict(series(np.nan).X)
    np.testing.assert_array_equal(small(missing=-1).fit(w.X, w.y).predict(w.X), want)
    X, y = np.zeros((100, 1)), np.full(100, -99999.0)
    assert small(strategy="trajectory", missing=None).fit(X, y).predict(X)[0] == -99999
    with pytest.raises(ValueError, match="every target is missing"):
        small(strategy="trajectory").fit(X, y)
    with pytest.raises(ValueError, match="missing must be"):
        small(missing="nan").fit(w.X, w.y)


def test_labels_are_not_mistaken_for_the_code():
    # Classes are numbered inside, and their numbers may equal the code.
    X = np.repeat(np.arange(3.0), 50)[:, None]
    model = small(HBoostClassifier, strategy="trajectory", missing=1).fit(X * 10, X[:, 0] * 10)
    np.testing.assert_array_equal(model.predict(X * 10), X[:, 0] * 10)


def test_intervals_are_not_mistaken_for_the_code():
    X = np.repeat([0.0, 1.0], 100)[:, None]
    y = np.where(np.arange(200) % 2, -2.0, 4.0)  # In the intervals numbered -1 and 1.
    fit = lambda missing: small(HBoostExceedance, [-3, 3], strategy="trajectory", missing=missing).fit(X, y)  # noqa: E731
    want = fit(None).predict(X, conditional=True)
    for missing in (-1, 1, 2):
        np.testing.assert_array_equal(fit(missing).predict(X, conditional=True), want)
        np.testing.assert_array_equal(fit(missing).predict(X), fit(None).predict(X))


def test_the_data_of_the_caller_stays_as_it_is_and_windows_stay_shared():
    w = series(-99999)
    before = [np.array(a) for a in (w.X, w.y, w.X_future)]
    small().fit(w.X, w.y, X_future=w.X_future).predict(w.X, X_future=w.X_future)
    for a, b in zip((w.X, w.y, w.X_future), before):
        np.testing.assert_array_equal(a, b)
    assert without(w.X, -99999.0).strides == w.X.strides
    assert compact(without(w.X, -99999.0))[4] == 12
    clean = series(np.nan).X
    assert without(clean, -99999.0) is clean


def test_a_model_saved_before_there_were_codes_still_loads(tmp_path):
    w = series(np.nan)
    model = small().fit(w.X, w.y)
    model.save(tmp_path / "model.json")
    state = json.loads((tmp_path / "model.json").read_text())
    core = json.loads(state["_model"])
    del state["missing"], state["balance_targets"], core["sizes"], core["params"]["balance"]
    state["_model"] = json.dumps(core)
    (tmp_path / "old.json").write_text(json.dumps(state))
    old = HBoost.load(tmp_path / "old.json")
    np.testing.assert_array_equal(old.predict(w.X), model.predict(w.X))
    assert old.get_params() == model.get_params() | {"missing": None, "balance_targets": False}
