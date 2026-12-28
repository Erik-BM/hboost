import numpy as np
import pytest
from hboost import HBoost, HBoostClassifier, HBoostExceedance, make_windows

SMALL = dict(n_estimators=25, learning_rate=0.2, max_leaves=8)
STRATEGIES = ["trajectory", "step", "causal"]


def windows(level=0.0, holes=True, stride=12):
    """Two targets with a daily cycle, the second above the first, and a known input that moves both."""
    rng = np.random.default_rng(0)
    t = np.arange(12 * 200)
    ahead = np.column_stack([rng.normal(size=len(t)), rng.integers(0, 3, len(t))])
    low = level + np.sin(t * 2 * np.pi / 12) + ahead[:, 0] + 0.3 * rng.normal(size=len(t))
    past = np.column_stack([low, low + np.abs(ahead[:, 0]) + 0.1, rng.integers(0, 4, len(t))])
    if holes:
        past[rng.random(len(t)) < 0.02, 0] = np.nan
    return make_windows(past, 24, 12, stride=stride, targets=[0, 1], future=ahead)


def total(e):
    return e.base + e.values.sum(axis=-1)


def softmax(scores):
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    "params",
    [
        {},
        dict(linear_leaves=False),
        dict(linear_leaves=False, extrapolate=True),
        dict(line_trim=0.1, extrapolate=True),
        dict(objective="quantile", quantiles=[0.4, 0.5, 0.6]),
        dict(target_order="ascending"),
        dict(target_order="ascending", chain_targets=False),
        dict(target_order="descending", balance_targets=False, objective="l1"),
        dict(target_order="ascending", nonnegative_gaps=True),
        dict(normalize="mean", rolling_windows=[6]),
        dict(normalize="median", objective="quantile", quantiles=[0.4, 0.6], target_order="ascending"),
        dict(baseline=("seasonal", 12)),
        dict(categorical=[2], categorical_future={1: "onehot"}),
        dict(monotone_future={0: 1}, subsample=0.7, bagging_temperature=1.0, colsample=0.5),
        dict(grow_policy="symmetric", boost_from="median", n_jobs=1),
    ],
    ids=lambda p: "-".join(p) or "default",
)
def test_contributions_add_up_to_the_forecast(strategy, params):
    w = windows()
    if strategy == "step":
        params = dict(seasonal_lags=[12]) | params
    model = HBoost(strategy=strategy, **SMALL | params).fit(w.X, w.y, X_future=w.X_future)
    forecast = model.predict(w.X[:40], X_future=w.X_future[:40])
    parts = [model.explain(w.X[:40], X_future=w.X_future[:40], by=by) for by in ("feature", "lag")]
    for e in parts:
        assert e.base.shape == forecast.shape
        assert e.values.shape == (*forecast.shape, len(e.inputs))
        np.testing.assert_allclose(total(e), forecast, atol=2e-5)
    feature, lag = parts
    for i, item in enumerate(feature.inputs):  # Each is the sum of its lags.
        own = [
            j
            for j, other in enumerate(lag.inputs)
            if other.get("feature") == item.get("feature")
            and (other["kind"].startswith("future") == (item["kind"] == "future"))
            and ("feature" in item or other["kind"] == item["kind"])
        ]
        np.testing.assert_allclose(lag.values[..., own].sum(axis=-1), feature.values[..., i], atol=2e-5)


def test_forecasts_of_nearby_steps_are_an_input_of_their_own():
    w = windows()
    model = HBoost(strategy="step", neighbors=2, **SMALL).fit(w.X, w.y, X_future=w.X_future)
    e = model.explain(w.X, X_future=w.X_future)
    assert {"kind": "forecast"} in e.inputs
    assert np.abs(e.values[..., e.inputs.index({"kind": "forecast"})]).max() > 0
    np.testing.assert_allclose(total(e), model.predict(w.X, X_future=w.X_future), atol=2e-5)


def test_a_transform_adds_up_before_it_is_undone():
    w = windows(level=20)
    model = HBoost(transform=(np.log, np.exp), normalize="mean", **SMALL).fit(w.X, w.y, X_future=w.X_future)
    e = model.explain(w.X, X_future=w.X_future)
    np.testing.assert_allclose(np.exp(total(e)), model.predict(w.X, X_future=w.X_future), rtol=1e-5)


def test_an_init_score_is_part_of_the_base():
    w = windows()
    init = np.random.default_rng(1).normal(size=w.y.shape)
    model = HBoost(**SMALL).fit(w.X, w.y, X_future=w.X_future, init_score=init)
    e = model.explain(w.X, X_future=w.X_future, init_score=init)
    np.testing.assert_allclose(total(e), model.predict(w.X, X_future=w.X_future, init_score=init), atol=2e-5)
    assert np.ptp(e.base - init, axis=0).max() < 1e-5
    with pytest.raises(ValueError, match="starting values"):
        model.explain(w.X, X_future=w.X_future)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_classes_add_up_to_scores(strategy):
    w = windows(holes=False)
    models = [
        (HBoostClassifier(strategy=strategy, normalize="mean", **SMALL), np.sign(np.round(w.y))),
        (HBoostExceedance([-1, 1], strategy=strategy, **SMALL), w.y),
    ]
    for model, y in models:
        model.fit(w.X, y, X_future=w.X_future)
        e = model.explain(w.X, X_future=w.X_future)
        p = model.predict_proba(w.X, X_future=w.X_future)
        np.testing.assert_allclose(softmax(total(e)), p, atol=1e-5)


def test_gaps_only_hold_what_was_cut_off():
    # Trees move the second target up and down, and it may not fall below the first.
    w = windows()
    y = np.sort(np.concatenate([w.y[:, :, :1], w.y[:, :, :1] + np.maximum(w.X_future[:, :, :1], 0)], axis=2), axis=2)
    params = dict(target_order="ascending", strategy="step", **SMALL)
    free = HBoost(**params).fit(w.X, y, X_future=w.X_future)
    kept = HBoost(nonnegative_gaps=True, **params).fit(w.X, y, X_future=w.X_future)
    e = kept.explain(w.X, X_future=w.X_future)
    gap = e.values[..., -1]
    assert e.inputs[-1] == {"kind": "gap"}
    assert np.abs(gap[:, :, 0]).max() < 1e-5  # Nothing holds the first target back.
    assert np.abs(gap[:, :, 1]).max() > 1e-3
    assert {"kind": "gap"} not in free.explain(w.X, X_future=w.X_future).inputs

    # Far apart, targets never meet, and the constraint must not change any contribution.
    y[:, :, 1] += 100
    free = HBoost(**params).fit(w.X, y, X_future=w.X_future).explain(w.X, X_future=w.X_future)
    kept = HBoost(nonnegative_gaps=True, **params).fit(w.X, y, X_future=w.X_future).explain(w.X, X_future=w.X_future)
    assert np.abs(kept.values[..., -1]).max() < 1e-4
    np.testing.assert_allclose(kept.values[..., :-1], free.values, atol=1e-5)


def test_an_unused_input_contributes_nothing():
    w = windows(holes=False)
    X = np.concatenate([w.X, np.ones((*w.X.shape[:2], 1))], axis=2)
    e = HBoost(**SMALL).fit(X, w.y, X_future=w.X_future).explain(X, X_future=w.X_future)
    assert e.inputs[3] == {"kind": "past", "feature": 3}
    assert (e.values[..., 3] == 0).all()
    assert [i["kind"] for i in e.inputs] == ["past"] * 4 + ["future"] * 2


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_importance_tells_the_steps_apart(strategy):
    rng = np.random.default_rng(0)
    X, F = rng.normal(size=(600, 6, 1)), rng.normal(size=(600, 8, 1))
    late = np.arange(8) >= 4
    y = np.where(late, 2 * F[:, :, 0], X[:, -1:, 0]) + 0.05 * rng.normal(size=(600, 8))
    model = HBoost(strategy=strategy, n_estimators=80, learning_rate=0.1, max_leaves=16).fit(X, y, X_future=F)
    share = model.explain(X, X_future=F).importance()
    assert share.shape[0] == 8
    past, future = share[:, 0], share[:, 1]
    assert (future[late] > 3 * past[late]).all()
    assert (past[~late] > 3 * future[~late]).all()


def test_the_effect_of_an_input_has_its_sign_and_size():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 2))
    model = HBoost(n_estimators=200, learning_rate=0.1).fit(X, 3 * X[:, 0] - X[:, 1])
    e = model.explain(X)
    assert e.base.shape == (2000,) and e.values.shape == (2000, 2)
    # The effects of a sum of independent inputs are its terms.
    assert np.abs(e.values[:, 0] - 3 * X[:, 0]).mean() < 0.15
    assert np.abs(e.values[:, 1] + X[:, 1]).mean() < 0.15


def test_single_windows_and_other_strides_explain_the_same():
    w = windows()
    model = HBoost(strategy="step", seasonal_lags=[12], **SMALL).fit(w.X, w.y, X_future=w.X_future)
    whole = model.explain(w.X, X_future=w.X_future)
    one = model.explain(w.X[5:6].copy(), X_future=w.X_future[5:6].copy())
    np.testing.assert_allclose(one.values, whole.values[5:6], atol=1e-6)
    dense = windows(stride=1)
    e = model.explain(dense.X[:61], X_future=dense.X_future[:61])
    np.testing.assert_allclose(e.values[::12], whole.values[:6], atol=1e-6)


def test_targets_far_from_zero_still_add_up():
    w = windows(level=1e5)
    model = HBoost(**SMALL).fit(w.X, w.y, X_future=w.X_future)
    e = model.explain(w.X, X_future=w.X_future)
    np.testing.assert_allclose(total(e), model.predict(w.X, X_future=w.X_future), rtol=1e-6)


def test_a_model_without_splits_has_only_a_base():
    w = windows(holes=False)
    model = HBoost(**SMALL).fit(w.X, np.ones_like(w.y), X_future=w.X_future)
    for by, n in (("feature", 5), ("lag", 0)):
        e = model.explain(w.X, X_future=w.X_future, by=by)
        assert e.values.shape == (*w.y.shape, n) and not e.values.any()
        np.testing.assert_allclose(e.base, 1, rtol=1e-6)


def test_lags_are_named_like_importances():
    w = windows()
    model = HBoost(strategy="step", seasonal_lags=[12], **SMALL).fit(w.X, w.y, X_future=w.X_future)
    found = model.feature_importances()
    assert model.explain(w.X, X_future=w.X_future, by="lag").inputs == [
        {k: v for k, v in item.items() if k not in ("gain", "splits")} for item in found if item["kind"] != "step"
    ]
    assert any(item["kind"] == "step" for item in found)
    with pytest.raises(ValueError, match="by must be one of"):
        model.explain(w.X, X_future=w.X_future, by="step")


def test_a_loaded_model_explains_the_same_unless_it_is_too_old(tmp_path):
    w = windows()
    model = HBoost(**SMALL).fit(w.X, w.y, X_future=w.X_future)
    model.save(tmp_path / "model.json")
    again = HBoost.load(tmp_path / "model.json")
    want, got = (m.explain(w.X, X_future=w.X_future) for m in (model, again))
    np.testing.assert_array_equal(got.values, want.values)

    text = (tmp_path / "model.json").read_text()
    (tmp_path / "old.json").write_text(text.replace('\\"weights\\":[', '\\"weights\\":[],\\"gone\\":['))
    old = HBoost.load(tmp_path / "old.json")
    np.testing.assert_array_equal(old.predict(w.X, X_future=w.X_future), model.predict(w.X, X_future=w.X_future))
    with pytest.raises(ValueError, match="train it again"):
        old.explain(w.X, X_future=w.X_future)


def test_an_unfitted_model_cannot_explain():
    with pytest.raises(ValueError, match="not fitted"):
        HBoost().explain(np.zeros((3, 4, 1)))
