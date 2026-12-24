import json
import pickle
import warnings

import numpy as np
import pytest

from horizonboost import HorizonBoost, Thief

PEAK = [0] * 8 + [1] * 12 + [0] * 4


def moving(n=500, targets=1, seed=0):
    """Windows whose level and spread differ by far more than what there is to learn: the shape of
    the target follows the shape of the past and a future input on the scale of input 1."""
    rng = np.random.default_rng(seed)
    level, spread = rng.normal(0, 100, (n, 1, 2)), np.exp(rng.normal(0, 1, (n, 1, 2)))
    shape = rng.normal(size=(n, 48, 2))
    shape = (shape - shape.mean(1, keepdims=True)) / shape.std(1, keepdims=True)
    ahead = rng.normal(size=(n, 24, 1))
    y = np.tanh(shape[:, -24:, :1]) + ahead + 0.1 * rng.normal(size=(n, 24, 1))
    y = np.concatenate([k + y for k in range(targets)], axis=2)
    F = np.concatenate([level[:, :, 1:] + spread[:, :, 1:] * ahead, np.full((n, 24, 1), 3.0)], axis=2)
    return level + spread * shape, level[:, :, :1] + spread[:, :, :1] * y, F


def small(**params):
    base = dict(strategy="step", seasonal_lags=[24], n_estimators=60, learning_rate=0.2, max_leaves=8)
    return HorizonBoost(**base | dict(normalize="mean", normalize_future={0: 1}) | params)


def mae(a, b):
    return np.abs(a - b).mean()


@pytest.mark.parametrize("by", ["mean", "median"])
def test_windows_of_any_level_and_spread_share_what_they_teach(by):
    X, y, F = moving()

    def fit(**params):
        model = small(**params).fit(X[:400], y[:400], X_future=F[:400])
        return model.predict(X[400:], X_future=F[400:])

    error = mae(fit(normalize=by), y[400:])
    assert error < 0.3 * mae(fit(normalize="none", normalize_future=None), y[400:])
    assert error < 0.5 * mae(fit(normalize=by, normalize_future=None), y[400:])


@pytest.mark.parametrize("strategy", ["step", "trajectory", "causal"])
def test_a_baseline_comes_back_in_the_original_units(strategy):
    X, _, F = moving(n=100)
    y = np.repeat(X[:, -1:], 24, axis=1)
    model = small(strategy=strategy, seasonal_lags=(), baseline="last", n_estimators=3)
    pred = model.fit(X, y, X_future=F).predict(X, X_future=F)
    np.testing.assert_allclose(pred, y, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize(
    ("params", "loss"),
    [
        (dict(objective="l2"), lambda e: e**2),
        (dict(objective="l1"), np.abs),
        (dict(objective="quantile", quantiles=[0.8]), lambda e: np.maximum(-0.8 * e, 0.2 * e)),
    ],
)
def test_the_loss_is_weighted_and_reported_in_the_original_units(params, loss):
    X, y, F = moving()
    weight = np.random.default_rng(1).uniform(0.5, 2, 500)
    model = small(n_estimators=5, **params)
    held_out = (X[400:], y[400:], F[400:], weight[400:])
    model.fit(X[:400], y[:400], X_future=F[:400], sample_weight=weight[:400], eval_set=held_out)
    for name, rows in (("train", slice(0, 400)), ("eval", slice(400, None))):
        error = model.predict(X[rows], X_future=F[rows]).reshape(-1, 24) - y[rows, :, 0]
        want = np.average(loss(error).mean(axis=1), weights=weight[rows])
        assert model.evals_result_[name][-1] == pytest.approx(want, rel=1e-3)


def test_eval_weights_choose_the_number_of_rounds_without_normalising_too():
    X, y, F = moving(n=200)
    weight = np.r_[np.ones(20), np.zeros(80)]
    model = small(normalize="none", normalize_future=None, n_estimators=3)
    model.fit(X[:100], y[:100], X_future=F[:100], eval_set=(X[100:], y[100:], F[100:], weight))
    want = ((model.predict(X[100:120], X_future=F[100:120]) - y[100:120]) ** 2).mean()
    assert model.evals_result_["eval"][-1] == pytest.approx(want, rel=1e-4)


def test_the_median_ignores_a_spike_in_the_past():
    X, y, F = moving()
    spiked = X.copy()
    spiked[:, 5, 0] += 50 * X[:, :, 0].std(axis=1)
    moved = {}
    for by in ("mean", "median"):
        model = small(normalize=by, lags=range(24)).fit(X, y, X_future=F)
        size = X[:, :, 0].std(axis=1)[:, None, None]
        moved[by] = mae(model.predict(spiked, X_future=F) / size, model.predict(X, X_future=F) / size)
    assert moved["median"] < 0.1 < 1 < moved["mean"]


def test_layouts_saving_and_pickling(tmp_path):
    X, y, F = moving(n=200, targets=2)
    for target, params, shape in [
        (y, {}, (200, 24, 2)),
        (y[:, :, 0], {}, (200, 24)),
        (y, dict(objective="quantile", quantiles=[0.1, 0.9]), (200, 24, 2, 2)),
    ]:
        model = small(n_estimators=5, **params).fit(X, target, X_future=F)
        pred = model.predict(X, X_future=F)
        assert pred.shape == shape and pred.dtype == np.float32
        model.save(tmp_path / "m.json")
        for copy in (HorizonBoost.load(tmp_path / "m.json"), pickle.loads(pickle.dumps(model))):
            np.testing.assert_array_equal(copy.predict(X, X_future=F), pred)
            np.testing.assert_array_equal(copy.fit(X, target, X_future=F).predict(X, X_future=F), pred)
    assert (np.diff(pred, axis=-1) >= 0).all()


def test_refitting_without_normalising_forgets_the_scales():
    X, y, F = moving(n=200)
    plain = dict(normalize="none", normalize_future=None)
    again = small(n_estimators=5).fit(X, y, X_future=F).set_params(**plain).fit(X, y, X_future=F)
    fresh = small(n_estimators=5, **plain).fit(X, y, X_future=F)
    np.testing.assert_array_equal(again.predict(X, X_future=F), fresh.predict(X, X_future=F))


@pytest.mark.parametrize("by", ["mean", "median"])
def test_missing_and_constant_pasts_still_give_forecasts(by):
    X, y, F = moving(n=200)
    X[::7, :10] = np.nan
    X[3], X[5], X[:, :, 1] = np.nan, 42.0, 0.1
    y[::9, 5] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = small(normalize=by, n_estimators=20).fit(X, y, X_future=F)
        pred = model.predict(X, X_future=F)
    assert np.isfinite(pred).all()
    assert np.isfinite(model.evals_result_["train"]).all()
    assert np.abs(pred[5] - 42).max() < 20


def test_the_holdout_does_not_set_the_scales():
    X, y, F = moving(n=300)
    model = small(early_stopping_rounds=5, n_estimators=20).fit(X, y, X_future=F)
    X[-model.n_validation_ :] *= 1000
    other = small(early_stopping_rounds=5, n_estimators=1).fit(X, y, X_future=F)
    assert other.n_validation_ and other._scaler == model._scaler


@pytest.mark.parametrize("strategy", ["step", "trajectory"])
def test_importances_name_the_levels(strategy):
    X, _, _ = moving(n=400)
    rng = np.random.default_rng(0)
    mean, sd = X.mean(axis=1), X.std(axis=1)
    y = mean[:, None, 0] + sd[:, None, 0] * np.sign(mean[:, None, 1]) + 0.01 * rng.normal(size=(400, 24))
    model = small(strategy=strategy, seasonal_lags=(), normalize_future=None, n_estimators=5).fit(X, y)
    top = model.feature_importances()[0]
    assert (top["kind"], top["feature"], top["stat"]) == ("level", 1, "center")
    assert all(i["kind"] not in ("future", "future_aligned") for i in model.feature_importances())


def test_future_constraints_still_hold():
    X, y, F = moving(n=300)
    model = small(monotone_future={0: 1}).fit(X, y, X_future=F)
    up = F.copy()
    up[:, :, 0] += np.random.default_rng(2).exponential(3, size=(300, 24))
    assert (model.predict(X, X_future=up) >= model.predict(X, X_future=F) - 1e-3).all()


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (dict(objective="huber"), "huber"),
        (dict(normalize="max"), "normalize must"),
        (dict(monotone={0: 1}), "monotone"),
        (dict(normalize_future={2: 0}), "normalize_future"),
        (dict(normalize_future={0: 2}), "normalize_future"),
        (dict(normalize_future={0: 1}, normalize="none"), "normalize_future"),
        (dict(target_features=[5]), "target_features"),
    ],
)
def test_settings_that_do_not_fit_are_rejected(params, message):
    X, y, F = moving(n=60)
    with pytest.raises(ValueError, match=message):
        small(**params).fit(X, y, X_future=F)


def test_inputs_that_differ_from_training_are_rejected():
    X, y, F = moving(n=60)
    model = small(n_estimators=1).fit(X, y, X_future=F)
    for bad in (
        dict(X=X[:, :, :1], X_future=F),
        dict(X=X),
        dict(X=X, X_future=F[:, :, :1]),
        dict(X=X, X_future=F[:, :5]),
    ):
        with pytest.raises(ValueError, match="X"):
            model.predict(**bad)


@pytest.mark.parametrize("future", [True, False])
def test_thief_scales_once_for_all_levels(future, tmp_path):
    X, y, F = moving(n=300)
    F = F if future else None
    model = small(normalize_future={0: 1} if future else None)
    fit = lambda m: m.fit(X, y, X_future=F).predict(X, X_future=F)  # noqa: E731
    thief = Thief(model, PEAK)
    pred, cascade, direct = fit(thief), fit(Thief(model, PEAK, direct=0)), fit(model)
    np.testing.assert_allclose(pred, (cascade + direct) / 2, rtol=1e-4, atol=1e-3)
    plain = fit(Thief(small(normalize="none", normalize_future=None), PEAK, direct=0))
    assert not future or mae(cascade, y) < 0.5 * mae(plain, y)
    thief.save(tmp_path / "thief.json")
    for copy in (Thief.load(tmp_path / "thief.json"), pickle.loads(pickle.dumps(thief))):
        np.testing.assert_array_equal(copy.predict(X, X_future=F), pred)


def test_thief_levels_stop_on_the_original_loss():
    X, y, F = moving(n=300)
    model = small(n_estimators=100, early_stopping_rounds=5)
    parts = dict(X_future=F[:200], eval_set=(X[200:], y[200:], F[200:]))
    thief = Thief(model, PEAK).fit(X[:200], y[:200], **parts)
    alone = HorizonBoost(**model.get_params()).fit(X[:200], y[:200], **parts)
    assert thief.models_["direct"].n_rounds_ == alone.n_rounds_
    with pytest.raises(ValueError, match="normalize"):
        Thief(model, PEAK, levels={"steps": {"normalize": "none"}}).fit(X, y, X_future=F)


def test_thief_files_from_before_normalising_still_load(tmp_path):
    X, y, F = moving(n=100)
    thief = Thief(small(normalize="none", normalize_future=None, n_estimators=2), PEAK).fit(X, y, X_future=F)
    thief.save(tmp_path / "thief.json")
    state = json.loads((tmp_path / "thief.json").read_text())
    state.pop("_scaler", None)
    for model in (state["model"], *state["models_"].values()):
        for name in ("normalize", "normalize_future", "_scaler"):
            model.pop(name, None)
    (tmp_path / "old.json").write_text(json.dumps(state))
    loaded = Thief.load(tmp_path / "old.json")
    np.testing.assert_array_equal(loaded.predict(X, X_future=F), thief.predict(X, X_future=F))
