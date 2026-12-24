import pickle

import numpy as np
import pytest

from hboost import HBoost, Super, Thief, make_windows

PEAK = [0] * 8 + [1] * 12 + [0] * 4


def market(days=300, seed=0):
    """Prices that follow load minus 0.4 times wind, with the forecasts of both as known inputs."""
    rng = np.random.default_rng(seed)
    hours = 24 * days
    load = 50 + 10 * np.sin(2 * np.pi * np.arange(hours) / 24) + np.repeat(rng.normal(0, 5, days), 24)
    wind = np.repeat(rng.normal(30, 15, days), 24) + rng.normal(0, 3, hours)
    price = load - 0.4 * wind + rng.normal(0, 0.5, hours)
    known = np.column_stack([load, wind, np.arange(hours) // 24 % 7])
    return make_windows(np.column_stack([price, load, wind]), 72, 24, stride=24, targets=[0], future=known)


def small(**params):
    base = dict(
        strategy="step", n_estimators=30, learning_rate=0.2, max_leaves=8, normalize_future={0: 1, 1: 2}
    )
    return HBoost(**base | params)


def test_forecast_averages_both_scalings_and_sees_the_fitted_combination():
    w = market()
    model = Super(small(), PEAK).fit(w.X, w.y, X_future=w.X_future)
    load, wind = model.weights_[0]
    assert load == pytest.approx(1, abs=0.02) and wind == pytest.approx(-0.4, abs=0.02)

    X = np.dstack([w.X, w.X[:, :, 1] * load + w.X[:, :, 2] * wind]).astype(np.float32)
    F = np.dstack([w.X_future, w.X_future[:, :, 0] * load + w.X_future[:, :, 1] * wind]).astype(np.float32)
    parts = [
        Thief(small(normalize=by, normalize_future={0: 1, 1: 2, 3: 3}), PEAK).fit(X, w.y, X_future=F)
        for by in ("mean", "median")
    ]
    want = sum(p.predict(X, X_future=F) for p in parts) / 2
    np.testing.assert_allclose(model.predict(w.X, X_future=w.X_future), want, rtol=1e-3, atol=1e-2)


def test_gaps_and_weightless_windows_do_not_bend_the_combination():
    w = market()
    y, F, weight = w.y.copy(), w.X_future.copy(), np.ones(len(w.X))
    y[3, :5], F[5, 2, 0] = np.nan, np.nan
    y[:50], weight[:50] = 1000, 0
    model = Super(small(), PEAK).fit(w.X, y, X_future=F, sample_weight=weight)
    np.testing.assert_allclose(model.weights_, [[1, -0.4]], atol=0.02)


def test_the_holdout_does_not_set_the_combination():
    w = market()
    y = w.y.copy()
    y[-20:] = -y[-20:]
    fit = lambda y: Super(small(early_stopping_rounds=5), PEAK).fit(w.X, y, X_future=w.X_future)  # noqa: E731
    np.testing.assert_array_equal(fit(y).weights_, fit(w.y).weights_)
    # Days that do not overlap lose no training windows to the holdout.
    assert fit(w.y).models_["mean"].models_["direct"].n_train_ == round(0.9 * len(w.X))


def test_the_rounds_of_a_fit_carry_over_to_the_next():
    w = market()
    model = small(n_estimators=200, early_stopping_rounds=5)
    first = Super(model, PEAK).fit(
        w.X[:200], w.y[:200], X_future=w.X_future[:200], eval_set=(w.X[200:], w.y[200:], w.X_future[200:])
    )
    assert set(first.rounds_) == {"mean", "median"}
    assert first.rounds_["mean"]["period"] < 200
    again = Super(model, PEAK, rounds=first.rounds_).fit(w.X, w.y, X_future=w.X_future)
    assert again.rounds_ == first.rounds_
    assert again.models_["median"].models_["direct"].n_train_ == len(w.X)


@pytest.mark.parametrize("mapping", [None, {0: 1}])
def test_fewer_than_two_known_series_leave_nothing_to_combine(mapping):
    w = market(100)
    model = Super(small(normalize_future=mapping), PEAK).fit(w.X, w.y[:, :, 0], X_future=w.X_future)
    assert model.weights_ is None
    assert model.predict(w.X, X_future=w.X_future).shape == (len(w.X), 24)


def test_several_targets_get_a_combination_each_and_survive_saving(tmp_path):
    w = market(150)
    y = np.concatenate([w.y, -w.y], axis=2)
    X = np.concatenate([w.X[:, :, :1], -w.X[:, :, :1], w.X[:, :, 1:]], axis=2)
    model = Super(small(normalize_future={0: 2, 1: 3}), PEAK, direct=0.3).fit(X, y, X_future=w.X_future)
    np.testing.assert_allclose(model.weights_, [[1, -0.4], [-1, 0.4]], atol=0.03)
    want = model.predict(X, X_future=w.X_future)
    assert want.shape == y.shape
    model.save(tmp_path / "super.json")
    for copy in (Super.load(tmp_path / "super.json"), pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(copy.predict(X, X_future=w.X_future), want)
        assert copy.rounds_ == model.rounds_


@pytest.mark.parametrize(
    "params, message",
    [
        (dict(normalize="mean"), "leave normalize"),
        (dict(objective="huber"), "huber"),
        (dict(normalize_future={0: 1, 7: 2}), "normalize_future"),
        (dict(normalize_future={0: 1, 1: 9}), "normalize_future"),
    ],
)
def test_settings_that_do_not_fit_are_rejected(params, message):
    w = market(60)
    with pytest.raises(ValueError, match=message):
        Super(small(**params), PEAK).fit(w.X, w.y, X_future=w.X_future)


def test_inputs_that_differ_from_training_are_rejected():
    w = market(60)
    model = Super(small(), PEAK)
    with pytest.raises(ValueError, match="not fitted"):
        model.predict(w.X, X_future=w.X_future)
    model.fit(w.X, w.y, X_future=w.X_future)
    for X, F in ((w.X, None), (w.X, w.X_future[:, :, :2]), (w.X[:, :, :2], w.X_future)):
        with pytest.raises(ValueError, match="feature"):
            model.predict(X, X_future=F)
