import numpy as np
import pytest
from hboost import Ensembler, HBoost, HBoostClassifier, Thief

PEAK = [0] * 8 + [1] * 12 + [0] * 4


def data(size=1.0, n=400, seed=0):
    """Two targets that follow inputs of their own; the first and its past are ``size`` times as large."""
    rng = np.random.default_rng(seed)
    X, F = rng.normal(size=(n, 24, 2)), rng.normal(size=(n, 24, 2))
    X[:, -1] += rng.normal(0, 3, (n, 2))
    y = X[:, -1:] + 2 * np.tanh(2 * F) + 0.2 * rng.normal(size=F.shape)
    X[:, :, 0] *= size
    y[:, :, 0] *= size
    return X, y, F


def small(**params):
    base = dict(strategy="step", n_estimators=30, learning_rate=0.2, max_leaves=8, balance_targets=True)
    return HBoost(**base | params)


def forecast(model, size):
    """Forecasts for new windows with both targets back in the same units."""
    X, y, F = data(size)
    held_out = (X[300:], y[300:], F[300:])
    out = model.fit(X[:300], y[:300], X_future=F[:300], eval_set=held_out).predict(X[300:], X_future=F[300:])
    return out.reshape(100, 24, 2, -1) / np.array([size, 1])[:, None]


@pytest.mark.parametrize("strategy", ["step", "trajectory", "causal"])
@pytest.mark.parametrize(
    "params",
    [
        dict(objective="l2"),
        dict(objective="l2", baseline="last"),
        dict(objective="l2", normalize="mean"),
        dict(objective="l1"),
        dict(objective="l1", baseline="mean"),
        dict(objective="quantile", quantiles=[0.2, 0.6]),
    ],
)
def test_the_units_of_a_target_do_not_matter(strategy, params):
    same, other = (small(strategy=strategy, early_stopping_rounds=5, **params) for _ in range(2))
    want, got = forecast(same, 1), forecast(other, 1024)
    np.testing.assert_allclose(got, want, atol=0.01)
    assert same.n_rounds_ == other.n_rounds_


def test_without_balance_the_larger_target_takes_all_splits():
    y = data()[1][300:, :, 1]
    error = {b: np.abs(forecast(small(balance_targets=b), 1024)[:, :, 1, 0] - y).mean() for b in (True, False)}
    assert error[True] < 0.7 * error[False]


def test_several_targets_are_balanced_unless_told_otherwise():
    X, y, F = data(1024)
    fit = lambda b, y=y, **p: small(balance_targets=b, **p).fit(X, y, X_future=F).predict(X, X_future=F)  # noqa: E731
    np.testing.assert_array_equal(fit(None), fit(True))
    assert np.abs(fit(None) - fit(False)).max() > 0.1
    np.testing.assert_array_equal(fit(None, y[:, :, 0]), fit(False, y[:, :, 0]))
    np.testing.assert_array_equal(fit(None, objective="mape"), fit(False, objective="mape"))
    assert HBoost().balance_targets is None


def test_one_target_needs_no_balance():
    X, y, F = data(50)
    fit = lambda b: small(balance_targets=b, objective="huber").fit(X, y[:, :, 0], X_future=F)  # noqa: E731
    got, want = fit(True), fit(False)
    np.testing.assert_allclose(got.predict(X, X_future=F), want.predict(X, X_future=F), rtol=1e-5)
    np.testing.assert_allclose(got.evals_result_["train"], want.evals_result_["train"], rtol=1e-5)


def test_targets_without_a_size_do_no_harm():
    X, y, F = data()
    y = np.dstack([y, np.full(y.shape[:2], 7.0), np.full(y.shape[:2], np.nan)])
    pred = small().fit(X, y, X_future=F).predict(X, X_future=F)
    np.testing.assert_allclose(pred[:, :, 2], 7, rtol=1e-5)
    np.testing.assert_allclose(pred[:, :, 3], 0)
    assert np.abs(pred[:, :, :2] - y[:, :, :2]).mean() < 0.6


def test_starting_forecasts_are_balanced_too():
    pred = {}
    for size in (1, 1024):
        X, y, F = data(size)
        start = np.repeat(X[:, -1:], 24, axis=1)
        model = small().fit(X[:300], y[:300], X_future=F[:300], init_score=start[:300])
        pred[size] = model.predict(X[300:], X_future=F[300:], init_score=start[300:]) / [size, 1]
    np.testing.assert_allclose(pred[1024], pred[1], atol=0.01)


@pytest.mark.parametrize("kind", [Thief, Ensembler])
def test_every_level_of_a_hierarchy_is_balanced_between_targets(kind):
    pred = {}
    for size in (1, 1024):
        X, y, F = data(size)
        F = np.dstack([F, X[:, :, 0] / 2, X[:, :, 1]])  # Known series in the units of the targets.
        pairs = dict(normalize_future={2: 0, 3: 1}) if kind is Ensembler else {}
        model = kind(small(n_estimators=10, **pairs), PEAK).fit(X[:300], y[:300], X_future=F[:300])
        pred[size] = model.predict(X[300:], X_future=F[300:]) / [size, 1]
    np.testing.assert_allclose(pred[1024], pred[1], atol=0.02)


def test_blocks_keep_the_weight_that_their_size_gives_them():
    # Peak hours move ten times as much as the others, which counts, unlike the size of a target.
    X, y, F = data()
    y = y[:, :, :1] * np.where(PEAK, 10, 1)[:, None]
    fit = lambda b: Thief(small(balance_targets=b), PEAK).fit(X, y, X_future=F).predict(X, X_future=F)  # noqa: E731
    np.testing.assert_allclose(fit(True), fit(False), rtol=1e-4, atol=1e-4)


def test_a_saved_model_keeps_the_units(tmp_path):
    X, y, F = data(1024)
    model = small().fit(X, y, X_future=F)
    model.save(tmp_path / "model.json")
    loaded = HBoost.load(tmp_path / "model.json")
    np.testing.assert_array_equal(loaded.predict(X, X_future=F), model.predict(X, X_future=F))


def test_balance_needs_targets_with_a_size():
    X, y, F = data()
    with pytest.raises(ValueError, match="mape"):
        small(objective="mape").fit(X, y, X_future=F)
    with pytest.raises(TypeError, match="balance_targets"):
        HBoostClassifier(balance_targets=True)
