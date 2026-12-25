import numpy as np
import pytest
from hboost import Ensembler, HBoost, HBoostClassifier, Thief

PEAK = [0] * 8 + [1] * 12 + [0] * 4


def days(n=200, targets=2, seed=0):
    """Days of hourly targets that follow the day before and a known input."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 48, targets)).astype(np.float32)
    F = rng.normal(size=(n, 24, 2)).astype(np.float32)
    y = X[:, -24:] + 2 * F[:, :, :1] + 0.1 * rng.normal(size=(n, 24, targets))
    return X, y, F


def small(kind=HBoost, **params):
    return kind(**dict(strategy="step", n_estimators=8, learning_rate=0.3, max_leaves=6) | params)


def models():
    pairs = dict(normalize_future={0: 0, 1: 1})
    return {
        "plain": small(),
        "normalized": small(normalize="mean"),
        "classes": small(HBoostClassifier),
        "thief": Thief(small(normalize="mean"), PEAK),
        "ensembler": Ensembler(small(**pairs), PEAK),
    }


@pytest.mark.parametrize("name", models())
def test_a_target_without_weight_counts_as_missing(name):
    X, y, F = days()
    y = np.sign(np.round(y)) if name == "classes" else y
    hidden = np.random.default_rng(1).uniform(size=y.shape) < 0.01
    gaps = np.where(hidden, np.nan, y)

    def fit(y, weight):
        held_out = (X[150:], y[150:], F[150:], None if weight is None else weight[150:])
        own = None if weight is None else weight[:150]
        model = models()[name]
        return model.fit(X[:150], y[:150], X_future=F[:150], sample_weight=own, eval_set=held_out)

    got, want = fit(y, 1.0 - hidden), fit(gaps, None)
    np.testing.assert_allclose(got.predict(X, X_future=F), want.predict(X, X_future=F), rtol=1e-3, atol=1e-3)
    if hasattr(got, "evals_result_"):
        for part in ("train", "eval"):
            np.testing.assert_allclose(got.evals_result_[part], want.evals_result_[part], rtol=1e-4)


@pytest.mark.parametrize("name", models())
def test_one_weight_per_window_counts_for_all_its_targets(name):
    X, y, F = days()
    y = np.sign(np.round(y)) if name == "classes" else y
    weight = np.random.default_rng(1).uniform(0.2, 2, len(X))
    full = np.broadcast_to(weight[:, None, None], y.shape)
    got, want = (models()[name].fit(X, y, X_future=F, sample_weight=w) for w in (full, weight))
    np.testing.assert_allclose(got.predict(X, X_future=F), want.predict(X, X_future=F), rtol=1e-5, atol=1e-5)


def test_weights_follow_the_layout_of_the_target():
    X, y, F = days()
    ones = np.ones(y.shape)
    for bad in (ones[:, :, :1], ones[:, 0], ones[:-1], ones[:-1, 0, 0], ones[0, :, 0]):
        with pytest.raises(ValueError, match="sample_weight has shape"):
            small().fit(X, y, sample_weight=bad)
        with pytest.raises(ValueError, match="sample_weight has shape"):
            small().fit(X, y, eval_set=(X, y, None, bad))
        with pytest.raises(ValueError, match="sample_weight has shape"):
            Thief(small(), PEAK).fit(X, y, sample_weight=bad)
        with pytest.raises(ValueError, match="sample_weight has shape"):
            Ensembler(small(normalize_future={0: 0}), PEAK).fit(X, y, X_future=F, sample_weight=bad)
    one = small().fit(X, y[:, :, 0], sample_weight=ones[:, :, 0])
    assert one.predict(X).shape == (200, 24)
    pairs = Ensembler(small(normalize_future={0: 0, 1: 1}), PEAK)
    pairs.fit(X, y[:, :, 0], X_future=F, sample_weight=ones[:, :, 0])
    assert pairs.predict(X, X_future=F).shape == (200, 24)
    table = small(strategy="trajectory").fit(X[:, 0], y[:, 0], sample_weight=ones[:, 0])
    assert table.predict(X[:, 0]).shape == (200, 2)


def test_early_stopping_cuts_the_weights_with_their_windows():
    X, y, _ = days()
    weight = np.random.default_rng(1).uniform(0.2, 2, y.shape)
    got = small(early_stopping_rounds=50, validation_fraction=0.25).fit(X, y, sample_weight=weight)
    want = small().fit(X[: got.n_train_], y[: got.n_train_], sample_weight=weight[: got.n_train_])
    np.testing.assert_allclose(got.evals_result_["train"], want.evals_result_["train"])


def test_the_weight_of_a_mean_is_that_of_its_least_certain_parts():
    # A weight is the inverse of a variance: the mean of four values has that of their average
    # variance, and one value without weight leaves nothing to say about the mean.
    model = Thief(small(), [0, 0, 1, 1], period=4)
    weight = np.array([[1.0, 1.0, 0.5, 0.25], [1.0, 0.0, 1.0, 1.0]])[:, :, None]
    got = model._split_weights(weight)
    np.testing.assert_allclose(got["period"][:, 0, 0], [0.5, 0])
    np.testing.assert_allclose(got["blocks"][:, 0], [[1, 1 / 3], [0, 0]])
    np.testing.assert_allclose(got["steps"][:, :, 0], [[1, 1, 0.5, 0.25], [0, 0, 0, 0]])
    np.testing.assert_allclose(got["direct"], weight)
