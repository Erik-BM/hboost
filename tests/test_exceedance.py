
import numpy as np
import pytest
from hboost import HBoostExceedance, Thief

LEVELS = [-3, -1, 1, 3]


def spikes(n=1200, seed=0):
    """Two targets over three steps, whose size follows one known input and whose sign another."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 10, 1)).astype(np.float32)
    F = rng.uniform(-1, 1, size=(n, 3, 2)).astype(np.float32)
    size = np.exp(1.5 * F[:, :, :1]) * rng.exponential(size=(n, 3, 2))
    y = size * np.where(rng.uniform(size=size.shape) < 0.5 + 0.4 * F[:, :, 1:], 1, -1)
    return X, y, F


def small(thresholds=LEVELS, **params):
    base = dict(strategy="step", n_estimators=40, learning_rate=0.1, max_leaves=6)
    return HBoostExceedance(thresholds, **base | params)


def test_probabilities_match_how_often_a_threshold_is_passed():
    X, y, F = spikes(6000)
    model = small().fit(X[:4000], y[:4000], X_future=F[:4000])
    p = model.predict(X[4000:], X_future=F[4000:])
    assert p.shape == (2000, 3, 2, 4)
    y, ahead = y[4000:], F[4000:]
    for side in (ahead[:, :, 0] > 0, ahead[:, :, 0] < 0, ahead[:, :, 1] > 0, ahead[:, :, 1] < 0):
        passed = [y[side] <= -3, y[side] <= -1, y[side] >= 1, y[side] >= 3]
        np.testing.assert_allclose(p[side].mean(axis=(0, 1)), [v.mean() for v in passed], atol=0.03)


def test_a_further_threshold_is_never_more_likely():
    X, y, F = spikes()
    levels = [-8, -4, -2, -1, 1, 2, 4, 8]
    model = small(levels, n_estimators=80, learning_rate=0.3).fit(X, y, X_future=F)
    for conditional in (False, True):
        p = model.predict(X, X_future=F, conditional=conditional)
        assert (np.diff(p[..., :4]) >= 0).all() and (np.diff(p[..., 4:]) <= 0).all()
        assert (p >= 0).all() and (p <= 1).all()


def test_conditional_probabilities_are_those_within_a_direction():
    X, y, F = spikes(6000)
    model = small().fit(X[:4000], y[:4000], X_future=F[:4000])
    p = model.predict(X[4000:], X_future=F[4000:], conditional=True)
    y, ahead = y[4000:], F[4000:]
    for side in (ahead[:, :, 0] > 0, ahead[:, :, 0] < 0):
        up, down = y[side][y[side] > 0], y[side][y[side] < 0]
        want = [(down <= -3).mean(), (down <= -1).mean(), (up >= 1).mean(), (up >= 3).mean()]
        np.testing.assert_allclose(p[side].mean(axis=(0, 1)), want, atol=0.04)


def test_a_value_at_a_threshold_passes_it():
    X = np.zeros((400, 1))
    X[200:] = 1
    y = np.where(X[:, 0] == 1, 5.0, -5.0)
    y[:100], y[200:300] = -4.99, 4.99
    p = small([5, -5], strategy="trajectory", n_estimators=100).fit(X, y).predict(X)
    np.testing.assert_allclose(p[0], [0, 0.5], atol=0.02)
    np.testing.assert_allclose(p[-1], [0.5, 0], atol=0.02)


def test_a_threshold_is_met_in_the_precision_of_the_target():
    y = np.full(300, 0.7, np.float32)  # A little less than 0.7.
    p = small([0.7], strategy="trajectory").fit(np.zeros((300, 1)), y).predict(np.zeros((1, 1)))
    assert p[0, 0] > 0.95


def test_zero_has_no_direction():
    X = np.zeros((400, 1))
    X[200:] = 1
    y = np.tile([0.0, 0.0, 1.0, 3.0], 100)
    y[:200] *= -1
    model = small([2, -2], strategy="trajectory", n_estimators=100).fit(X, y)
    np.testing.assert_allclose(model.predict(X)[-1], [0.25, 0], atol=0.02)
    np.testing.assert_allclose(model.predict(X, conditional=True)[-1, 0], 0.5, atol=0.02)


def test_thresholds_keep_their_order_and_one_that_training_never_passed_its_column():
    X, y, F = spikes()
    p = small([1, -1, 1000]).fit(X, y, X_future=F).predict(X, X_future=F)
    want = small([-1, 1, 1000]).fit(X, y, X_future=F).predict(X, X_future=F)
    np.testing.assert_array_equal(p, want[..., [1, 0, 2]])
    assert p[..., 2].max() < 0.02 < p[..., 0].mean()


def test_missing_targets_and_infinities_are_ignored():
    X, y, F = spikes()
    y = y.astype(np.float32)
    gaps = y.copy()
    gaps[::5, 1] = np.nan
    # As if these targets were not there, whatever stands in their place.
    weight = np.where(np.isnan(gaps), 0.0, 1.0)
    want = small().fit(X, y, X_future=F, sample_weight=weight).predict(X, X_future=F)
    for nothing in (np.nan, np.inf, -np.inf):
        given = np.where(np.isnan(gaps), nothing, gaps)
        got = small().fit(X, given, X_future=F).predict(X, X_future=F)
        np.testing.assert_allclose(got, want, atol=1e-6)


def test_a_fit_that_fails_leaves_the_model_as_it_was():
    X, y, F = spikes(300)
    model = small().fit(X, y, X_future=F)
    before, want = model.classes, model.predict(X, X_future=F)
    y[0] = 0  # Which makes a class for targets without a direction.
    with pytest.raises(ValueError, match="number of samples"):
        model.fit(X[:-1], y, X_future=F)
    assert model.classes == before
    np.testing.assert_array_equal(model.predict(X, X_future=F), want)


def test_one_target_has_no_axis_and_weights_count():
    X, y, F = spikes()
    y = y[:, :, 0]
    # Without the windows that pass it, a threshold is out of reach.
    model = small([3]).fit(X, y, X_future=F, sample_weight=(y < 3).astype(float))
    p = model.predict(X, X_future=F)
    assert p.shape == (1200, 3, 1) and p.max() < 0.01


@pytest.mark.parametrize("bad", [[], [0, 1], [1, 1], [np.nan], [np.inf], [[1, 2]], 5])
def test_bad_thresholds_are_rejected(bad):
    X, y, F = spikes(100)
    with pytest.raises(ValueError, match="thresholds"):
        small(bad).fit(X, y, X_future=F)


def test_settings_that_do_not_fit_are_rejected():
    X, y, F = spikes(100)
    for name in ("objective", "class_weight", "monotone"):
        with pytest.raises(TypeError, match=name):
            HBoostExceedance([1], **{name: None})
    with pytest.raises(ValueError, match="numbers"):
        Thief(small(), [0, 1, 1], period=3).fit(X, y)
    with pytest.raises(ValueError, match="float"):
        small().fit(X, np.where(y > 0, "up", "down"), X_future=F)
