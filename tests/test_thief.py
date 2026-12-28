
import numpy as np
import pytest
from hboost import HBoost, Thief, make_windows

PEAK = [0] * 8 + [1] * 12 + [0] * 4


def days(n=400, horizon=24, targets=1, seed=0):
    """Days whose mean, peak spread and hourly shape each follow an input of their own."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 72, targets + 1)).astype(np.float32)
    F = rng.normal(size=(n, horizon, 2)).astype(np.float32)
    F[:, :, 1] = F[:, :1, 1]
    peak = np.resize(np.where(PEAK, 1.0, -1.0), horizon)
    level = 5 * X[:, -24:, 0].mean(axis=1)[:, None] + 3 * F[:, :, 1]
    y = level + 2 * np.tanh(F[:, :1, 1]) * peak + F[:, :, 0]
    y = np.stack([y + k for k in range(targets)], axis=2)
    return X, y + 0.1 * rng.normal(size=y.shape), F


def small(**params):
    return HBoost(
        **{"strategy": "step", "n_estimators": 60, "learning_rate": 0.2, "max_leaves": 8} | params
    )


def mae(a, b):
    return np.abs(a - b).mean()


def test_forecast_is_the_average_of_the_cascade_and_the_direct_model():
    X, y, F = days()
    fit = lambda m: m.fit(X[:300], y[:300], X_future=F[:300]).predict(X[300:], X_future=F[300:])  # noqa: E731
    cascade, direct = fit(Thief(small(), PEAK, direct=0)), fit(small())
    assert cascade.shape == (100, 24, 1)
    assert mae(cascade, y[300:]) < 0.35 * mae(y[300:], y[:300].mean())
    np.testing.assert_allclose(fit(Thief(small(), PEAK)), (cascade + direct) / 2, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        fit(Thief(small(), PEAK, direct=0.2)), 0.8 * cascade + 0.2 * direct, rtol=1e-4, atol=1e-4
    )


def test_every_level_keeps_to_its_own_part():
    X, y, F = days()
    model = Thief(small(), PEAK, direct=0).fit(X, y, X_future=F)
    whole = model.predict(X, X_future=F)[:, :, 0]
    # Leaving out the hourly model must not move a block's mean, nor the block model the day's.
    model.models_["steps"].predict = lambda X, X_future: 7 - X_future[:, :, :1]
    blocks = model.predict(X, X_future=F)[:, :, 0]
    peak = np.array(PEAK) == 1
    assert not np.allclose(whole, blocks, atol=0.1)
    np.testing.assert_allclose(whole[:, peak].mean(1), blocks[:, peak].mean(1), atol=1e-4)
    model.models_["blocks"].predict = lambda X, X_future: np.full((len(X), 1, 2), 7.0) + [0, 1]
    np.testing.assert_allclose(whole.mean(1), model.predict(X, X_future=F).mean((1, 2)), atol=1e-4)


def test_several_days_targets_and_uneven_blocks():
    X, y, F = days(horizon=48, targets=2)
    model = Thief(small(), ["night"] * 6 + ["day"] * 12 + ["evening"] * 6)
    pred = model.fit(X, y, X_future=F).predict(X, X_future=F)
    assert pred.shape == y.shape
    assert mae(pred, y) < 0.4 * mae(y, y.mean())
    flat = Thief(small(), PEAK, direct=0).fit(X, y[:, :, 0])
    assert flat.predict(X).shape == (400, 48)


def test_days_with_gaps_do_not_bend_the_levels():
    X, y, F = days(n=800)
    gappy = y.copy()
    gappy[::2, 8:20] = np.nan  # A mean over what is left would miss the peak.

    def error(y, rows):
        model = Thief(small(), PEAK, direct=0).fit(X[rows], y[rows], X_future=F[rows])
        return mae(model.predict(X[400:], X_future=F[400:]), y_new)

    y_new = y[400:]
    assert error(gappy, slice(0, 400)) < 1.1 * error(y, slice(1, 400, 2))


def test_early_stopping_and_settings_apply_per_level():
    X, y, F = days()
    model = Thief(small(n_estimators=300, early_stopping_rounds=10), PEAK)
    model.fit(X[:300], y[:300], X_future=F[:300], eval_set=(X[300:], y[300:], F[300:]))
    assert list(model.models_) == ["period", "blocks", "steps", "direct"]
    assert len({m.n_rounds_ for m in model.models_.values()}) > 1
    levels = {"period": {"n_estimators": 3}, "direct": {"max_leaves": 2}}
    model = Thief(small(), PEAK, levels=levels).fit(X, y, X_future=F)
    assert [m.n_rounds_ for m in model.models_.values()] == [3, 60, 60, 60]
    assert model.models_["direct"].max_leaves == 2


@pytest.mark.parametrize("params", [{}, dict(normalize="mean"), dict(transform=(np.arcsinh, np.sinh))])
def test_all_levels_stop_on_the_same_later_windows(params):
    """As if they were given as ``eval_set``, and without more windows in between than overlap them."""
    rng = np.random.default_rng(3)
    series = np.sin(np.arange(200 * 24) * np.pi / 12) + 0.3 * rng.normal(size=200 * 24)
    w = make_windows(series, 72, 48, stride=24)
    fit = lambda a, b, **more: (  # noqa: E731
        Thief(small(n_estimators=30, early_stopping_rounds=3, validation_fraction=0.2, **params), PEAK)
        .fit(w.X[a:b], w.y[a:b], **more)
    )
    n = len(w.X)
    start = n - round(0.2 * n)
    model = fit(0, n)
    # A horizon of two days overlaps that of one window before.
    assert {(m.n_train_, m.n_validation_) for m in model.models_.values()} == {(start - 1, n - start)}
    want = fit(0, start - 1, eval_set=(w.X[start:], w.y[start:]))
    np.testing.assert_array_equal(model.predict(w.X), want.predict(w.X))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(blocks=PEAK[:-1]), "blocks"),
        (dict(blocks=[0] * 24), "blocks"),
        (dict(direct=1.0), "direct"),
        (dict(levels={"hour": {}}), "levels"),
        (dict(direct=0, levels={"direct": {"max_leaves": 4}}), "direct=0"),
        (dict(period=7, blocks=[0] * 3 + [1] * 4), "horizon"),
        (dict(period=96, blocks=PEAK * 4), "horizon"),
        (dict(model=small(objective="quantile", quantiles=[0.1, 0.9])), "quantile"),
        (dict(model=small(baseline="last")), "baseline"),
        (dict(model=small(monotone_future={0: 1})), "monotone"),
        (dict(levels={"steps": {"monotone_future": {0: 1}}}), "monotone"),
        (dict(levels={"steps": {"validation_fraction": 0.5}}), "validation_fraction applies to all levels"),
    ],
)
def test_settings_that_do_not_add_up_are_rejected(change, message):
    X, y, F = days(n=60)
    with pytest.raises(ValueError, match=message):
        Thief(**{"model": small(), "blocks": PEAK} | change).fit(X, y, X_future=F)
    with pytest.raises(ValueError, match="fitted"):
        Thief(small(), PEAK).predict(X)


def test_an_eval_set_may_have_all_five_entries_but_no_starting_values():
    X, y, F = days(n=60)
    model = Thief(small(n_estimators=2), PEAK)
    want = model.fit(X, y, X_future=F, eval_set=(X, y, F)).predict(X, X_future=F)
    got = model.fit(X, y, X_future=F, eval_set=(X, y, F, None, None)).predict(X, X_future=F)
    np.testing.assert_array_equal(got, want)
    with pytest.raises(ValueError, match="init_score"):
        model.fit(X, y, X_future=F, eval_set=(X, y, F, None, y))


def test_the_model_may_name_its_categories_in_an_array():
    X, y, F = days(n=60)
    F = np.round(F)
    fit = lambda c: Thief(small(n_estimators=2, categorical_future=c), PEAK).fit(X, y, X_future=F)  # noqa: E731
    want = fit([0, 1]).predict(X, X_future=F)
    np.testing.assert_array_equal(fit(np.array([0, 1])).predict(X, X_future=F), want)
