import pickle

import numpy as np
import pytest
from hboost import Ensembler, HBoost, Thief, make_windows
from hboost._prepare import Samples, translated
from hboost._windows import compact

PEAK = [0] * 8 + [1] * 12 + [0] * 4


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def sexp(x):
    return np.sign(x) * np.expm1(np.abs(x))


SLOG = (slog, sexp)


def prices(days=200, seed=0):
    """Hourly prices around zero, with a known driver in the second column."""
    rng = np.random.default_rng(seed)
    drive = rng.normal(size=24 * days)
    price = sexp(1.5 * drive + 0.1 * rng.normal(size=drive.size))
    return np.column_stack([price, drive])


def windows(stride=24, **kw):
    data = prices(**kw)
    return make_windows(data, 48, 24, stride=stride, targets=[0], future=data[:, 1:])


def small(**params):
    base = dict(strategy="step", n_estimators=30, learning_rate=0.2, max_leaves=8)
    return HBoost(**base | params)


@pytest.mark.parametrize(
    "params", [{}, dict(baseline="last"), dict(normalize="median"), dict(objective="huber")]
)
def test_equals_training_on_transformed_prices_and_turning_the_forecast_back(params):
    data = prices()
    made = data.copy()
    made[:, 0] = slog(made[:, 0])
    w, t = (make_windows(d, 48, 24, stride=24, targets=[0], future=d[:, 1:]) for d in (data, made))
    got = small(transform=SLOG, **params).fit(w.X, w.y, X_future=w.X_future).predict(w.X, X_future=w.X_future)
    want = small(**params).fit(t.X, t.y, X_future=t.X_future).predict(t.X, X_future=t.X_future)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, sexp(want), rtol=1e-3, atol=1e-3)


def test_a_baseline_on_the_log_scale_follows_growth():
    level = np.exp(0.02 * np.arange(600))[:, None]
    w = make_windows(level, 24, 6)
    model = HBoost(baseline="last", transform=(np.log, np.exp), n_estimators=50)
    model.fit(w.X[:400], w.y[:400])
    np.testing.assert_allclose(model.predict(w.X[-1:]), w.y[-1:], rtol=0.02)
    plain = HBoost(baseline="last", n_estimators=50).fit(w.X[:400], w.y[:400])
    assert np.abs(plain.predict(w.X[-1:]) / w.y[-1:] - 1).max() > 0.05


def test_only_the_history_of_the_target_is_transformed():
    w = windows()
    seen = []

    def spy(x):
        seen.append(np.asarray(x))
        return slog(x)

    X = w.X[:, :, ::-1]  # The price is now the second feature.
    small(transform=(spy, sexp), target_features=[1]).fit(X, w.y)
    assert not any(np.isin(X[:20, :, 0].astype(np.float32), a.astype(np.float32)).any() for a in seen)
    assert any(np.isin(X[:20, :, 1].astype(np.float32), a.astype(np.float32)).all() for a in seen)
    # Without history in X there is nothing else to transform.
    small(transform=(np.log, np.exp), target_features=[]).fit(-np.abs(w.X), np.abs(w.y) + 1)


def test_overlapping_windows_are_still_stored_once_and_held_out_in_order():
    w = windows(stride=6, days=60)
    model = small(transform=SLOG, early_stopping_rounds=5)
    assert compact(translated(model, None, Samples(w.X), [0]).X)[4] == 6
    model.fit(w.X, w.y, X_future=w.X_future)
    # Copies hide their spacing, which would drop 23 windows.
    assert model.n_train_ == len(w.X) - model.n_validation_ - 3


def test_gaps_stay_gaps_and_quantiles_stay_in_order():
    w = windows()
    X, y = w.X.copy(), w.y.copy()
    rng = np.random.default_rng(0)
    X[rng.random(X.shape) < 0.2], y[rng.random(y.shape) < 0.2] = np.nan, np.nan
    made = X.copy()
    made[:, :, 0] = slog(X[:, :, 0])
    quantiles = dict(objective="quantile", quantiles=[0.1, 0.5, 0.9])
    pred = small(transform=SLOG, **quantiles).fit(X, y, X_future=w.X_future).predict(X, X_future=w.X_future)
    want = small(**quantiles).fit(made, slog(y), X_future=w.X_future).predict(made, X_future=w.X_future)
    np.testing.assert_allclose(pred, sexp(want), rtol=1e-3, atol=1e-3)
    assert (np.diff(pred, axis=-1) >= 0).all()


def test_thief_transforms_once_and_ensembler_passes_it_on():
    data = prices()
    made = data.copy()
    made[:, 0] = slog(made[:, 0])
    w, t = (make_windows(d, 48, 24, stride=24, targets=[0], future=d[:, 1:]) for d in (data, made))

    def fit(w, **params):
        model = Thief(small(normalize="mean", early_stopping_rounds=5, **params), PEAK)
        held = (w.X[150:], w.y[150:], w.X_future[150:])
        return model.fit(w.X[:150], w.y[:150], X_future=w.X_future[:150], eval_set=held)

    got = fit(w, transform=SLOG).predict(w.X, X_future=w.X_future)
    want = fit(t).predict(t.X, X_future=t.X_future)
    np.testing.assert_allclose(got, sexp(want), rtol=2e-3, atol=2e-3)

    both = Ensembler(small(transform=SLOG), PEAK).fit(w.X, w.y, X_future=w.X_future)
    # Every forecast is turned back before the four are averaged.
    parts = [
        model.fit(w.X, w.y, X_future=w.X_future).predict(w.X, X_future=w.X_future)
        for by in ("mean", "median")
        for model in (
            Thief(small(transform=SLOG, normalize=by), PEAK, direct=0),
            small(transform=SLOG, normalize=by),
        )
    ]
    np.testing.assert_allclose(both.predict(w.X, X_future=w.X_future), sum(parts) / 4, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("wrap", [lambda m: m, lambda m: Thief(m, PEAK), lambda m: Ensembler(m, PEAK)])
def test_functions_are_given_again_when_loading(wrap, tmp_path):
    w = windows()
    model = wrap(small(transform=SLOG)).fit(w.X, w.y, X_future=w.X_future)
    want = model.predict(w.X, X_future=w.X_future)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(w.X, X_future=w.X_future), want)
    model.save(tmp_path / "model.json")
    with pytest.raises(ValueError, match="transform"):
        type(model).load(tmp_path / "model.json")
    copy = type(model).load(tmp_path / "model.json", transform=SLOG)
    np.testing.assert_array_equal(copy.predict(w.X, X_future=w.X_future), want)
    wrap(small()).fit(w.X, w.y).save(tmp_path / "plain.json")
    with pytest.raises(ValueError, match="without a transform"):
        type(model).load(tmp_path / "plain.json", transform=SLOG)


@pytest.mark.parametrize(
    "transform, message",
    [
        (slog, "function, inverse"),
        ((slog, "exp"), "function, inverse"),
        # Without the absolute value inside, it has no value below -1.
        ((lambda x: np.sign(x) * np.log1p(x), sexp), "no finite value"),
        ((lambda x: -x, lambda x: -x), "rise"),
        ((slog, np.expm1), "inverse"),
        ((lambda x: x.mean(), sexp), "shape"),
    ],
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_functions_that_do_not_fit_are_rejected(transform, message):
    w = windows(days=50)
    for model in (small(transform=transform), Thief(small(transform=transform), PEAK)):
        with pytest.raises(ValueError, match=message):
            model.fit(w.X, w.y, X_future=w.X_future)
    with pytest.raises(ValueError, match="all levels"):
        Thief(small(), PEAK, levels={"steps": {"transform": SLOG}}).fit(w.X, w.y)
