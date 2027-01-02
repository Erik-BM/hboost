import numpy as np
import pytest
from hboost import HBoost, HBoostClassifier, HBoostExceedance

LEVELS = [0.1, 0.5, 0.9]
SMALL = dict(n_estimators=20, max_leaves=4, linear_leaves=False)


def table(n=1500, shift_from=1200, shift=5.0):
    """Rows in time order whose target moves up for the latest ones, which the inputs do not show."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 2)).astype(np.float32)
    y = X[:, 0] + rng.normal(size=n)
    y[shift_from:] += shift
    return X, y.astype(np.float32)


def quantile_model(**params):
    return HBoost(objective="quantile", quantiles=LEVELS, **SMALL, **params)


def test_quantiles_are_calibrated_on_the_latest_windows():
    X, y = table()
    model = quantile_model().fit(X, y, calibrate=300)
    below = (y[-300:, None] <= model.predict(X[-300:])).mean(0)
    np.testing.assert_allclose(below, LEVELS, atol=0.01)


def test_the_calibration_windows_are_not_trained_on():
    X, y = table()
    model = quantile_model().fit(X, y, calibrate=300)
    plain = quantile_model().fit(X[:1200], y[:1200])
    shift = model.predict(X) - plain.predict(X)
    np.testing.assert_allclose(shift, np.broadcast_to(shift[0], shift.shape), atol=1e-4)
    assert model.n_train_ == 1200


def test_early_stopping_holds_out_windows_before_the_calibration_ones():
    X, y = table()
    model = quantile_model(early_stopping_rounds=5).fit(X, y, calibrate=300)
    assert (model.n_train_, model.n_validation_) == (1080, 120)


def shifted_classes():
    """Class 1 is far more frequent in the latest rows than before them."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 2)).astype(np.float32)
    y = (rng.random(2000) < np.where(np.arange(2000) < 1600, 0.1, 0.6)).astype(int)
    return X, y


def test_probabilities_are_rebalanced_to_the_latest_classes():
    X, y = shifted_classes()
    model = HBoostClassifier(**SMALL).fit(X, y, calibrate=400)
    p = model.predict_proba(X[-400:])
    np.testing.assert_allclose(p.mean(0), np.bincount(y[-400:]) / 400, atol=0.005)
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)


def test_a_class_that_the_latest_windows_lack_stays_possible():
    X, y = shifted_classes()
    y[-400:] = 0
    p = HBoostClassifier(**SMALL).fit(X, y, calibrate=400).predict_proba(X)
    assert (p > 0).all()


def test_exceedance_probabilities_are_calibrated_and_stay_in_order():
    X, y = table()
    model = HBoostExceedance([1.0, 4.0], **SMALL).fit(X, y, calibrate=300)
    p = model.predict(X[-300:])
    np.testing.assert_allclose(p.mean(0), [(y[-300:] >= 1).mean(), (y[-300:] >= 4).mean()], atol=0.01)
    assert (p[:, 1] <= p[:, 0]).all()


@pytest.mark.parametrize("kind", ["quantile", "classes"])
def test_the_explanation_adds_up_to_the_calibrated_forecast(kind):
    X, y = table() if kind == "quantile" else shifted_classes()
    model = quantile_model() if kind == "quantile" else HBoostClassifier(**SMALL)
    model.fit(X, y, calibrate=300)
    e = model.explain(X[:20])
    total = e.base + e.values.sum(-1)
    if kind == "quantile":
        forecast = model.predict(X[:20])
    else:
        total = np.exp(total) / np.exp(total).sum(-1, keepdims=True)
        forecast = model.predict_proba(X[:20])
    np.testing.assert_allclose(total, forecast, atol=1e-4)


@pytest.mark.parametrize("kind", [HBoost, HBoostClassifier])
def test_calibration_is_saved(kind, tmp_path):
    X, y = table() if kind is HBoost else shifted_classes()
    model = quantile_model() if kind is HBoost else HBoostClassifier(**SMALL)
    model.fit(X, y, calibrate=300).save(tmp_path / "model.json")
    predict = "predict" if kind is HBoost else "predict_proba"
    loaded = kind.load(tmp_path / "model.json")
    np.testing.assert_array_equal(getattr(loaded, predict)(X), getattr(model, predict)(X))


def test_a_new_fit_without_calibration_drops_it():
    X, y = table()
    model = quantile_model().fit(X, y, calibrate=300).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), quantile_model().fit(X, y).predict(X))


@pytest.mark.parametrize(
    "params, calibrate, message",
    [({}, 300, "quantile"), (dict(objective="quantile", quantiles=LEVELS), -1, "calibrate"),
     (dict(objective="quantile", quantiles=LEVELS), 1500, "too few")],
)
def test_wrong_calibration_is_refused(params, calibrate, message):
    X, y = table()
    with pytest.raises(ValueError, match=message):
        HBoost(**params, **SMALL).fit(X, y, calibrate=calibrate)


@pytest.mark.parametrize("flag", [True, False, np.True_, np.False_], ids=repr)
@pytest.mark.parametrize("kind", [HBoost, HBoostClassifier, HBoostExceedance])
def test_a_flag_instead_of_a_number_of_windows_is_refused(kind, flag):
    X, y = table()
    if kind is HBoost:
        model = quantile_model()
    elif kind is HBoostClassifier:
        model, y = kind(**SMALL), (y > 0).astype(int)
    else:
        model = kind(thresholds=[1.0], **SMALL)
    with pytest.raises(ValueError, match="number of windows, such as 90"):
        model.fit(X, y, calibrate=flag)


def test_windows_that_overlap_the_calibration_ones_are_left_out():
    from hboost import make_windows

    series = np.random.default_rng(0).normal(size=(500, 1)).astype(np.float32)
    w = make_windows(series, input_length=24, horizon=4, stride=1, targets=[0])
    model = quantile_model().fit(w.X, w.y, calibrate=100)
    assert model.n_train_ == len(w.X) - 100 - 3
    assert model.predict(w.X[:5]).shape == (5, 4, 1, 3)


@pytest.mark.parametrize(
    "params",
    [dict(normalize="mean"), dict(transform=(np.arcsinh, np.sinh)),
     dict(strategy="step", target_order="ascending")],
    ids=["normalized", "transformed", "ordered"],
)
def test_calibration_works_with_what_changes_the_data(params):
    from hboost import make_windows

    series = np.random.default_rng(0).normal(size=(2000, 2)).astype(np.float32)
    w = make_windows(series, input_length=24, horizon=4, stride=4, targets=[0, 1])
    model = quantile_model(**params).fit(w.X, w.y, calibrate=200)
    y = np.sort(w.y, axis=2) if "target_order" in params else w.y  # As the model sees them.
    below = (y[-200:, :, :, None] <= model.predict(w.X[-200:])).mean((0, 1))
    np.testing.assert_allclose(below, np.broadcast_to(LEVELS, (2, 3)), atol=0.02)
