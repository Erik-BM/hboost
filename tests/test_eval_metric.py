"""``eval_metric`` chooses what early stopping watches. What it reports is the metric of the fitted model."""

import pickle

import numpy as np
import pytest
from hboost import HBoost, HBoostClassifier, HBoostExceedance, Thief, _metrics, tune

from grids import each_once

NUMBERS = ("mae", "mse", "rmse", "mape", "smape", "wape")
QUANTILE = ("pinball", "crps")
LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
N = 240


def data(seed=0):
    """Two targets of very different sizes, some missing, whose past comes first, and weights."""
    rng = np.random.default_rng(seed)
    X = (np.cumsum(rng.normal(size=(N + 100, 24, 2)), axis=1) * [1, 50] + [3, 400]).astype(np.float32)
    noise = rng.normal(size=(len(X), 4, 2)) * [1, 50]
    y = (X[:, -1:] + noise).astype(np.float32)
    y[rng.random(y.shape) < 0.05] = np.nan
    y[rng.random(y.shape) < 0.05] = -99999
    weight = rng.uniform(0, 2, y.shape)
    return X, y, weight


def model(kind=HBoost, *args, **params):
    small = dict(n_estimators=30, early_stopping_rounds=5, learning_rate=0.2, max_leaves=7, min_samples_leaf=5)
    return kind(*args, **small | params)


def fitted(estimator, X, y, weight, **kwargs):
    ev = (X[N:], y[N:], None, None if weight is None else weight[N:])
    return estimator.fit(X[:N], y[:N], sample_weight=None if weight is None else weight[:N], eval_set=ev, **kwargs)


def scored(name, estimator, X, y, weight, **inputs):
    part = None if weight is None else weight[N:]
    return _metrics.score(name, estimator, {"X": X[N:]} | inputs, y[N:], part)


def assert_true(estimator, name, X, y, weight):
    """The best round of ``evals_result_`` has the metric of the fitted model."""
    want = scored(name, estimator, X, y, weight)
    assert estimator.n_rounds_ > 0
    assert min(estimator.evals_result_["eval"]) == pytest.approx(want, rel=1e-5)
    assert estimator._kept_loss == min(estimator.evals_result_["eval"])


@pytest.mark.parametrize("strategy,name", each_once(NUMBERS))
def test_the_best_round_has_the_metric_of_the_fitted_model(strategy, name):
    X, y, weight = data()
    est = fitted(model(strategy=strategy, eval_metric=name, normalize="mean"), X, y, weight)
    assert_true(est, name, X, y, weight)


@pytest.mark.parametrize("strategy,name", each_once(QUANTILE))
@pytest.mark.parametrize("normalize", ["none", "median"])
def test_a_quantile_metric_is_that_of_the_fitted_model(strategy, name, normalize):
    X, y, weight = data()
    params = dict(objective="quantile", quantiles=LEVELS, strategy=strategy, normalize=normalize, eval_metric=name)
    est = fitted(model(**params), X, y, weight)
    assert_true(est, name, X, y, weight)


@pytest.mark.parametrize(
    "params",
    [
        dict(),
        dict(objective="l1", normalize="median", balance_targets=False),
        dict(objective="huber", baseline="mean"),
        dict(strategy="step", neighbors=1, normalize="mean"),
        dict(drop_rate=0.2, normalize="mean"),
        dict(target_order="ascending", chain_targets=False, normalize="mean"),
        dict(target_order="descending", nonnegative_gaps=True),
        dict(target_order="ascending", strategy="causal"),
        dict(monotone={0: 1}),
    ],
)
def test_the_metric_is_true_whatever_else_the_model_does(params):
    X, y, weight = data()
    est = fitted(model(eval_metric="mae", **params), X, y, weight)
    assert_true(est, "mae", X, y, weight)


@pytest.mark.parametrize("name", ["rmse", "wape"])
def test_the_metric_is_true_without_weights_and_with_held_out_windows(name):
    X, y, _ = data()
    est = model(eval_metric=name, normalize="mean", validation_fraction=0.3).fit(X, y)
    held_out = len(X) - round(len(X) * 0.3)
    want = _metrics.score(name, est, {"X": X[held_out:]}, y[held_out:], None)
    assert min(est.evals_result_["eval"]) == pytest.approx(want, rel=1e-5)


def test_the_metric_is_true_for_a_table_and_starting_values():
    X, y, _ = data()
    table, target = X[:, -1], y[:, 0, 0]
    est = fitted(model(eval_metric="mae"), table, target, None)
    assert_true(est, "mae", table, target, None)

    start = np.nan_to_num(y) * 0.5
    est = model(eval_metric="mae", normalize="mean")
    est.fit(X[:N], y[:N], init_score=start[:N], eval_set=(X[N:], y[N:], None, None, start[N:]))
    want = _metrics.score("mae", est, {"X": X[N:], "init_score": start[N:]}, y[N:], None)
    assert min(est.evals_result_["eval"]) == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("order", ["ascending", "descending"])
@pytest.mark.parametrize("calibrate", [0, 30])
def test_held_out_windows_are_judged_by_the_targets_as_given(order, calibrate):
    X, y, weight = data()
    params = dict(eval_metric="mae", target_order=order, validation_fraction=0.3)
    # Only a quantile model takes ``calibrate``.
    quantile = dict(objective="quantile", quantiles=[0.5], eval_metric="pinball") if calibrate else {}
    est = model(**params | quantile).fit(X, y, sample_weight=weight, calibrate=calibrate)
    # The latest windows, before those of the calibration and the ones that overlap them.
    end = len(X) - (calibrate + 3 if calibrate else 0)
    rows = slice(end - round(end * 0.3), end)
    if calibrate:
        est._calibration = None  # Which shifts the forecasts after training.
    want = _metrics.score(est.eval_metric, est, {"X": X[rows]}, y[rows], weight[rows])
    assert est.n_rounds_ > 0
    assert min(est.evals_result_["eval"]) == pytest.approx(want, rel=1e-5)


def labels():
    X, y, weight = data()
    return X, np.digitize(np.nan_to_num(y), [0, 350]) - 1.0, weight


@pytest.mark.parametrize("strategy,name", each_once(("log_loss", "brier", "error_rate")))
def test_a_metric_of_classes_leaves_out_class_weights(strategy, name):
    X, y, weight = labels()
    y[::7] = np.nan
    params = dict(strategy=strategy, eval_metric=name, class_weight="balanced", normalize="mean")
    est = fitted(model(HBoostClassifier, **params), X, y, weight)
    assert_true(est, name, X, y, weight)


def test_a_metric_of_classes_ignores_the_objective():
    X, y, weight = labels()
    est = fitted(model(HBoostClassifier, objective="focal", eval_metric="log_loss"), X, y, weight)
    assert_true(est, "log_loss", X, y, weight)


@pytest.mark.parametrize("strategy,name", each_once(("log_loss", "brier")))
def test_a_metric_of_thresholds_is_that_of_the_fitted_model(strategy, name):
    X, y, weight = data()
    y[:, 0] = 0  # Which passes no threshold.
    y[:, 1] = 400  # Which is on one.
    params = dict(strategy=strategy, eval_metric=name, normalize="mean")
    est = fitted(model(HBoostExceedance, (400, -1, 3, 450), **params), X, y, weight)
    assert_true(est, name, X, y, weight)


def test_without_early_stopping_the_metric_only_changes_what_is_reported():
    X, y, weight = data()
    plain, measured = (
        fitted(model(eval_metric=m, early_stopping_rounds=0, normalize="mean"), X, y, weight) for m in (None, "mae")
    )
    np.testing.assert_array_equal(plain.predict(X), measured.predict(X))
    assert plain.evals_result_["train"] == measured.evals_result_["train"]
    assert measured.evals_result_["eval"][-1] == pytest.approx(scored("mae", measured, X, y, weight), rel=1e-5)


@pytest.mark.parametrize("strategy,name", each_once(NUMBERS))
def test_every_output_stops_on_its_part_of_the_metric(strategy, name):
    X, y, weight = data()
    params = dict(strategy=strategy, eval_metric=name, normalize="mean", early_stopping_per_output=True)
    est = fitted(model(**params), X, y, weight)
    assert est._kept_loss == pytest.approx(scored(name, est, X, y, weight), rel=1e-5)


@pytest.mark.parametrize("strategy,name", each_once(QUANTILE))
def test_every_quantile_stops_on_its_part_of_the_metric(strategy, name):
    X, y, weight = data()
    params = dict(objective="quantile", quantiles=LEVELS, strategy=strategy, early_stopping_per_output=True)
    est = fitted(model(eval_metric=name, target_order="ascending", chain_targets=False, **params), X, y, weight)
    assert est._kept_loss == pytest.approx(scored(name, est, X, y, weight), rel=1e-5)
    assert est.best_rounds_.shape == (2, len(LEVELS))


def test_every_target_of_classes_stops_on_its_part_of_the_metric():
    X, y, weight = labels()
    est = fitted(model(HBoostClassifier, eval_metric="brier", early_stopping_per_output=True), X, y, weight)
    assert est._kept_loss == pytest.approx(scored("brier", est, X, y, weight), rel=1e-5)


def test_crps_weighs_every_quantile_by_the_levels_it_stands_for():
    X, y, _ = data()
    est = model(objective="quantile", quantiles=LEVELS).fit(X, y)
    known = np.isfinite(y) & (y != -99999)
    error = (y - np.moveaxis(est.predict(X), -1, 0))[:, known].astype(float)
    q = np.array(LEVELS)[:, None]
    pinball = np.maximum(q * error, (q - 1) * error).mean(axis=1)
    want = 2 * (np.array([0.15, 0.225, 0.25, 0.225, 0.15]) @ pinball)
    assert _metrics.score("crps", est, {"X": X}, y, None) == pytest.approx(want, rel=1e-6)
    assert _metrics.names(est)[:2] == ("pinball", "crps")

    single = model(objective="quantile", quantiles=[0.3]).fit(X, y)
    got = {name: _metrics.score(name, single, {"X": X}, y, None) for name in QUANTILE}
    assert got["crps"] == pytest.approx(2 * got["pinball"])


@pytest.mark.parametrize(
    "estimator,valid",
    [
        (HBoost(eval_metric="pinball"), "'mae', 'mse', 'rmse', 'mape', 'smape', 'wape'"),
        (HBoost(objective="quantile", quantiles=[0.5], eval_metric="mae"), "'pinball', 'crps'"),
        (HBoostClassifier(eval_metric="mae"), "'log_loss', 'brier', 'error_rate'"),
        (HBoostExceedance([1], eval_metric="error_rate"), "'log_loss', 'brier'"),
        (HBoost(eval_metric=np.mean), "'mae'"),
        (HBoost(eval_metric="lost_revenue"), "'mae'"),
    ],
)
def test_a_metric_that_does_not_fit_the_model_is_refused(estimator, valid):
    X, y, _ = data()
    y = np.digitize(np.nan_to_num(y), [0]) if estimator._labels else y
    with pytest.raises(ValueError, match=f"eval_metric must be one of .*{valid}"):
        estimator.fit(X, y)


@pytest.mark.parametrize(
    "params,match",
    [(dict(strategy="recursive"), "recursive"), (dict(transform=(np.arcsinh, np.sinh)), "transform"),
     (dict(objective="bid"), "bid")],
)
def test_a_metric_that_could_not_be_true_is_refused(params, match):
    X, y, _ = data()
    with pytest.raises(ValueError, match=f"eval_metric .*{match}"):
        HBoost(eval_metric="mae", **params).fit(X, y)


def test_wape_cannot_stop_on_targets_that_are_all_zero():
    X, y, _ = data()
    with pytest.raises(ValueError, match="wape"):
        model(eval_metric="wape").fit(X, y, eval_set=(X, np.zeros_like(y)))


def test_a_saved_model_keeps_its_metric_and_an_older_one_has_none(tmp_path):
    X, y, _ = data()
    est = model(eval_metric="mae").fit(X, y)
    est.save(tmp_path / "model.json")
    assert HBoost.load(tmp_path / "model.json").eval_metric == "mae"
    assert pickle.loads(pickle.dumps(est)).eval_metric == "mae"
    state = model().fit(X, y).__getstate__()
    assert "eval_metric" not in state["_model"]
    del state["eval_metric"]
    old = HBoost.__new__(HBoost)
    old.__setstate__(state)
    assert old.eval_metric is None


def test_thief_models_stop_on_the_metric():
    X, y, _ = data()
    thief = Thief(model(eval_metric="mae"), [0, 0, 1, 1], period=4).fit(X, y)
    assert all(m.eval_metric == "mae" for m in thief.models_.values())


def tuned(estimator, space, **kwargs):
    X, y, weight = data()
    folds = [(np.arange(0, 150), np.arange(150, 200)), (np.arange(0, 200), np.arange(200, 250))]
    return tune(estimator, X, y, sample_weight=weight, method="grid", space=space, cv=folds, refit=False, **kwargs)


def test_tune_ranks_by_the_metric_of_the_model():
    space = {"objective": ["l2", "l1", "huber"], "balance_targets": [True, False]}
    result = tuned(model(eval_metric="mae"), space)
    assert result.best_score_ == min(t["score"] for t in result.trials_)
    assert list(result.trials_[0]["scores"]) == ["mae"]
    again = tuned(model(eval_metric="mae"), space, scoring="mae")
    assert [t["score"] for t in result.trials_] == pytest.approx([t["score"] for t in again.trials_], rel=1e-5)


def test_tune_gives_the_same_scores_with_reuse():
    space = {"learning_rate": [0.1, 0.3]}
    params = dict(eval_metric="mae", normalize="mean")
    want, got = (tuned(model(**params), space, reuse=reuse) for reuse in (False, True))
    assert [t["score"] for t in got.trials_] == [t["score"] for t in want.trials_]


def test_tune_takes_crps_as_scoring():
    est = model(objective="quantile", quantiles=[0.1, 0.9])
    result = tuned(est, {"learning_rate": [0.1, 0.3]}, scoring="crps")
    assert list(result.trials_[0]["scores"]) == ["crps"]


@pytest.mark.parametrize(
    "estimator,space",
    [
        (model(eval_metric="mae"), {"eval_metric": ["mae", "mse"]}),
        (model(), {"eval_metric": [None, "mse"]}),
        (model(eval_metric="mae"), {"missing": [None, -99999.0]}),
        (model(objective="quantile", quantiles=[0.5], eval_metric="crps"), {"quantiles": [(0.5,), (0.4,)]}),
    ],
)
def test_tune_refuses_to_compare_metrics_that_measure_different_things(estimator, space):
    with pytest.raises(ValueError, match="cannot be compared"):
        tuned(estimator, space)
