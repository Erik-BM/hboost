import sys
import time

import numpy as np
import pytest
from hboost import (
    HBoost,
    HBoostClassifier,
    HBoostExceedance,
    Thief,
    make_windows,
    rolling_origin_splits,
    tune,
)
from hboost._metrics import score
from hboost._tune import _spacing, _thinned
from hboost._windows import compact

model_selection = pytest.importorskip("sklearn.model_selection")
HORIZON = 6
FOLD = [(np.arange(200), np.arange(210, 300))]
LEAVES = {"max_leaves": [4, 8]}


def windows(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12, 2)).cumsum(axis=1)
    future = rng.normal(size=(n, HORIZON, 1))
    y = X[:, -1:, 0] + 2 * future[:, :, 0] + rng.normal(size=(n, HORIZON))
    return X, y, future


def small(**params):
    return HBoost(**{"n_estimators": 20, "max_leaves": 4, "learning_rate": 0.2} | params)


def scores(result):
    return [t["fold_scores"] for t in result.trials_]


@pytest.mark.parametrize("method", ["random", "tpe"])
def test_search_stays_within_the_space_and_starts_from_the_model(method):
    if method == "tpe":
        pytest.importorskip("optuna")
    X, y, future = windows()
    space = {
        "max_leaves": (3, 9),
        "lambda_l2": (0.01, 100.0, "log"),
        "subsample": (0.5, 1.0),
        "rolling_windows": [(), (3, 6)],
    }
    model = small()
    before = model.get_params()
    result = tune(model, X, y, X_future=future, method=method, n_trials=14, space=space, cv=2)
    assert len(result.trials_) == 14
    assert result.trials_[0]["params"] == {k: before[k] for k in space}
    for params in (t["params"] for t in result.trials_[1:]):
        assert isinstance(params["max_leaves"], int) and 3 <= params["max_leaves"] <= 9
        assert 0.01 <= params["lambda_l2"] <= 100
        assert 0.5 <= params["subsample"] <= 1
        assert params["rolling_windows"] in space["rolling_windows"]
    assert len({t["params"]["lambda_l2"] for t in result.trials_}) == 14
    assert result.best_score_ == min(t["score"] for t in result.trials_)
    assert model.get_params() == before and not hasattr(model, "_model")
    again = tune(model, X, y, X_future=future, method=method, n_trials=14, space=space, cv=2)
    assert scores(again) == scores(result)


@pytest.mark.parametrize(
    "own, given",
    [
        ({"lambda_l2": 0.5}, {"lambda_l2": (0, 9)}),
        ({"max_leaves": 4}, {"max_leaves": (8, 16)}),
        ({"max_leaves": 4}, {"max_leaves": [8, 16]}),
        ({"strategy": "step", "neighbors": (2, 0)}, {"neighbors": (0, 3)}),
        ({"rolling_windows": np.array([3, 6])}, {"rolling_windows": [[3, 6], [4]]}),
    ],
)
@pytest.mark.parametrize("method", ["random", "tpe"])
def test_the_model_may_lie_outside_the_space(method, own, given):
    if method == "tpe":
        pytest.importorskip("optuna")
    X, y, _ = windows()
    result = tune(small(**own), X, y, method=method, n_trials=3, space=given, cv=2, refit=False)
    assert len(result.trials_) == 3


def test_every_trial_keeps_the_columns_screening_of_the_model():
    X, y, future = windows()
    result = tune(small(colsample_gain=0.3), X, y, X_future=future, method="grid", space=LEAVES, cv=FOLD)
    assert result.best_model_.colsample_gain == 0.3
    space = {"colsample_gain": [0.2, 1.0]}
    result = tune(small(), X, y, X_future=future, method="grid", space=space, cv=FOLD)
    assert [t["params"]["colsample_gain"] for t in result.trials_] == [1.0, 0.2]


def test_grid_tries_every_combination_once():
    X, y, _ = windows()
    space = {"max_leaves": [4, 8], "colsample": [0.5, 1.0]}
    result = tune(small(), X, y, method="grid", space=space, cv=2)
    tried = [tuple(t["params"].values()) for t in result.trials_]
    assert tried[0] == (4, 1.0)
    assert sorted(tried) == [(4, 0.5), (4, 1.0), (8, 0.5), (8, 1.0)]


@pytest.mark.parametrize("model", [small(), small(grow_policy="symmetric"), small(max_leaves=0, max_depth=3)])
@pytest.mark.parametrize("method", ["random", "grid"])
def test_default_space_suits_the_model(model, method):
    X, y, _ = windows()
    result = tune(model, X, y, method=method, n_trials=3, cv=2, refit=False)
    size = "max_leaves" if model.grow_policy == "leafwise" and model.max_leaves else "max_depth"
    other = {"max_leaves": "max_depth", "max_depth": "max_leaves"}[size]
    assert len(result.trials_) == 3
    assert size in result.best_params_ and other not in result.best_params_


@pytest.mark.parametrize("stride, gap", [(1, HORIZON - 1), (2, 2), (HORIZON, 0)])
def test_default_split_is_that_of_sklearn_without_overlapping_targets(stride, gap):
    series = np.random.default_rng(0).normal(size=(200 * stride, 1)).cumsum(axis=0)
    w = make_windows(series, 12, HORIZON, stride=stride)

    def run(cv):
        return scores(tune(small(), w.X, w.y, method="grid", space=LEAVES, cv=cv, refit=False))

    assert run(None) == run(model_selection.TimeSeriesSplit(5, gap=gap))
    assert run(3) == run(model_selection.TimeSeriesSplit(3, gap=gap))
    assert run(None) != run(model_selection.TimeSeriesSplit(5, gap=gap + 1))


def test_a_table_has_no_overlap():
    X, y, _ = windows()
    X, y = X[:, -1], y[:, 0]
    default = tune(small(), X, y, method="grid", space=LEAVES)
    own = tune(small(), X, y, method="grid", space=LEAVES, cv=model_selection.TimeSeriesSplit(5))
    assert scores(default) == scores(own)
    assert default.best_model_.predict(X).shape == y.shape


def test_custom_splits_are_used_as_given():
    X, y, _ = windows()
    y = np.repeat(np.arange(len(y), dtype=float)[:, None], HORIZON, axis=1)
    seen = []

    def score(truth, forecast):
        seen.append((int(truth[0, 0]), int(truth[-1, 0])))
        assert np.shares_memory(truth, y)
        return np.abs(truth - forecast).mean()

    splits = rolling_origin_splits(len(X), n_splits=2, test_size=50, horizon=HORIZON)
    tune(small(), X, y, method="grid", space={"max_leaves": [4]}, cv=splits, scoring=score, refit=False)
    assert seen == [(200, 249), (250, 299)]

    seen.clear()
    mask = np.arange(len(X)) < 100
    tune(small(), X, y, method="grid", space={"max_leaves": [4]}, cv=[(mask, ~mask)], scoring=score)
    assert seen == [(100, 299)]


def test_a_budget_ends_a_trial_that_would_take_too_long():
    X, y, _ = windows()
    model = small(n_estimators=3, subsample=0.5, early_stopping_rounds=10**7)
    start = time.perf_counter()
    result = tune(model, X, y, method="grid", space={"n_estimators": [10**7]}, budget=1.0, cv=2)
    assert time.perf_counter() - start < 20
    assert [t["params"] for t in result.trials_] == [{"n_estimators": 3}]


def test_the_first_trial_always_finishes():
    X, y, _ = windows()
    result = tune(small(), X, y, method="random", budget=1e-6)
    assert len(result.trials_) == 1
    assert result.best_model_.predict(X).shape == y.shape


def test_best_parameters_give_the_best_model():
    X, y, future = windows()
    weight = np.random.default_rng(1).uniform(size=len(X))
    data = dict(X_future=future, sample_weight=weight)
    space = {"learning_rate": [0.05, 0.4], "max_leaves": [4, 8]}
    result = tune(small(), X, y, **data, method="grid", space=space, cv=2)
    best = min(result.trials_, key=lambda t: t["score"])
    assert result.best_params_ == best["params"] | {
        "n_estimators": round(np.mean(best["rounds"])),
        "early_stopping_rounds": 0,
    }
    again = small().set_params(**result.best_params_).fit(X, y, **data)
    np.testing.assert_array_equal(
        again.predict(X, X_future=future), result.best_model_.predict(X, X_future=future)
    )
    assert tune(small(), X, y, method="grid", space=LEAVES, cv=2, refit=False).best_model_ is None


def test_small_steps_get_more_rounds():
    X, y, _ = windows()
    result = tune(small(), X, y, method="grid", space={"learning_rate": [0.02]}, cv=2)
    assert max(result.trials_[0]["rounds"]) <= 20 < max(result.trials_[1]["rounds"]) <= 200


def replay(model, X, y, result, **weight):
    """The forecast that the only fold of the first trial was scored on."""
    (train, test), rounds = FOLD[0], result.trials_[0]["rounds"][0]
    model.set_params(n_estimators=rounds)
    return y[test], model.fit(X[train], y[train], **weight), X[test]


def first(model, X, y, scoring, **kwargs):
    space = {"max_leaves": [model.max_leaves]}
    return tune(model, X, y, method="grid", space=space, cv=FOLD, scoring=scoring, refit=False, **kwargs)


@pytest.mark.parametrize("weighted", [False, True])
def test_standard_metrics_of_numbers(weighted):
    X, y, _ = windows()
    y[205:230, 1], y[240, 2] = np.nan, -99999.0
    weight = np.random.default_rng(1).uniform(size=len(X)) if weighted else None
    names = ["mae", "mse", "rmse", "mape", "smape", "wape"]
    result = first(small(), X, y, names, sample_weight=weight)
    sub = {} if weight is None else {"sample_weight": weight[:200]}
    truth, model, inputs = replay(small(), X, y, result, **sub)
    known = np.isfinite(truth) & (truth != -99999)
    w = np.ones(len(truth)) if weight is None else weight[210:300]
    w = np.broadcast_to(w[:, None], truth.shape)[known]
    forecast, truth = model.predict(inputs)[known], truth[known]
    error = np.abs(truth - forecast)
    mean = lambda a: (a * w).sum() / w.sum()  # noqa: E731
    expected = {
        "mae": mean(error),
        "mse": mean(error**2),
        "rmse": mean(error**2) ** 0.5,
        "mape": mean(error / np.maximum(np.abs(truth), 1)),
        "smape": mean(2 * error / (np.abs(truth) + np.abs(forecast))),
        "wape": mean(error) / mean(np.abs(truth)),
    }
    assert result.trials_[0]["scores"] == pytest.approx(expected, rel=1e-5)
    assert result.best_score_ == result.trials_[0]["scores"]["mae"]


def test_pinball_metric():
    X, y, _ = windows()
    model = small(objective="quantile", quantiles=[0.1, 0.5, 0.8])
    result = first(model, X, y, "pinball")
    truth, model, inputs = replay(small(**model.get_params()), X, y, result)
    error, q = truth[..., None] - model.predict(inputs), np.array([0.1, 0.5, 0.8])
    assert result.best_score_ == pytest.approx(np.maximum(q * error, (q - 1) * error).mean(), rel=1e-5)
    with pytest.raises(ValueError, match="pinball"):
        first(small(objective="quantile", quantiles=[0.5]), X, y, "mae")


def test_metrics_of_classes():
    X, y, _ = windows()
    labels = np.array(["down", "flat", "up"])[np.digitize(y, [-1, 1])]
    model = HBoostClassifier(n_estimators=20, max_leaves=4)
    result = first(model, X, labels, ["log_loss", "brier", "error_rate"])
    truth, model, inputs = replay(HBoostClassifier(max_leaves=4), X, labels, result)
    p, own = model.predict_proba(inputs), truth[..., None] == model.classes_
    expected = {
        "log_loss": -np.log(p[own]).mean(),
        "brier": ((p - own) ** 2).sum(axis=-1).mean(),
        "error_rate": (model.predict(inputs) != truth).mean(),
    }
    assert result.trials_[0]["scores"] == pytest.approx(expected, rel=1e-5)


def test_a_class_that_early_folds_lack():
    X, _, _ = windows()
    y = np.random.default_rng(0).integers(0, 2, size=(len(X), HORIZON))
    y[-40:] = 2
    for scoring in (None, "log_loss", "error_rate"):
        result = tune(HBoostClassifier(n_estimators=5), X, y, method="grid", space=LEAVES, scoring=scoring)
        assert np.isfinite(result.best_score_)
    assert result.best_model_.classes_.tolist() == [0, 1, 2]
    assert "classes" not in result.best_params_


def test_metrics_of_thresholds():
    X, y, _ = windows()
    model = HBoostExceedance([-1, 2], n_estimators=20, max_leaves=4)
    result = first(model, X, y, ["brier", "log_loss"])
    truth, model, inputs = replay(HBoostExceedance([-1, 2], max_leaves=4), X, y, result)
    p, passed = model.predict(inputs).astype(float), np.stack([truth <= -1, truth >= 2], axis=-1)
    expected = {
        "brier": ((p - passed) ** 2).mean(),
        "log_loss": -np.log(np.where(passed, p, 1 - p)).mean(),
    }
    assert result.trials_[0]["scores"] == pytest.approx(expected, rel=1e-5)


def test_a_target_equal_to_a_threshold_passes_it_in_the_metrics_too():
    # Stored in single precision, 0.7 is a little less than the threshold.
    X, y = np.zeros((40, 4, 1)), np.resize(np.float32([0.7, 0.1, 0.1, 0.1]), 40)[:, None]
    model = HBoostExceedance([0.7], n_estimators=1).fit(X, y)
    np.testing.assert_allclose(model.predict(X), 0.25, atol=1e-3)
    assert score("brier", model, {"X": X}, y, None) == pytest.approx(0.25 * 0.75, abs=1e-3)


def test_the_default_score_is_the_loss_of_the_model_that_is_kept():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(300, 6, 1)), rng.normal(size=(300, 1))
    # Trees only fit noise here, and the first one may already make the forecast worse.
    given = dict(method="grid", space={"max_leaves": [4]}, cv=3, refit=False)
    for normalize in ("none", "mean"):
        model = small(learning_rate=1.0, min_samples_leaf=2, normalize=normalize)
        own, mse = (tune(model, X, y, scoring=how, **given) for how in (None, "mse"))
        assert 0 in own.trials_[0]["rounds"]
        np.testing.assert_allclose(scores(own), scores(mse), rtol=1e-5)


QUANTILES = dict(objective="quantile", quantiles=[0.1, 0.5, 0.9], early_stopping_rounds=5)


def test_tune_refits_every_quantile_with_its_own_rounds():
    X, y, _ = windows()
    model = small(n_estimators=40, early_stopping_per_output=True, **QUANTILES)
    result = tune(model, X, y, method="grid", space=LEAVES, cv=3)
    rounds = result.best_params_["rounds_per_output"]
    np.testing.assert_array_equal(result.best_model_.best_rounds_, rounds)
    best = min(result.trials_, key=lambda t: t["score"])
    assert np.shape(best["rounds_per_output"]) == (3, 1, 3)
    np.testing.assert_array_equal(rounds, np.rint(np.mean(best["rounds_per_output"], axis=0)))
    assert result.best_params_["n_estimators"] == max(np.max(rounds), 1)
    assert result.best_params_["early_stopping_rounds"] == 0
    again = small(**model.get_params()).set_params(**result.best_params_).fit(X, y)
    np.testing.assert_array_equal(again.predict(X), result.best_model_.predict(X))


def test_the_default_score_is_the_loss_of_every_output_at_its_own_round():
    X, y, _ = windows()
    model = small(n_estimators=40, early_stopping_per_output=True, **QUANTILES)
    given = dict(method="grid", space={"max_leaves": [4]}, cv=FOLD, refit=False)
    own, pinball = (tune(model, X, y, scoring=how, **given) for how in (None, "pinball"))
    assert len(set(np.ravel(own.trials_[0]["rounds_per_output"]))) > 1
    np.testing.assert_allclose(scores(own), scores(pinball), rtol=1e-6)


@pytest.mark.parametrize(
    "model, space",
    [
        (small(rounds_per_output=[[1] * 1]), None),
        (small(), {"rounds_per_output": [None, [[1]]]}),
    ],
)
def test_tune_refuses_rounds_per_output(model, space):
    X, y, _ = windows()
    with pytest.raises(ValueError, match="rounds_per_output"):
        tune(model, X, y, n_trials=1, space=space)


def test_the_first_score_is_minimised_and_the_others_reported():
    X, y, _ = windows()

    def low(truth, forecast):
        return float(forecast.mean())

    def run(scoring):
        return tune(small(), X, y, method="grid", space=LEAVES, cv=2, scoring=scoring, refit=False)

    both = run([low, "mae"])
    assert list(both.trials_[0]["scores"]) == ["low", "mae"]
    assert both.best_score_ == min(t["scores"]["low"] for t in both.trials_)
    assert both.best_score_ == run(low).best_score_
    named = run({"error": "mae", "a": lambda t, f: 1.0, "b": lambda t, f: 2.0})
    assert named.trials_[0]["scores"] == {"error": both.trials_[0]["scores"]["mae"], "a": 1, "b": 2}
    with pytest.raises(ValueError, match="same name"):
        run([lambda t, f: 1.0, lambda t, f: 2.0])


def test_losses_that_cannot_be_compared_need_a_metric():
    X, y, _ = windows()
    space = {"objective": ["l2", "l1"]}
    with pytest.raises(ValueError, match="scoring"):
        tune(small(), X, y, method="grid", space=space)
    result = tune(small(), X, y, method="grid", space=space, scoring="mae", cv=2)
    assert [t["params"]["objective"] for t in result.trials_] == ["l2", "l1"]
    # With several targets the loss is relative to what training starts from.
    two, space = np.stack([y, y], axis=-1), {"baseline": ["last"]}
    tune(small(), X, y, method="grid", space=space, cv=2)
    with pytest.raises(ValueError, match="scoring"):
        tune(small(), X, two, method="grid", space=space)


def test_a_score_that_is_no_number():
    X, y, _ = windows()
    with pytest.raises(ValueError, match="nan"):
        tune(small(), X, y, method="grid", space=LEAVES, scoring=lambda t, f: np.nan)
    calls = []

    def fails_later(truth, forecast):
        calls.append(1)
        return 1.0 if len(calls) == 1 else np.nan

    result = tune(small(), X, y, method="grid", space=LEAVES, cv=FOLD, scoring=fails_later)
    assert [t["score"] for t in result.trials_] == [1.0, np.inf]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "n_trials"),
        ({"n_trials": 0}, "n_trials"),
        ({"budget": -1}, "budget"),
        ({"method": "magic", "n_trials": 1}, "method"),
        ({"method": "grid", "space": {"max_leaves": (3, 9)}}, "list"),
        ({"n_trials": 1, "space": {}}, "space"),
        ({"n_trials": 1, "space": {"leaves": [3]}}, "leaves"),
        ({"n_trials": 1, "space": {"max_leaves": []}}, "max_leaves"),
        ({"n_trials": 1, "space": {"max_leaves": (9, 3)}}, "max_leaves"),
        ({"n_trials": 1, "space": {"lambda_l2": (0.0, 3.0, "log")}}, "lambda_l2"),
        ({"n_trials": 1, "space": {"early_stopping_rounds": [3]}}, "early_stopping_rounds"),
        ({"n_trials": 1, "scoring": "accuracy"}, "mae"),
        ({"n_trials": 1, "scoring": []}, "scoring"),
        ({"n_trials": 1, "cv": []}, "cv"),
        ({"n_trials": 1, "cv": [([], [1])]}, "cv"),
    ],
)
def test_wrong_arguments(kwargs, message):
    X, y, _ = windows()
    with pytest.raises(ValueError, match=message):
        tune(small(), X, y, **{"method": "random"} | kwargs)


def test_combined_models_are_not_tuned():
    X, y, _ = windows()
    with pytest.raises(TypeError, match="Thief"):
        tune(Thief(small(), [0] * HORIZON), X, y, n_trials=1)


def test_missing_packages(monkeypatch):
    X, y, _ = windows()
    monkeypatch.setitem(sys.modules, "optuna", None)
    with pytest.raises(ImportError, match="pip install optuna"):
        tune(small(), X, y, n_trials=1)
    tune(small(), X, y, method="random", n_trials=1)
    monkeypatch.setitem(sys.modules, "sklearn.model_selection", None)
    with pytest.raises(ImportError, match="pip install scikit-learn"):
        tune(small(), X, y, method="random", n_trials=1)
    tune(small(), X, y, method="random", n_trials=1, cv=FOLD)


def test_verbose_prints_every_trial(capsys):
    X, y, _ = windows()
    tune(small(), X, y, method="grid", space=LEAVES, cv=2, verbose=True)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and "max_leaves" in lines[1]


def test_metrics_skip_the_same_targets_as_training():
    X, y, _ = windows()
    y = y.astype(np.float32)
    y[::7, 0] = -999.9  # Not the same number in float32 as in float64.
    data = X, y
    result = tune(small(missing=-999.9), *data, method="random", n_trials=1, scoring="mae", cv=FOLD)
    gaps = np.where(y == np.float32(-999.9), np.nan, y)
    want = tune(small(), X, gaps, method="random", n_trials=1, scoring="mae", cv=FOLD)
    assert result.best_score_ == want.best_score_


@pytest.mark.parametrize("screen, k", [(0.2, 5), (0.1, 11), (0.05, 23), (1 / 11, 11), (0.01, 101)])
def test_windows_are_spaced_so_that_hours_and_weekdays_stay_mixed(screen, k):
    assert _spacing(screen) == k


def test_thinned_windows_still_share_the_series():
    series = np.random.default_rng(0).normal(size=(500, 2))
    w = make_windows(series, 48, HORIZON)
    X = w.X[_thinned(slice(3, 300), 11, None)]
    assert len(X) == 27 and np.shares_memory(X, series)
    np.testing.assert_array_equal(w.X[_thinned(np.arange(3, 300), 11, None)], X)
    stride = compact(w.X[_thinned(slice(3, 300), 11, None)])[4]
    assert stride == 11 < 48
    assert len(w.X[_thinned(slice(3, 5), 11, None)]) == 1


def test_a_table_is_thinned_to_random_rows_in_order():
    rows = _thinned(slice(100, 400), 11, np.random.default_rng(0))
    assert len(rows) == 28 and (np.diff(rows) > 0).all() and rows[0] >= 100 and rows[-1] < 400
    assert len(set(np.diff(rows))) > 1
    assert len(_thinned(np.arange(3), 11, np.random.default_rng(0))) == 1


def fits(monkeypatch):
    """The number of training windows and the parameters of every fit."""
    seen, fit = [], HBoost.fit

    def spy(self, X, *args, **kwargs):
        seen.append((len(X), self.get_params()))
        return fit(self, X, *args, **kwargs)

    monkeypatch.setattr(HBoost, "fit", spy)
    return seen


SCALED = dict(min_samples_leaf=40, min_leaf_weight=5.0, lambda_l1=2.0, lambda_l2=3.0, min_split_gain=1.0)


def test_sums_over_rows_are_scaled_for_the_screening_fits_only(monkeypatch):
    X, y, _ = windows()
    seen = fits(monkeypatch)
    model = small(**SCALED, subsample=0.5, subsample_block=44)
    space = {"min_samples_leaf": [40, 3]}
    result = tune(model, X, y, method="grid", space=space, cv=FOLD, screen=0.1, finalists=1, refit=False)
    assert [n for n, _ in seen] == [19, 19, 200]
    first, second, full = (params for _, params in seen)
    for name, value in SCALED.items():
        if name != "min_samples_leaf":
            assert first[name] == second[name] == pytest.approx(value / 11)
        assert full[name] == (value if name != "min_samples_leaf" else result.best_params_[name])
    assert (first["min_samples_leaf"], second["min_samples_leaf"]) == (4, 1)
    assert (first["subsample_block"], full["subsample_block"]) == (4, 44)
    assert [t["params"] for t in result.trials_[:2]] == [{"min_samples_leaf": 40}, {"min_samples_leaf": 3}]


def few_windows(truth, forecast):
    """Lower in screening, where there are fewer test windows."""
    return float(len(truth) + forecast.std())


def test_only_a_full_run_can_win():
    X, y, _ = windows()
    result = tune(small(), X, y, method="grid", space=LEAVES, cv=FOLD, scoring=few_windows, screen=0.2, finalists=1)
    assert [t["share"] for t in result.trials_] == [0.2, 0.2, 1.0]
    full = result.trials_[-1]
    assert result.best_score_ == full["score"] > max(t["score"] for t in result.trials_[:-1])
    assert result.best_params_["n_estimators"] == round(np.mean(full["rounds"]))
    assert full["params"] == min(result.trials_[:-1], key=lambda t: t["score"])["params"]


def test_the_finalists_are_the_best_of_different_parameters():
    X, y, _ = windows()
    space = {"max_leaves": [4, 8, 16]}
    result = tune(small(), X, y, method="random", n_trials=9, space=space, cv=2, screen=0.2, finalists=10)
    screened, full = result.trials_[:9], result.trials_[9:]
    assert all(t["share"] == 0.2 for t in screened) and all(t["share"] == 1.0 for t in full)
    order = [t["params"]["max_leaves"] for t in sorted(screened, key=lambda t: t["score"])]
    assert [t["params"]["max_leaves"] for t in full] == list(dict.fromkeys(order))
    assert len(full) == 3


@pytest.mark.parametrize("method", ["random", "tpe"])
def test_staged_search_repeats_with_the_seed_and_learns_only_from_screening(method):
    if method == "tpe":
        pytest.importorskip("optuna")
    X, y, _ = windows()
    X, y = X[:, -1], y[:, 0]  # A table, whose rows are drawn.

    def run(finalists):
        given = dict(method=method, n_trials=14, space={"lambda_l2": (0.01, 100.0, "log")}, cv=2)
        return tune(small(), X, y, screen=0.2, finalists=finalists, **given)

    one, again, five = run(1), run(1), run(5)
    assert scores(one) == scores(again) and one.best_params_ == again.best_params_
    assert scores(one)[:14] == scores(five)[:14] and len(five.trials_) == 19


def test_without_screen_every_trial_runs_on_everything():
    X, y, _ = windows()
    result = tune(small(), X, y, method="grid", space=LEAVES, cv=2, finalists=1)
    assert [t["share"] for t in result.trials_] == [1.0, 1.0]
    assert scores(result) == scores(tune(small(), X, y, method="grid", space=LEAVES, cv=2, screen=None))


def test_a_tiny_budget_still_gives_one_full_run():
    X, y, _ = windows()
    result = tune(small(), X, y, method="random", budget=1e-6, screen=0.1)
    assert [t["share"] for t in result.trials_] == [1 / 11, 1.0]
    assert result.best_model_.predict(X).shape == y.shape


def test_screening_ends_at_half_the_budget(monkeypatch):
    X, y, _ = windows()
    now = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])

    def slow(truth, forecast):  # A run takes one second per split.
        now[0] += 1.0
        return float(forecast.std())

    given = dict(method="random", cv=FOLD, scoring=slow, screen=0.2, refit=False)
    result = tune(small(), X, y, budget=10.0, **given)
    assert [t["share"] for t in result.trials_] == [0.2] * 5 + [1.0] * 5


def test_a_finalist_that_the_budget_ends_does_not_count(monkeypatch):
    X, y, _ = windows()
    now = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])

    def slow(truth, forecast):  # A run takes one second per split.
        now[0] += 1.0
        return float(forecast.std())

    given = dict(method="random", cv=FOLD * 2, scoring=slow, screen=0.2, refit=False)
    result = tune(small(), X, y, budget=11.0, **given)
    assert [t["share"] for t in result.trials_] == [0.2] * 3 + [1.0] * 2


def test_screening_without_any_finite_score_is_an_error():
    X, y, _ = windows()

    def never(truth, forecast):
        return np.nan if len(truth) < 50 else 1.0

    with pytest.raises(ValueError, match="screened.*nan"):
        tune(small(), X, y, method="grid", space=LEAVES, cv=FOLD, scoring=never, screen=0.2)
    with pytest.raises(ValueError, match="finalist.*nan"):
        given = dict(method="grid", space=LEAVES, cv=FOLD, screen=0.2)
        tune(small(), X, y, scoring=lambda t, f: np.nan if len(t) > 50 else 1.0, **given)


@pytest.mark.parametrize("method", ["grid", "tpe"])
def test_the_model_may_fail_in_screening_if_others_do_not(method):
    if method == "tpe":
        pytest.importorskip("optuna")
    X, y, _ = windows()
    calls = []

    def first_fails(truth, forecast):
        calls.append(1)
        return np.nan if len(calls) == 1 else 1.0

    space = {"max_leaves": [4, 8]}
    result = tune(small(), X, y, method=method, n_trials=12 if method == "tpe" else None, space=space, cv=FOLD,
                  scoring=first_fails, screen=0.2)
    assert result.trials_[0]["score"] == np.inf and result.best_score_ == 1.0


def test_a_target_that_screening_leaves_without_data_names_screen():
    X, y, _ = windows()
    y = np.stack([y, y], axis=-1)
    y[200:, :, 1] = np.nan
    y[298, :, 1] = 0.0  # Only in a window that thinning leaves out.
    model = small(early_stopping_per_output=True)
    given = dict(method="grid", space=LEAVES, cv=[(np.arange(200), np.arange(200, 300))], scoring="mae")
    tune(model, X, y, **given)
    with pytest.raises(ValueError, match="screen"):
        tune(model, X, y, screen=0.1, **given)


def test_staged_search_takes_the_rounds_of_every_output_from_full_runs():
    X, y, _ = windows()
    model = small(n_estimators=40, early_stopping_per_output=True, **QUANTILES)
    result = tune(model, X, y, method="grid", space=LEAVES, cv=3, screen=0.2, finalists=1)
    full = result.trials_[-1]
    assert full["share"] == 1.0
    np.testing.assert_array_equal(
        result.best_params_["rounds_per_output"], np.rint(np.mean(full["rounds_per_output"], axis=0))
    )
    np.testing.assert_array_equal(result.best_model_.best_rounds_, result.best_params_["rounds_per_output"])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"screen": 0.0}, "screen"),
        ({"screen": 0.3}, "screen"),
        ({"screen": -0.1}, "screen"),
        ({"screen": "auto"}, "screen"),
        ({"screen": 0.1, "finalists": 0}, "finalists"),
        ({"finalists": 1.5}, "finalists"),
    ],
)
def test_wrong_arguments_of_staged_search(kwargs, message):
    X, y, _ = windows()
    with pytest.raises(ValueError, match=message):
        tune(small(), X, y, method="random", n_trials=1, **kwargs)
