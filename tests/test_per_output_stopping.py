import numpy as np
import pytest

from hboost import HBoost, HBoostClassifier, Thief

SMALL = dict(learning_rate=0.3, max_leaves=7, min_samples_leaf=5, seed=1)


def data(seed=0, n=300):
    """Two targets: the first is noise, which stops early, the second is easy, which does not."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6, 2)).astype(np.float32)
    easy = np.stack([X[:, -1, 1] + X[:, -2, 1], X[:, -1, 1], X[:, -3, 1]], 1)
    return X, np.stack([rng.normal(size=(n, 3)), easy], 2).astype(np.float32)


def stopped(**params):
    X, y = data()
    ex, ey = data(1)
    return HBoost(early_stopping_rounds=5, early_stopping_per_output=True, **SMALL | params).fit(
        X, y, eval_set=(ex, ey)
    ), ex


@pytest.mark.parametrize("strategy", ["trajectory", "step", "causal"])
def test_every_target_forecasts_as_if_training_had_ended_at_its_best_round(strategy):
    model, ex = stopped(strategy=strategy, n_estimators=80)
    best = model.best_rounds_
    assert best.shape == (2, 1)
    assert best[0, 0] < best[1, 0] == model.n_rounds_
    for k in range(2):
        cut = HBoost(strategy=strategy, n_estimators=max(int(best[k, 0]), 1), **SMALL).fit(*data())
        if best[k, 0] > 0:
            np.testing.assert_array_equal(model.predict(ex)[..., k], cut.predict(ex)[..., k])


def test_every_quantile_has_a_best_round_of_its_own():
    model, ex = stopped(objective="quantile", quantiles=[0.1, 0.5, 0.9], n_estimators=80)
    assert model.best_rounds_.shape == (2, 3)
    assert model.n_rounds_ == model.best_rounds_.max()
    assert model.predict(ex).shape == (300, 3, 2, 3)


def test_classes_share_the_best_round_of_their_target():
    X, y = data()
    ex, ey = data(1)
    model = HBoostClassifier(n_estimators=40, early_stopping_rounds=5, early_stopping_per_output=True, **SMALL)
    model.fit(X, y > 0, eval_set=(ex, ey > 0))
    assert model.best_rounds_.shape == (2, 1)


def test_best_rounds_survive_saving(tmp_path):
    model, ex = stopped(n_estimators=40)
    model.save(tmp_path / "model.json")
    loaded = HBoost.load(tmp_path / "model.json")
    np.testing.assert_array_equal(loaded.best_rounds_, model.best_rounds_)
    np.testing.assert_array_equal(loaded.predict(ex), model.predict(ex))


def test_without_the_parameter_there_are_no_best_rounds():
    assert HBoost(n_estimators=2).fit(*data()).best_rounds_ is None


@pytest.mark.parametrize(
    "params, message",
    [
        (dict(strategy="step", neighbors=1), "neighbors"),
        (dict(target_order="ascending"), "chain"),
    ],
)
def test_settings_that_tie_the_outputs_together_are_refused(params, message):
    with pytest.raises(ValueError, match=message):
        stopped(n_estimators=5, **params)


def test_every_target_needs_evaluation_data():
    X, y = data()
    ex, ey = data(1)
    ey[..., 0] = np.nan
    with pytest.raises(ValueError, match="every target"):
        HBoost(early_stopping_rounds=5, early_stopping_per_output=True).fit(X, y, eval_set=(ex, ey))


@pytest.mark.parametrize("strategy", ["trajectory", "step", "causal", "recursive"])
def test_a_refit_with_the_best_rounds_is_the_model_that_early_stopping_kept(strategy):
    kept, ex = stopped(strategy=strategy, n_estimators=80)
    X, y = data()
    eval_set = data(1)
    again = HBoost(strategy=strategy, n_estimators=80, rounds_per_output=kept.best_rounds_, **SMALL)
    again.fit(X, y, eval_set=eval_set)
    np.testing.assert_array_equal(again.best_rounds_, kept.best_rounds_)
    assert again.n_rounds_ == kept.n_rounds_
    np.testing.assert_array_equal(again.predict(ex), kept.predict(ex))


def test_classes_refit_with_the_best_rounds_of_their_targets():
    X, y = data()
    ex, ey = data(1)
    eval_set = (ex, ey > 0)
    params = dict(n_estimators=40, **SMALL)
    kept = HBoostClassifier(early_stopping_rounds=5, early_stopping_per_output=True, **params)
    kept.fit(X, y > 0, eval_set=eval_set)
    again = HBoostClassifier(rounds_per_output=kept.best_rounds_, **params).fit(X, y > 0, eval_set=eval_set)
    np.testing.assert_array_equal(again.best_rounds_, kept.best_rounds_)
    np.testing.assert_array_equal(again.predict_proba(ex), kept.predict_proba(ex))


def test_an_output_with_no_rounds_keeps_its_start():
    X, y = data()
    model = HBoost(n_estimators=20, rounds_per_output=[[0], [3]], **SMALL).fit(X, y)
    start = HBoost(n_estimators=0, **SMALL).fit(X, y).predict(X)
    np.testing.assert_array_equal(model.predict(X)[..., 0], start[..., 0])
    assert not np.array_equal(model.predict(X)[..., 1], start[..., 1])
    np.testing.assert_array_equal(model.best_rounds_, [[0], [3]])
    assert model.n_rounds_ == 3
    none = HBoost(n_estimators=20, rounds_per_output=[[0], [0]], **SMALL).fit(X, y)
    assert none.n_rounds_ == 0
    np.testing.assert_array_equal(none.predict(X), start)


def test_rounds_beyond_n_estimators_are_cut_to_it():
    model = HBoost(n_estimators=4, rounds_per_output=[[2], [9]], **SMALL).fit(*data())
    np.testing.assert_array_equal(model.best_rounds_, [[2], [4]])
    assert model.n_rounds_ == 4


def test_rounds_per_output_survive_saving(tmp_path):
    X, y = data()
    model = HBoost(n_estimators=20, rounds_per_output=np.array([[2], [5]]), **SMALL).fit(X, y)
    model.save(tmp_path / "model.json")
    loaded = HBoost.load(tmp_path / "model.json")
    np.testing.assert_array_equal(loaded.best_rounds_, [[2], [5]])
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    np.testing.assert_array_equal(loaded.fit(X, y).predict(X), model.predict(X))


@pytest.mark.parametrize(
    "params, fit, message",
    [
        (dict(rounds_per_output=[1, 2]), {}, "shape"),
        (dict(rounds_per_output=[[1, 2], [3, 4]]), {}, "shape"),
        (dict(rounds_per_output=[[1]]), {}, "shape"),
        (dict(rounds_per_output=[[1], [2, 3]]), {}, "shape"),
        (dict(rounds_per_output=[[-1], [2]]), {}, "whole numbers"),
        (dict(rounds_per_output=[[1.5], [2]]), {}, "whole numbers"),
        (dict(rounds_per_output=[[np.nan], [2]]), {}, "whole numbers"),
        (dict(early_stopping_rounds=5), {}, "early_stopping_rounds"),
        (dict(strategy="step", neighbors=1), {}, "neighbors"),
        (dict(target_order="ascending"), {}, "chain"),
        (dict(drop_rate=0.1), {}, "drop_rate"),
        ({}, dict(budget=1.0), "budget"),
    ],
)
def test_what_rounds_per_output_cannot_be_used_with_is_refused(params, fit, message):
    model = HBoost(**{"n_estimators": 5, "rounds_per_output": [[1], [2]]} | params)
    with pytest.raises(ValueError, match=message):
        model.fit(*data(), **fit)


def test_thief_takes_rounds_per_output_only_for_its_levels():
    X, y = np.random.default_rng(0).normal(size=(2, 200, 6, 1)).astype(np.float32)
    model = HBoost(n_estimators=6, **SMALL)
    given = Thief(model, list("aaabbb"), period=6, levels={"blocks": {"rounds_per_output": [[2], [4]]}}).fit(X, y)
    assert given.models_["blocks"].best_rounds_.tolist() == [[2], [4]]
    with pytest.raises(ValueError, match="in levels"):
        Thief(HBoost(rounds_per_output=[[5]]), list("aaabbb"), period=6).fit(X, y)
