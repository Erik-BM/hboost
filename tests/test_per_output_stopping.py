import numpy as np
import pytest

from hboost import HBoost, HBoostClassifier, tune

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


def test_tune_refuses_it():
    with pytest.raises(ValueError, match="early_stopping_per_output"):
        tune(HBoost(early_stopping_rounds=5, early_stopping_per_output=True), *data(), n_trials=1)
