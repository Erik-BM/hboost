import numpy as np
import pytest

from hboost import HBoost, HBoostClassifier


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6, 2)).astype(np.float32)
    y = X[:, -3:, 0] + 0.5 * X[:, -3:, 1] + 0.3 * rng.normal(size=(400, 3))
    return X, y.astype(np.float32)


def _fit(**params):
    X, y = _data()
    return HBoost(n_estimators=40, learning_rate=0.2, **params).fit(X, y).predict(X)


def test_dropout_is_off_by_default_and_changes_forecasts_when_on():
    np.testing.assert_array_equal(_fit(), _fit(drop_rate=0.0))
    assert not np.array_equal(_fit(), _fit(drop_rate=0.2))


def test_a_model_with_dropout_is_saved_and_explained(tmp_path):
    X, y = _data()
    model = HBoost(n_estimators=20, drop_rate=0.3, early_stopping_rounds=5).fit(X, y)
    model.save(tmp_path / "model.json")
    np.testing.assert_array_equal(HBoost.load(tmp_path / "model.json").predict(X), model.predict(X))
    e = model.explain(X[:5])
    np.testing.assert_allclose(e.base + e.values.sum(axis=-1), model.predict(X[:5]), atol=1e-4)


def test_classifiers_drop_trees_too():
    X, y = _data()
    model = HBoostClassifier(n_estimators=20, drop_rate=0.3).fit(X, (y > 0).astype(int))
    assert (model.predict(X) == (y > 0)).mean() > 0.8


@pytest.mark.parametrize(
    "params, name",
    [
        ({"neighbors": 1, "strategy": "step"}, "neighbors"),
        ({"nonnegative_gaps": True}, "gaps"),
        ({"early_stopping_per_output": True, "early_stopping_rounds": 5}, "per_output"),
    ],
)
def test_dropout_refuses_what_it_cannot_undo(params, name):
    X, y = _data()
    y = np.stack([y, y + 1], axis=2) if "nonnegative_gaps" in params else y
    with pytest.raises(ValueError, match=name):
        HBoost(drop_rate=0.1, **params).fit(X, y)
