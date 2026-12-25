"""Plain tables, and what else a model needs to stand in for CatBoost, XGBoost or LightGBM."""

import json
import pickle

import numpy as np
import pytest
from hboost import HBoost, HBoostClassifier, Thief

SMALL = dict(n_estimators=60, learning_rate=0.1, max_leaves=8)


@pytest.fixture(scope="module")
def table():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, 4))
    return X, 3 * np.sign(X[:, 1]) + X[:, 2] + 0.1 * rng.normal(size=800)


def test_a_table_is_a_window_of_one_step(table):
    X, y = table
    flat = HBoost(**SMALL).fit(X, y)
    windows = HBoost(**SMALL).fit(X[:, None], y[:, None])
    assert flat.predict(X).shape == (800,)
    np.testing.assert_array_equal(flat.predict(X), windows.predict(X[:, None])[:, 0])
    assert np.mean((flat.predict(X) - y) ** 2) < 0.1


def test_output_keeps_the_layout_of_a_table(table):
    X, y = table
    both = np.stack([y, 5 - y], axis=1)
    pred = HBoost(**SMALL).fit(X, both).predict(X[:7])
    assert pred.shape == (7, 2)
    assert np.abs(pred.sum(axis=1) - 5).max() < 0.5
    q = HBoost(objective="quantile", quantiles=[0.1, 0.5, 0.9], **SMALL)
    assert q.fit(X, y).predict(X[:7]).shape == (7, 3)
    assert q.fit(X, both).predict(X[:7]).shape == (7, 2, 3)


def test_tables_survive_saving_and_hold_out_their_last_rows(table, tmp_path):
    X, y = table
    model = HBoost(early_stopping_rounds=5, **SMALL).fit(X, y)
    assert (model.n_train_, model.n_validation_) == (720, 80)
    model.save(tmp_path / "m.json")
    for copy in (HBoost.load(tmp_path / "m.json"), pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(copy.predict(X), model.predict(X))
        np.testing.assert_array_equal(copy.feature_importances_, model.feature_importances_)


def test_tables_and_windows_do_not_mix(table):
    X, y = table
    model = HBoost(**SMALL).fit(X, y)
    with pytest.raises(ValueError, match="table"):
        model.predict(X[:, None])
    with pytest.raises(ValueError, match="table"):
        HBoost(**SMALL).fit(X[:, None], y[:, None]).predict(X)
    with pytest.raises(ValueError, match="X_future"):
        HBoost(**SMALL).fit(X, y, X_future=X[:, None])
    with pytest.raises(ValueError, match="normalize"):
        HBoost(normalize="mean", **SMALL).fit(X, y)
    with pytest.raises(ValueError, match="table"):
        HBoost(**SMALL).fit(X, y, eval_set=(X[:, None], y[:, None]))


def test_importances_come_as_one_number_per_input(table):
    X, y = table
    share = HBoost(**SMALL).fit(X, y).feature_importances_
    assert share.shape == (4,)
    assert share.sum() == pytest.approx(1)
    assert list(np.argsort(share)[-2:]) == [2, 1]
    # Lags of a feature count together, future features come last.
    rng = np.random.default_rng(1)
    W, F = rng.normal(size=(300, 5, 2)), rng.normal(size=(300, 3, 1))
    target = W[:, -1, :1] + W[:, -3, :1] + 2 * F[:, :, 0]
    share = HBoost(strategy="step", **SMALL).fit(W, target, X_future=F).feature_importances_
    assert share.shape == (3,)
    assert share[1] < 0.1 < share[0] < share[2]
    assert not hasattr(HBoost(), "feature_importances_")
    assert (HBoost(**SMALL).fit(X, np.ones(800)).feature_importances_ == 0).all()


def test_importances_of_encoded_and_normalised_inputs_stay_with_their_feature():
    rng = np.random.default_rng(2)
    W = rng.normal(size=(400, 6, 2))
    W[:, :, 1] = rng.integers(0, 4, size=(400, 6))
    y = 3.0 * (W[:, -1:, 1] == 2) + 0.01 * W[:, -1:, 0]
    for extra in (dict(categorical=[1]), dict(categorical=[1], normalize="mean")):
        share = HBoost(**extra, **SMALL).fit(W, y).feature_importances_
        assert share.shape == (2,)
        assert share[1] > 0.5


def test_mape_favours_small_targets():
    X = np.zeros((3, 1))
    y = np.array([0.5, 100.0, 100.0])
    assert HBoost(objective="l1").fit(X, y).predict(X)[0] == 100
    assert HBoost(objective="mape").fit(X, y).predict(X)[0] == 0.5


def test_mape_is_refused_where_the_size_of_the_target_is_lost():
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(50, 24, 1)), rng.normal(size=(50, 24))
    with pytest.raises(ValueError, match="mape"):
        HBoost(objective="mape", normalize="mean").fit(X, y)
    with pytest.raises(ValueError, match="mape"):
        Thief(HBoost(objective="mape"), blocks=[0] * 12 + [1] * 12).fit(X, y)


@pytest.mark.parametrize(
    "setting",
    [
        dict(grow_policy="symmetric", max_depth=3),
        dict(lambda_l1=20.0),
        dict(min_leaf_weight=150.0),
        dict(colsample_split=0.5),
        dict(random_strength=3.0),
        dict(bagging_temperature=1.0),
        dict(max_leaves=0, max_depth=5),
    ],
)
def test_settings_reach_the_core(table, setting):
    X, y = table
    plain = HBoost(**SMALL).fit(X, y).predict(X)
    model = HBoost(**SMALL | setting).fit(X, y)
    assert np.abs(model.predict(X) - plain).max() > 1e-3
    assert np.mean((model.predict(X) - y) ** 2) < 1


def test_the_number_of_threads_does_not_change_the_model(table):
    X, y = table
    want = HBoost(**SMALL).fit(X, y).predict(X)
    for n_jobs in (1, 2, -1):
        np.testing.assert_array_equal(HBoost(n_jobs=n_jobs, **SMALL).fit(X, y).predict(X), want)
    with pytest.raises(ValueError, match="n_jobs"):
        HBoost(n_jobs=-3, **SMALL).fit(X, y)


def test_training_from_a_forecast_learns_what_it_lacks(table):
    X, y = table
    start = 50 * X[:, 3]
    model = HBoost(**SMALL).fit(X, y + start, init_score=start)
    pred = model.predict(X, init_score=start)
    assert np.mean((pred - y - start) ** 2) < 0.1
    assert model.feature_importances_[3] < 0.05
    with pytest.raises(ValueError, match="starting values"):
        model.predict(X)
    with pytest.raises(ValueError, match="init_score"):
        model.predict(X, init_score=start[:, None])
    with pytest.raises(ValueError, match="finite"):
        model.predict(X, init_score=np.full(800, np.nan))


def test_starting_values_follow_early_stopping_and_eval_sets(table):
    X, y = table
    start = 50 * X[:, 3]
    kwargs = dict(early_stopping_rounds=5, **SMALL)
    model = HBoost(**kwargs).fit(X, y + start, init_score=start)
    assert min(model.evals_result_["eval"]) < 0.3
    cut = slice(0, 600), slice(600, 800)
    parts = [(X[c], (y + start)[c], start[c]) for c in cut]
    (tx, ty, ts), (ex, ey, es) = parts
    model = HBoost(**kwargs).fit(tx, ty, init_score=ts, eval_set=(ex, ey, None, None, es))
    assert min(model.evals_result_["eval"]) < 0.3
    with pytest.raises(ValueError, match="starting values"):
        HBoost(**kwargs).fit(tx, ty, init_score=ts, eval_set=(ex, ey))


def test_starting_values_are_in_the_units_of_the_target():
    rng = np.random.default_rng(4)
    X = np.cumsum(rng.normal(size=(300, 12, 2)), axis=1)
    y = X[:, -1:, :1] + np.sign(X[:, -1:, 1:]) * np.ones((1, 3, 1))
    start = np.repeat(X[:, -1:, :1], 3, axis=1)
    for extra in (
        {},
        dict(normalize="mean"),
        dict(transform=(np.arcsinh, np.sinh)),
        dict(strategy="step"),
        dict(strategy="causal"),
    ):
        model = HBoost(**extra, **SMALL).fit(X, y, init_score=start)
        assert np.mean((model.predict(X, init_score=start) - y) ** 2) < 0.2, extra
    q = HBoost(objective="quantile", quantiles=[0.2, 0.8], normalize="median", **SMALL)
    start = np.repeat(start[..., None], 2, axis=3)
    pred = q.fit(X, y, init_score=start).predict(X, init_score=start)
    assert pred.shape == (300, 3, 1, 2)
    assert np.abs(pred - y[..., None]).mean() < 0.6


def test_classes_start_from_logarithms_of_probabilities(table):
    X, _ = table
    rng = np.random.default_rng(5)
    p = np.clip(1 / (1 + np.exp(-3 * X[:, 0])), 1e-6, 1 - 1e-6)
    y = (rng.random(800) < p).astype(int)
    start = np.log(np.stack([1 - p, p], axis=1))
    model = HBoostClassifier(**SMALL).fit(X[:, 1:], y, init_score=start)
    pred = model.predict_proba(X[:, 1:], init_score=start)
    assert pred.shape == (800, 2)
    # The other inputs know nothing about the classes, so only the start can tell.
    alone = HBoostClassifier(**SMALL).fit(X[:, 1:], y).predict_proba(X[:, 1:])
    assert np.abs(pred - np.exp(start)).mean() < 0.5 * np.abs(alone - np.exp(start)).mean()
    assert (model.predict(X[:, 1:], init_score=start) == pred.argmax(axis=1)).all()


def test_classes_can_be_declared(table, tmp_path):
    X, y = table
    labels = np.where(y > 0, "up", "down")
    model = HBoostClassifier(classes=["up", "none", "down"], class_weight="balanced", **SMALL)
    pred = model.fit(X, labels).predict_proba(X)
    assert list(model.classes_) == ["down", "none", "up"]
    assert pred.shape == (800, 3)
    assert 0 < pred[:, 1].max() < 0.01
    assert (model.predict(X) == labels).mean() > 0.9
    model.save(tmp_path / "c.json")
    np.testing.assert_array_equal(HBoostClassifier.load(tmp_path / "c.json").predict_proba(X), pred)
    # A class that training lacks does not change the weights of the others.
    two = HBoostClassifier(class_weight="balanced", **SMALL).fit(X, labels)
    assert model._weights[0] == two._weights[0] and model._weights[2] == two._weights[1]
    # An unseen but declared class may turn up in the evaluation data.
    model.fit(X, labels, eval_set=(X[:2], np.array(["none", "up"])))
    with pytest.raises(ValueError, match="classes"):
        HBoostClassifier(classes=["up"], **SMALL).fit(X, labels)


def test_one_class_is_enough(table):
    X, _ = table
    model = HBoostClassifier(**SMALL).fit(X, np.zeros(800, int))
    assert model.classes_.tolist() == [0]
    np.testing.assert_array_equal(model.predict_proba(X), np.ones((800, 1)))
    assert (model.predict(X) == 0).all()
    pred = HBoostClassifier(classes=[0, 1], **SMALL).fit(X, np.zeros(800, int)).predict_proba(X)
    assert (pred[:, 0] > 0.99).all() and (pred[:, 1] > 0).all()
    with pytest.raises(ValueError, match="label"):
        HBoostClassifier(**SMALL).fit(X, np.full(800, np.nan))


def test_parameters_make_a_copy():
    model = HBoostClassifier(classes=(0, 1), grow_policy="symmetric", n_jobs=2)
    copy = type(model)(**model.get_params())
    assert copy.get_params() == model.get_params()
    assert json.dumps(copy.get_params())
