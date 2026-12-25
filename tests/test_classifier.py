import pickle

import numpy as np
import pytest
from hboost import Ensembler, HBoost, HBoostClassifier, Thief, make_windows

PEAK = [0] * 8 + [1] * 12 + [0] * 4


def moves(n=1500, seed=0):
    """Direction of three steps, which follows a known input except where that one is near zero."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 10, 2)).astype(np.float32)
    F = rng.uniform(-1, 1, size=(n, 3, 1)).astype(np.float32)
    y = np.sign(np.round(1.5 * F + 0.1 * rng.normal(size=F.shape)))
    return X, y, F


def small(**params):
    return HBoostClassifier(
        **dict(strategy="step", n_estimators=40, learning_rate=0.2, max_leaves=6) | params
    )


@pytest.mark.parametrize("strategy", ["step", "trajectory", "causal"])
@pytest.mark.parametrize("objective", ["log_loss", "focal", "opposite_penalty", "wrong_side"])
def test_every_loss_and_strategy_learns_the_classes(strategy, objective):
    X, y, F = moves()
    model = small(strategy=strategy, objective=objective, n_estimators=80)
    model.fit(X[:1200], y[:1200], X_future=F[:1200])
    p = model.predict_proba(X[1200:], X_future=F[1200:])
    label = model.predict(X[1200:], X_future=F[1200:])
    assert p.shape == (300, 3, 1, 3) and label.shape == (300, 3, 1)
    np.testing.assert_allclose(p.sum(axis=-1), 1, atol=1e-5)
    np.testing.assert_array_equal(model.classes_, [-1, 0, 1])
    np.testing.assert_array_equal(label, model.classes_[p.argmax(axis=-1)])
    assert (label == y[1200:]).mean() > 0.8


@pytest.mark.parametrize("objective", ["opposite_penalty", "wrong_side"])
def test_the_penalty_trades_wrong_directions_for_flat_calls(objective):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(6000, 4, 1)).astype(np.float32)
    # Moves are common, and the input only hints at their direction.
    up = rng.random((6000, 1)) < 1 / (1 + np.exp(-X[:, -1]))
    y = np.where(rng.random((6000, 1)) < 0.25, 0, np.where(up, 1, -1))

    def wrong(mu):
        model = small(objective=objective, mu=mu, n_estimators=60).fit(X[:4000], y[:4000])
        p = model.predict(X[4000:])
        return (p * y[4000:] == -1).mean(), (p == 0).mean()

    (wrong0, flat0), (wrong2, flat2), (wrong6, flat6) = wrong(0), wrong(2), wrong(6)
    assert wrong0 > 1.3 * wrong2 > 1.3 * 1.3 * wrong6
    assert flat0 < flat2 < flat6 < 1


@pytest.mark.parametrize("labels", [["down", "flat", "up"], [3, 10, 20], [False, True]])
def test_labels_of_any_kind_survive_saving(labels, tmp_path):
    X, y, F = moves(400)
    named = np.array(labels)[(y[:, :, 0] + 1).astype(int) % len(labels)]
    model = small(class_weight={labels[0]: 2.0}).fit(X, named, X_future=F)
    label = model.predict(X, X_future=F)
    assert label.shape == (400, 3) and (label == named).mean() > 0.8
    assert model.predict_proba(X, X_future=F).shape == (400, 3, len(labels))
    model.save(tmp_path / "model.json")
    for copy in (HBoostClassifier.load(tmp_path / "model.json"), pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(copy.predict(X, X_future=F), label)
        assert copy.get_params() == model.get_params()


def test_missing_labels_are_ignored_and_early_stopping_works():
    X, y, F = moves()
    y[::7, 1] = np.nan
    model = small(n_estimators=500, early_stopping_rounds=10)
    model.fit(X[:1000], y[:1000], X_future=F[:1000], eval_set=(X[1000:], y[1000:], F[1000:]))
    assert model.n_rounds_ < 500
    assert min(model.evals_result_["eval"]) < 0.6 * model.evals_result_["eval"][0]


def test_balanced_weights_raise_the_rare_class():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(2000, 3, 1)), (rng.random((2000, 1)) < 0.1).astype(int)
    share = lambda w: small(class_weight=w, n_estimators=1).fit(X, y).predict_proba(X)[..., 1].mean()  # noqa: E731
    assert share(None) == pytest.approx(0.1, abs=0.03)
    assert share("balanced") == pytest.approx(0.5, abs=0.05)


def test_normalising_scales_the_inputs_only():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1500, 10, 1)) + rng.normal(0, 1000, size=(1500, 1, 1))
    # Only the level of its window tells whether the last value is high.
    y = np.where(X[:, -1] > X.mean(axis=1), "high", "low")
    model = small(normalize="mean").fit(X[:1000], y[:1000])
    assert (model.predict(X[1000:]) == y[1000:]).mean() > 0.9


@pytest.mark.parametrize(
    "params, message",
    [
        (dict(objective="l2"), "objective"),
        (dict(objective="opposite_penalty", mu=-1), "mu"),
        (dict(objective="wrong_side", mu=-1), "mu"),
        (dict(objective="focal", gamma=-1), "gamma"),
        (dict(class_weight={7: 1}), "class_weight"),
        (dict(class_weight="even"), "class_weight"),
    ],
)
def test_settings_that_do_not_fit_are_rejected(params, message):
    X, y, F = moves(200)
    with pytest.raises(ValueError, match=message):
        small(**params).fit(X, y, X_future=F)


def test_labels_and_wrappers_that_do_not_fit_are_rejected():
    X, y, F = moves(200)
    with pytest.raises(TypeError, match="quantiles"):
        HBoostClassifier(quantiles=[0.5])
    with pytest.raises(ValueError, match="-1, 0 and 1"):
        small(objective="opposite_penalty").fit(X, y + 1, X_future=F)
    with pytest.raises(ValueError, match="not in training"):
        small().fit(X, np.abs(y), X_future=F, eval_set=(X, y, F))
    days = np.zeros((40, 24))
    for wrap in (Thief, Ensembler):
        with pytest.raises(ValueError, match="numbers"):
            wrap(small(), PEAK).fit(np.zeros((40, 48, 1)), days)


@pytest.mark.parametrize("objective", ["opposite_penalty", "wrong_side"])
def test_the_opposite_penalty_works_with_only_two_directions_seen(objective):
    X, y, F = moves(400)
    y = np.where(y == 0, 1, y)
    model = small(objective=objective).fit(X, y, X_future=F)
    np.testing.assert_array_equal(model.classes_, [-1, 0, 1])
    assert model.predict_proba(X, X_future=F)[..., 1].max() < 0.1


def test_readme_case_from_a_series():
    price = np.cumsum(np.random.default_rng(0).normal(size=3000))
    move = np.sign(np.diff(price, prepend=0)).astype(int)
    w = make_windows(np.column_stack([price, move]), 24, 6, stride=6, targets=[1])
    assert small(objective="opposite_penalty").fit(w.X, w.y).predict(w.X).shape == w.y.shape


def test_a_file_is_only_loaded_by_the_class_that_saved_it(tmp_path):
    X, y, F = moves(200)
    small(n_estimators=2).fit(X, y, X_future=F).save(tmp_path / "classes.json")
    HBoost(n_estimators=2).fit(X, y, X_future=F).save(tmp_path / "numbers.json")
    with pytest.raises(ValueError, match="HBoostClassifier.load"):
        HBoost.load(tmp_path / "classes.json")
    with pytest.raises(ValueError, match="HBoost.load"):
        HBoostClassifier.load(tmp_path / "numbers.json")


@pytest.mark.parametrize("objective", ["opposite_penalty", "wrong_side"])
def test_the_opposite_penalty_refuses_other_classes(objective):
    X, y, F = moves(200)
    with pytest.raises(ValueError, match="-1, 0 and 1"):
        small(objective=objective, classes=[-1, 0, 1, 2]).fit(X, y, X_future=F)
    model = small(objective=objective, classes=[-1, 0, 1], n_estimators=2).fit(X, y, X_future=F)
    np.testing.assert_array_equal(model.classes_, [-1, 0, 1])
