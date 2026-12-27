import json
import time

import numpy as np
import pytest
from hboost import Ensembler, HBoost, HBoostClassifier, Thief
from hboost import _budget
from hboost._budget import MAX_RATE, MAX_ROUNDS, choose


def windows(n=1500, t_in=24, t_out=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, t_in, 3)).cumsum(axis=1)
    future = rng.normal(size=(n, t_out, 2))
    y = X[:, -1:, 0] + 2 * future[:, :, 0] + rng.normal(size=(n, t_out))
    return X, y, future


def seconds(fit):
    start = time.perf_counter()
    fit()
    return time.perf_counter() - start


@pytest.mark.timing
@pytest.mark.parametrize(
    "n, params",
    [
        (1500, {}),
        (1500, {"strategy": "step"}),
        (400, {"strategy": "causal"}),
        (20000, {"linear_leaves": False}),
        (1500, {"normalize": "mean", "early_stopping_rounds": 10**6}),
    ],
)
def test_training_takes_as_long_as_the_budget(n, params):
    X, y, future = windows(n)
    model = HBoost(**params)
    assert seconds(lambda: model.fit(X, y, X_future=future, budget=3)) == pytest.approx(3, rel=0.2)


def test_the_chosen_parameters_give_the_same_model_without_a_budget():
    X, y, future = windows()
    model = HBoost(subsample=0.7, seed=3)
    before = model.get_params()
    model.fit(X, y, X_future=future, budget=1)
    assert model.get_params() == before
    assert model.budget_params_["n_estimators"] == model.n_rounds_ == len(model.evals_result_["train"])
    again = HBoost(**before | model.budget_params_).fit(X, y, X_future=future)
    assert again.budget_params_ is None
    np.testing.assert_array_equal(again.predict(X, X_future=future), model.predict(X, X_future=future))


@pytest.mark.timing
def test_early_stopping_ends_before_the_budget():
    X, y, future = windows(300)
    y = np.random.default_rng(1).normal(size=y.shape)
    model = HBoost(early_stopping_rounds=5)
    assert seconds(lambda: model.fit(X, y, X_future=future, budget=20)) < 10
    again = HBoost(**model.get_params() | model.budget_params_).fit(X, y, X_future=future)
    np.testing.assert_array_equal(again.predict(X, X_future=future), model.predict(X, X_future=future))


def test_the_trial_averages_over_rounds_with_all_inputs_and_with_few(monkeypatch):
    # With colsample_gain, rounds 1, 11, 21, ... take longer.
    now = 0.0
    monkeypatch.setattr(_budget.time, "perf_counter", lambda: now)

    def train(changed, on_round):
        nonlocal now
        now += 2.0  # Preparing the data.
        for round in range(changed["n_estimators"]):
            now += 0.5 if round % 10 == 0 else 0.1
            if not on_round():
                break

    for budget in (80, 100, 120, 150, 200):
        now = 0.0
        assert _budget.trial(train, budget)[1] == pytest.approx(0.14)


def test_more_time_gives_more_and_smaller_steps():
    model = HBoost(n_estimators=300, learning_rate=0.05, early_stopping_rounds=20)
    assert choose(model, left=30, each=0.01) == {
        "n_estimators": MAX_ROUNDS,
        "learning_rate": pytest.approx(0.005),
        "subsample": 1.0,
        "early_stopping_rounds": 200,
    }
    assert choose(model, left=30, each=1e-6)["learning_rate"] == pytest.approx(15 / MAX_ROUNDS)


def test_too_little_time_trains_every_tree_on_fewer_windows():
    model = HBoost(n_estimators=300, learning_rate=0.05)
    chosen = choose(model, left=30, each=0.8)
    assert 0.1 < chosen["subsample"] < 1 and chosen["learning_rate"] == pytest.approx(MAX_RATE)
    chosen = choose(model, left=1, each=10)
    assert (chosen["subsample"], chosen["learning_rate"]) == (0.1, MAX_RATE)
    # Values that the user set beyond these limits stay.
    chosen = choose(HBoost(learning_rate=0.5, subsample=0.05), left=1, each=10)
    assert (chosen["subsample"], chosen["learning_rate"]) == (0.05, 0.5)


def test_callbacks_only_see_the_final_training():
    X, y, _ = windows(300)
    rounds = []
    model = HBoost().fit(X, y, budget=0.5, callback=lambda r, *_: rounds.append(r))
    assert rounds == list(range(1, model.n_rounds_ + 1))


def test_nothing_to_learn():
    X, y, _ = windows(100)
    model = HBoost().fit(X, np.ones_like(y), budget=0.5)
    np.testing.assert_allclose(model.predict(X), 1)


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf"), "1m"])
def test_a_budget_is_a_positive_number_of_seconds(budget):
    X, y, _ = windows(100)
    for model in (HBoost(), Thief(HBoost(), "aabb", period=4), Ensembler(HBoost(), "aabb", period=4)):
        with pytest.raises(ValueError, match="budget"):
            model.fit(X, y, budget=budget)


@pytest.mark.timing
def test_classifier():
    X, y, future = windows()
    model = HBoostClassifier()
    assert seconds(lambda: model.fit(X, np.sign(y), X_future=future, budget=3)) == pytest.approx(3, rel=0.2)


@pytest.mark.timing
def test_thief_and_ensembler_share_the_budget_among_their_models():
    X, y, future = windows()
    thief = Thief(HBoost(), [0] * 6 + [1] * 6, period=12)
    assert seconds(lambda: thief.fit(X, y, X_future=future, budget=4)) == pytest.approx(4, rel=0.2)
    assert all(m.budget_params_ for m in thief.models_.values())
    both = Ensembler(HBoost(normalize_future={0: 0}), [0] * 6 + [1] * 6, period=12)
    assert seconds(lambda: both.fit(X, y, X_future=future, budget=6)) == pytest.approx(6, rel=0.2)
    both.rounds = both.rounds_
    with pytest.raises(ValueError, match="rounds"):
        both.fit(X, y, X_future=future, budget=6)


def test_the_chosen_parameters_are_saved(tmp_path):
    X, y, _ = windows(300)
    model = HBoost().fit(X, y, budget=0.3)
    model.save(tmp_path / "model.json")
    assert HBoost.load(tmp_path / "model.json").budget_params_ == model.budget_params_
    assert json.dumps(model.budget_params_)
