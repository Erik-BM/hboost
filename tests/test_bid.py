"""``objective="bid"``: a bid earns itself if it is at or below the threshold that comes true, and nothing otherwise."""

import hboost
import numpy as np
import pytest
from grids import STRATEGIES
from hboost import Ensembler, HBoost, HBoostClassifier, Thief, tune

S = 0.15  # The default smoothing.
PEAK = [0] * 8 + [1] * 12 + [0] * 4
BIDS = np.exp(np.arange(-5.0, 7.0, 0.002))  # Of the brute-force searches.


def bids(**params):
    return HBoost(objective="bid", **params)


def thresholds(median, seed):
    """Log-normal thresholds around ``median``, in its shape."""
    median = np.asarray(median, float)
    return median * np.exp(0.3 * np.random.default_rng(seed).normal(size=median.shape))


def smoothed(bid, y):
    """What a bid earns with its acceptance smoothed, as the loss sees it."""
    z = (np.log(np.maximum(y, 0.01)) - np.log(bid)) / S
    return bid * 0.5 * (1 + np.tanh(z / 2))


def best_multiple(y, reference=1.0, weight=1.0):
    """The multiple of the reference prices with the highest smoothed revenue."""
    y = np.ravel(y)
    reference, weight = (np.broadcast_to(np.ravel(a), y.shape) for a in (reference, weight))
    total = [np.sum(weight * smoothed(m * reference, y)) for m in BIDS]
    return BIDS[np.argmax(total)]


def earned(bid, y):
    """The exact mean revenue."""
    return np.mean(np.where(bid <= y, bid, 0.0))


def most(y):
    """The mean revenue of the best constant bid, which is one of the thresholds."""
    y = np.sort(np.ravel(y))
    return np.max(y * np.arange(len(y), 0, -1)) / len(y)


def test_training_starts_from_the_best_constant_bid():
    # The mean and the median of these thresholds are far from the best bid.
    y = thresholds(np.where(np.arange(600) % 5 < 3, 1.0, 4.0), 0)
    weight = 1.0 + np.arange(600) % 3
    X = np.zeros((600, 4, 1))
    got = bids(n_estimators=0).fit(X, y[:, None], sample_weight=weight).predict(X)
    np.testing.assert_allclose(got, best_multiple(y, weight=weight), rtol=0.02)


def test_with_a_baseline_it_starts_from_the_best_multiple():
    # Without counting the reference price, the large multiple of the low ones would win.
    low = np.arange(600) % 2 == 0
    r = np.where(low, 1.0, 20.0)
    y = thresholds(np.where(low, 4.0, 20.0), 1)
    X = np.repeat(r[:, None, None], 4, axis=1)
    got = bids(n_estimators=0, baseline="last").fit(X, y[:, None]).predict(X)[:, 0]
    want = best_multiple(y, reference=r)
    assert want < 2  # The case tells the two apart.
    assert best_multiple(y / r) > 2
    np.testing.assert_allclose(got / r, want, rtol=0.02)


def test_with_an_init_score_it_starts_from_the_best_multiple():
    y = thresholds(np.full((600, 1), 10.0), 2)
    X = np.zeros((600, 4, 1))
    init = np.full(y.shape, 5 * 10.0)  # Far above every threshold.
    got = bids(n_estimators=0).fit(X, y, init_score=init).predict(X, init_score=init)
    want = bids(n_estimators=0).fit(X, y).predict(X)
    np.testing.assert_allclose(got, want, rtol=0.02)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_bids_earn_nearly_the_most_possible(strategy):
    low = np.arange(800) % 2 == 0
    X = np.repeat(low[:, None, None].astype(float), 4, axis=1)
    median = np.where(low, 10.0, 40.0)[:, None] * np.ones(3)
    y = thresholds(median, 3)
    model = bids(strategy=strategy, learning_rate=0.2, n_estimators=300, bid_smoothing=0.15)
    got = model.fit(X, y).predict(X)
    for group in (low, ~low):
        assert earned(got[group], y[group]) >= 0.97 * most(y[group])
        assert earned(got[group], y[group]) > earned(np.median(y[group]), y[group])


def test_bids_are_multiples_of_the_init_score():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(400, 4, 2))
    r = np.exp(rng.normal(size=(400, 3)))
    y = thresholds(r * np.where(X[:, -1, :1] > 0, 3.0, 1.0), 5)
    model = bids(n_estimators=20, learning_rate=0.2).fit(X, y, init_score=r)
    once = model.predict(X, init_score=r)
    np.testing.assert_allclose(model.predict(X, init_score=2 * r), 2 * once, rtol=1e-4)


def test_bids_follow_the_baseline():
    rng = np.random.default_rng(6)
    X = np.exp(rng.normal(size=(500, 4, 1)))
    y = thresholds(X[:, -1], 7)
    model = bids(n_estimators=0, baseline="last").fit(X, y)
    new = np.exp(rng.normal(size=(100, 4, 1)) + 3)  # Levels that training did not see.
    multiple = model.predict(new) / new[:, -1]
    np.testing.assert_allclose(multiple, multiple[0, 0], rtol=1e-5)
    np.testing.assert_allclose(multiple, best_multiple(y, reference=X[:, -1]), rtol=0.02)


def test_thresholds_are_floored():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(400, 4, 1))
    y = thresholds(np.where(X[:, -1] > 0, 5.0, 1.0), 9)
    y[::7], y[3::11] = 0.0, -5.0
    floored = np.where(y <= 0, 0.01, y)
    given = y.copy()
    got = bids(n_estimators=20).fit(X, y).predict(X)
    np.testing.assert_array_equal(got, bids(n_estimators=20).fit(X, floored).predict(X))
    np.testing.assert_array_equal(y, given)


def test_inputs_stay_as_they_are_without_a_baseline():
    # Feature 0 is where the past of the target would be. Flooring it would make both groups look the same.
    low = np.arange(400) % 2 == 0
    X = np.repeat(np.where(low, -5.0, -1.0)[:, None, None], 4, axis=1)
    y = thresholds(np.where(low, 10.0, 40.0)[:, None], 10)
    given = X.copy(), y.copy()
    got = bids(n_estimators=100, learning_rate=0.2).fit(X, y).predict(X)[:, 0]
    assert got[low].max() < 15
    assert got[~low].min() > 20
    np.testing.assert_array_equal(X, given[0])
    np.testing.assert_array_equal(y, given[1])


def test_bids_do_not_depend_on_the_unit_of_the_price():
    low = np.arange(400) % 2 == 0
    X = np.repeat(low[:, None, None].astype(float), 4, axis=1)
    y = thresholds(np.where(low, 1.0, 4.0)[:, None], 11)
    params = dict(lambda_l2=100, n_estimators=10, learning_rate=0.05)
    one = bids(boost_from=0.5, **params).fit(X, y).predict(X)
    thousand = bids(boost_from=500.0, **params).fit(X, 1000 * y).predict(X)
    assert one.min() > 0.55  # The trees moved the bids away from the start.
    np.testing.assert_allclose(thousand, 1000 * one, rtol=1e-2)


def test_the_loss_is_the_negative_smoothed_revenue():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(500, 4, 1))
    y = thresholds(np.where(X[:, -1] > 0, 50.0, 20.0) * np.ones(3), 13)
    y[::9, 1] = np.nan
    weight = rng.uniform(0.2, 3, size=y.shape)
    model = bids(n_estimators=30, learning_rate=0.2).fit(X, y, sample_weight=weight)
    seen = ~np.isnan(y)
    want = -np.sum(weight[seen] * smoothed(model.predict(X)[seen], y[seen])) / weight[seen].sum()
    np.testing.assert_allclose(model.evals_result_["train"][-1], want, rtol=1e-3)


def test_early_stopping_keeps_the_round_with_the_most_revenue():
    def windows(low, high, seed):
        up = np.arange(600) % 2 == 0
        X = np.repeat(up[:, None, None].astype(float), 4, axis=1)
        return X, thresholds(np.where(up, high, low)[:, None], seed)

    X, y = windows(10.0, 40.0, 14)
    # The groups are closer together here, so training goes past what is best for these.
    held_out = windows(20.0, 30.0, 15)
    model = bids(n_estimators=300, learning_rate=0.2, early_stopping_rounds=20)
    model.fit(X, y, eval_set=held_out)
    losses = model.evals_result_["eval"]
    assert 0 < model.n_rounds_ < len(losses)
    assert model.n_rounds_ == np.argmin(losses) + 1
    revenue = np.mean(smoothed(model.predict(held_out[0]), held_out[1]))
    np.testing.assert_allclose(min(losses), -revenue, rtol=1e-3)


def test_training_ends_when_nothing_moves():
    X = np.zeros((600, 4, 1))
    y = thresholds(np.where(np.arange(600) % 2 == 0, 1.0, 4.0)[:, None], 16)
    model = bids(n_estimators=500, learning_rate=0.2).fit(X, y)
    assert max(model.evals_result_["train"]) < 0
    assert model.n_rounds_ < 500


def test_every_level_gets_its_own_bid():
    # A feature of its own splits each level into two groups.
    first, second = np.arange(800) % 2 == 0, np.arange(800) % 4 < 2
    X = np.repeat(np.stack([first, second], axis=1)[:, None].astype(float), 4, axis=1)
    median = np.stack([np.where(first, 10.0, 40.0), np.where(second, 100.0, 400.0)], axis=1)
    y = thresholds(np.repeat(median[:, None], 2, axis=1), 17)
    got = bids(learning_rate=0.2, n_estimators=300, bid_smoothing=0.15).fit(X, y).predict(X)
    assert got.shape == y.shape
    for level, split in enumerate((first, second)):
        for group in (split, ~split):
            own = y[group, :, level]
            assert earned(got[group, :, level], own) >= 0.95 * most(own)


def test_what_has_no_meaning_for_bids_is_refused():
    X = np.exp(np.random.default_rng(18).normal(size=(100, 48, 1)))
    y = thresholds(np.ones((100, 24)), 19)
    small = dict(n_estimators=2)
    refused = [
        (dict(transform=(np.log, np.exp)), "leave out transform"),
        (dict(normalize="mean"), "normalize does not work with objective 'bid'"),
        (dict(balance_targets=True), "logarithms"),
        (dict(strategy="recursive"), "bids are no forecasts of the price"),
    ]
    for params, why in refused:
        with pytest.raises(ValueError, match=why):
            bids(**small, **params).fit(X, y)
    with pytest.raises(ValueError, match="calibrate needs"):
        bids(**small).fit(X, y, calibrate=10)
    for wrong in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="smoothing of bids must be between 0 and 1"):
            bids(bid_smoothing=wrong, **small).fit(X, y)
    for kind in (Thief, Ensembler):
        with pytest.raises(ValueError, match="bids of the levels do not add up"):
            kind(bids(**small), PEAK).fit(X, y)
    with pytest.raises(TypeError, match="bid_smoothing"):
        HBoostClassifier(bid_smoothing=0.2)


def test_models_from_before_the_parameter_still_load():
    X = np.random.default_rng(20).normal(size=(60, 4, 1))
    model = HBoost(n_estimators=2).fit(X, X[:, -1])
    state = model._state()
    del state["bid_smoothing"]
    old = HBoost._from_state(state)
    assert old.bid_smoothing == S
    np.testing.assert_array_equal(old.predict(X), model.predict(X))


def test_revenue_share_is_that_of_the_formula():
    # A bid at the threshold is accepted, one above it earns nothing.
    assert hboost.revenue_share([10.0, 20.0, 30.0], [10.0, 25.0, 15.0]) == pytest.approx(25 / 60)
    # Unknown thresholds count neither above nor below, whatever the bid.
    got = hboost.revenue_share([10.0, np.nan, 30.0], [10.0, 25.0, 15.0])
    assert got == pytest.approx(25 / 40)
    # Weights laid out like y, and one per window.
    y = np.array([[10.0, 20.0], [30.0, 40.0]])
    bid = np.array([[5.0, 25.0], [30.0, np.e]])
    got = hboost.revenue_share(y, bid, sample_weight=[[1.0, 2.0], [3.0, 0.0]])
    assert got == pytest.approx((5 + 3 * 30) / (10 + 2 * 20 + 3 * 30))
    got = hboost.revenue_share(y, bid, sample_weight=[1.0, 3.0])
    assert got == pytest.approx((5 + 3 * (30 + np.e)) / (10 + 20 + 3 * (30 + 40)))
    # Thresholds are not floored, as they are in training.
    assert hboost.revenue_share([0.0, 20.0], [0.005, 10.0]) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "y, bid, weight",
    [
        ([10.0, 20.0], [10.0], None),
        ([[10.0, 20.0]], [10.0, 20.0], None),
        ([0.0, 0.0], [1.0, 1.0], None),
        ([-5.0, 2.0], [1.0, 1.0], None),
        ([np.nan, np.nan], [1.0, 1.0], None),
        ([-1.0, 10.0], [1.0, 1.0], [20.0, 1.0]),  # Only the weighted thresholds add up to less than 0.
    ],
)
def test_revenue_share_refuses_what_has_no_share(y, bid, weight):
    share = hboost.revenue_share
    with pytest.raises(ValueError):
        share(y, bid, sample_weight=weight)


@pytest.mark.parametrize(
    "params",
    [
        dict(objective="bid"),
        dict(objective="l2"),
        dict(objective="l1"),
        dict(objective="huber"),
        dict(objective="mape"),
        dict(objective="quantile", quantiles=[0.3]),
    ],
    ids=lambda params: params["objective"],
)
def test_tune_scores_by_lost_revenue(params):
    rng = np.random.default_rng(21)
    X = rng.normal(size=(300, 4, 1))
    y = thresholds(np.where(X[:, -1] > 0, 40.0, 10.0) * np.ones(2), 22)
    y[::9, 1] = np.nan
    weight = rng.uniform(0.2, 3, size=len(y))
    test = np.arange(200, 300)

    def formula(truth, forecast):
        forecast = forecast.reshape(truth.shape)  # A single quantile has an axis of its own.
        return 1 - hboost.revenue_share(truth, forecast, sample_weight=weight[test])

    result = tune(
        HBoost(n_estimators=10, **params),
        X,
        y,
        sample_weight=weight,
        method="grid",
        space={"learning_rate": [0.01, 0.3]},
        cv=[(np.arange(200), test)],
        scoring={"lost": "lost_revenue", "formula": formula},
        refit=False,
    )
    for trial in result.trials_:
        assert trial["score"] == pytest.approx(trial["scores"]["formula"], rel=1e-6)
    lowest = min(result.trials_, key=lambda trial: trial["score"])
    assert result.best_score_ == lowest["score"]
    assert result.best_params_["learning_rate"] == lowest["params"]["learning_rate"]


def test_losses_of_other_widths_are_not_compared():
    X = np.random.default_rng(23).normal(size=(200, 4, 1))
    y = thresholds(np.full((200, 1), 10.0), 24)
    split = [(np.arange(100), np.arange(100, 200))]  # the default split needs scikit-learn
    given = dict(method="grid", space={"bid_smoothing": [0.1, 0.3]}, cv=split, refit=False)
    with pytest.raises(ValueError, match="differ in bid_smoothing cannot be compared.*such as 'lost_revenue'"):
        tune(bids(n_estimators=2), X, y, **given)
    result = tune(bids(n_estimators=2), X, y, scoring="lost_revenue", **given)
    assert sorted(t["params"]["bid_smoothing"] for t in result.trials_) == [0.1, 0.15, 0.3]
