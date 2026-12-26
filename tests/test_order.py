import pickle

import numpy as np
import pytest
from hboost import HBoost, HBoostClassifier, Thief

STRATEGIES = ["step", "trajectory", "causal"]


def data(gap=5.0, noise=0.2, n=400, k=3, seed=0):
    """Targets in rising order that move together, ``gap`` apart, for three steps."""
    rng = np.random.default_rng(seed)
    X, F = rng.normal(size=(n, 6, 2)), rng.normal(size=(n, 3, 1))
    level = X[:, -1:, :1] + np.tanh(2 * F)
    y = level + gap * np.arange(k) + noise * rng.normal(size=(n, 3, k))
    return X, np.sort(y, axis=2), F


def small(**params):
    return HBoost(**dict(strategy="step", n_estimators=20, learning_rate=0.2, max_leaves=8) | params)


def rises(a, axis=2):
    return (np.diff(a, axis=axis) >= 0).all()


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    "params",
    [
        dict(objective="l2"),
        dict(objective="huber", balance_targets=False),
        dict(objective="mape"),
        dict(objective="quantile", quantiles=[0.2, 0.5, 0.8]),
        dict(objective="l1", normalize="median", target_features=[0, 0, 0]),
        dict(objective="l2", transform=(np.arcsinh, np.sinh), baseline="last", target_features=[0, 0, 0]),
    ],
)
def test_forecasts_keep_the_order(strategy, params):
    X, y, F = data(gap=0.0, noise=1.0)
    new = np.random.default_rng(1).normal(size=X.shape)
    up = small(strategy=strategy, target_order="ascending", **params).fit(X, y, X_future=F)
    down = small(strategy=strategy, target_order="descending", **params).fit(X, y[:, :, ::-1], X_future=F)
    assert rises(up.predict(new, X_future=F))
    assert rises(-down.predict(new, X_future=F))
    if params["objective"] == "quantile":
        assert rises(up.predict(new, X_future=F), axis=3) and rises(down.predict(new, X_future=F), axis=3)
    assert up.n_trees_ == up.n_rounds_ * 3 * (3 if strategy == "causal" else 1)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_the_first_target_does_not_depend_on_the_others(strategy):
    X, y, F = data()
    fit = lambda y, **p: small(strategy=strategy, balance_targets=False, **p).fit(X, y, X_future=F)  # noqa: E731
    chained, alone = fit(y, target_order="ascending"), fit(y[:, :, :1])
    np.testing.assert_allclose(
        chained.predict(X, X_future=F)[:, :, 0], alone.predict(X, X_future=F)[:, :, 0], atol=1e-5
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("order", ["ascending", "descending"])
@pytest.mark.parametrize("balance", [True, False])
def test_a_target_starts_from_the_one_before(strategy, order, balance):
    # The second target is seen too rarely for a split of its own, and is much more spread out.
    X, y, F = data(k=2, gap=50.0)
    y[10:, :, 1] = np.nan
    y[:10, :, 1] += 10 * np.random.default_rng(2).normal(size=(10, 3))
    if order == "descending":
        y = -y
    model = small(strategy=strategy, target_order=order, balance_targets=balance, min_samples_leaf=40)
    pred = model.fit(X, y, X_future=F).predict(X, X_future=F)
    apart = pred[:, :, 1] - pred[:, :, 0]
    assert pred[:, :, 0].std() > 0.5
    np.testing.assert_allclose(apart, np.broadcast_to(apart[0], apart.shape), atol=1e-3)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_target_without_values_follows_the_one_before(strategy):
    X, y, F = data()
    y[:, :, 2] = np.nan
    pred = small(strategy=strategy, target_order="ascending").fit(X, y, X_future=F).predict(X, X_future=F)
    np.testing.assert_allclose(pred[:, :, 2], pred[:, :, 1], rtol=1e-4)


@pytest.mark.parametrize(
    "params",
    [dict(strategy=s) for s in STRATEGIES]
    + [dict(neighbors=1), dict(objective="quantile", quantiles=[0.3, 0.6]), dict(neighbors=1, colsample=0.5)],
)
def test_forecasts_match_those_seen_in_training(params):
    X, y, F = data()
    model = small(target_order="ascending", balance_targets=False, **params)
    model.fit(X[:300], y[:300], X_future=F[:300], eval_set=(X[300:], y[300:], F[300:]))
    pred, y = model.predict(X[300:], X_future=F[300:]), y[300:]
    if "quantiles" in params:
        q, off = np.array(params["quantiles"]), y[..., None] - pred
        loss = np.maximum(q * off, (q - 1) * off).mean()
    else:
        assert np.abs(y - pred).mean() < 0.5
        loss = ((y - pred) ** 2).mean() / 2
    ratio = model.evals_result_["eval"][-1] / loss
    assert min(abs(ratio - c) for c in (1, 2)) < 1e-3  # Whether the loss halves the square is its own affair.


@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_fit_puts_targets_in_order_with_their_weights(order):
    X, y, F = data(gap=1.0)
    rng = np.random.default_rng(3)
    weight = rng.uniform(0.1, 2, y.shape)
    if order == "descending":
        y = -y
    mix = rng.permuted(np.broadcast_to(np.arange(3), y.shape), axis=2)
    mixed = [np.take_along_axis(a, mix, axis=2) for a in (y, weight)]
    fit = lambda y, w: small(target_order=order).fit(  # noqa: E731
        X, y, X_future=F, sample_weight=w, eval_set=(X, y, F, w)
    )
    want, got = fit(y, weight), fit(*mixed)
    np.testing.assert_array_equal(got.predict(X, X_future=F), want.predict(X, X_future=F))
    assert got.evals_result_ == want.evals_result_


def test_missing_targets_stay_where_they_are():
    X, y, F = data(gap=1.0)
    gone = np.random.default_rng(4).random(y.shape) < 0.3
    fit = lambda y, **p: small(target_order="ascending", balance_targets=False).fit(X, y, X_future=F, **p)  # noqa: E731
    want = fit(np.where(gone, np.nan, y)).predict(X, X_future=F)
    # What a target without weight says must not matter either.
    got = fit(np.where(gone, 1e3, y), sample_weight=np.where(gone, 0.0, 1.0)).predict(X, X_future=F)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)
    # The values that are there are sorted among the places that are taken.
    odd = np.where(gone, np.nan, y)
    both = ~gone[:, :, 0] & ~gone[:, :, 2]
    odd[both] = odd[both][:, ::-1]
    full = both & ~gone[:, :, 1]
    assert full.any()
    np.testing.assert_array_equal(fit(odd).predict(X, X_future=F), want)


def test_fit_leaves_its_arguments_alone():
    X, y, F = data()
    y = y[:, :, ::-1].copy()
    before = y.copy()
    small(target_order="ascending").fit(X, y, X_future=F)
    np.testing.assert_array_equal(y, before)


@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_starting_forecasts_are_put_in_order_too(order):
    X, y, F = data()
    start = y + np.sign(X[:, -1:, 1:])
    results = []
    for columns in ([0, 1, 2], [2, 0, 1]):
        model = small(target_order=order).fit(X, y, X_future=F, init_score=start[:, :, columns])
        results.append(model.predict(X, X_future=F, init_score=start[:, :, columns]))
    np.testing.assert_array_equal(*results)
    want = y if order == "ascending" else y[:, :, ::-1]
    assert np.abs(results[0] - want).mean() < 0.2


def test_tables_and_single_targets_take_an_order():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = np.sort(X[:, :1] + rng.normal(size=(300, 3)), axis=1)
    pred = HBoost(target_order="descending", n_estimators=10).fit(X, y).predict(X)
    assert pred.shape == (300, 3) and rises(-pred, axis=1)
    plain, ordered = (HBoost(target_order=o, n_estimators=10).fit(X, y[:, 0]) for o in ("none", "ascending"))
    np.testing.assert_array_equal(ordered.predict(X), plain.predict(X))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_monotone_constraints_hold_along_the_chain(strategy):
    X, y, F = data(gap=0.5)
    model = small(strategy=strategy, target_order="ascending", monotone_future={0: 1}).fit(X, y, X_future=F)
    preds = [model.predict(X, X_future=np.full_like(F, v)) for v in np.linspace(-3, 3, 13)]
    assert (np.diff(preds, axis=0) >= -1e-5).all()


def test_ordered_models_survive_saving(tmp_path):
    X, y, F = data(gap=0.0)
    model = small(target_order="descending", neighbors=1).fit(X, y, X_future=F)
    want = model.predict(X, X_future=F)
    model.save(tmp_path / "model.json")
    for copy in (HBoost.load(tmp_path / "model.json"), pickle.loads(pickle.dumps(model))):
        assert copy.target_order == "descending"
        np.testing.assert_array_equal(copy.predict(X, X_future=F), want)


def test_order_is_refused_where_it_means_nothing():
    X, y, F = data()
    with pytest.raises(ValueError, match="target_order"):
        small(target_order="up").fit(X, y, X_future=F)
    with pytest.raises(TypeError, match="target_order"):
        HBoostClassifier(target_order="ascending")
    X, y = np.zeros((50, 24, 1)), np.zeros((50, 24, 2))
    for model, levels in (
        (small(target_order="ascending"), None),
        (small(), {"direct": {"target_order": "ascending"}}),
    ):
        with pytest.raises(ValueError, match="target_order"):
            Thief(model, [0, 1] * 12, levels=levels).fit(X, y)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("order", ["ascending", "descending"])
@pytest.mark.parametrize(
    "params",
    [
        dict(objective="l2"),
        dict(objective="l2", neighbors=1),
        dict(objective="quantile", quantiles=[0.2, 0.8]),
        dict(objective="l1", normalize="mean", target_features=[0, 0, 0]),
        dict(objective="l2", transform=(np.arcsinh, np.sinh), baseline="last", target_features=[0, 1, 0]),
    ],
)
def test_nonnegative_gaps_need_no_sorting(strategy, order, params, monkeypatch):
    if "neighbors" in params and strategy != "step":
        pytest.skip("only steps have neighbors")
    X, y, F = data(gap=0.0, noise=0.5)
    # Sizes far apart, which the gaps have to survive.
    y[:, :, 2] += 100 * np.random.default_rng(5).random(y.shape[:2]) ** 4
    sign = 1 if order == "ascending" else -1
    new = np.random.default_rng(1).normal(size=X.shape)
    crossed = {}
    for gaps in (False, True):
        model = small(strategy=strategy, target_order=order, nonnegative_gaps=gaps, **params)
        model.fit(X, sign * y, X_future=F)
        monkeypatch.setattr(HBoost, "_sorted", lambda self, a: a)
        gap = sign * np.diff(model.predict(new, X_future=F), axis=2)
        monkeypatch.undo()
        crossed[gaps] = max(-gap.min(), 0)
    assert crossed[True] < 1e-4 < crossed[False]


def test_nonnegative_gaps_match_training_and_fit_as_well():
    X, y, F = data(gap=0.0, noise=1.0, n=800)
    held_out = (X[600:], y[600:], F[600:])
    error = {}
    for gaps in (False, True):
        model = small(target_order="ascending", nonnegative_gaps=gaps, balance_targets=False)
        model.fit(X[:600], y[:600], X_future=F[:600], eval_set=held_out)
        error[gaps] = ((model.predict(X[600:], X_future=F[600:]) - y[600:]) ** 2).mean()
        ratio = model.evals_result_["eval"][-1] / error[gaps]
        assert min(abs(ratio - c) for c in (1, 0.5)) < 1e-2
    assert error[True] < 1.02 * error[False]


def test_nonnegative_gaps_know_their_limits(tmp_path):
    X, y, F = data()
    with pytest.raises(ValueError, match="target_order"):
        small(nonnegative_gaps=True).fit(X, y, X_future=F)
    with pytest.raises(ValueError, match="target_features"):
        small(nonnegative_gaps=True, target_order="ascending", normalize="mean", target_features=[0, 1, 0]).fit(
            X, y, X_future=F
        )
    model = small(nonnegative_gaps=True, target_order="ascending").fit(X, y, X_future=F)
    model.save(tmp_path / "model.json")
    loaded = HBoost.load(tmp_path / "model.json")
    assert loaded.nonnegative_gaps
    np.testing.assert_array_equal(loaded.predict(X, X_future=F), model.predict(X, X_future=F))


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("order", ["ascending", "descending"])
def test_targets_can_be_ordered_without_a_chain(strategy, order, tmp_path):
    X, y, F = data(gap=0.0, noise=1.0)
    sign = 1 if order == "ascending" else -1
    y = sign * y
    new = np.random.default_rng(1).normal(size=X.shape)
    shared = small(strategy=strategy).fit(X, y, X_future=F)
    # ``fit`` sorts the targets, so their columns may come in any order.
    model = small(strategy=strategy, target_order=order, chain_targets=False).fit(X, y[:, :, [2, 0, 1]], X_future=F)
    want = sign * np.sort(sign * shared.predict(new, X_future=F), axis=2)
    np.testing.assert_array_equal(model.predict(new, X_future=F), want)
    assert model.n_trees_ == shared.n_trees_
    model.save(tmp_path / "model.json")
    np.testing.assert_array_equal(HBoost.load(tmp_path / "model.json").predict(new, X_future=F), want)


def test_gaps_need_a_chain():
    X, y, F = data()
    with pytest.raises(ValueError, match="chain_targets"):
        small(target_order="ascending", chain_targets=False, nonnegative_gaps=True).fit(X, y, X_future=F)
    with pytest.raises(TypeError, match="chain_targets"):
        HBoostClassifier(chain_targets=False)
