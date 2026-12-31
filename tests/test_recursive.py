"""strategy="recursive": one model of the next step, which reads its own forecasts."""

import numpy as np
import pytest
from hboost import Ensembler, HBoost, HBoostClassifier, HBoostExceedance, Thief, make_windows, tune
from hboost import _recursive as recursive
from hboost._prepare import Samples


def series(n=1500, seed=0):
    """Two hourly series with a daily cycle and a known input that moves the first one."""
    rng = np.random.default_rng(seed)
    hour, known = np.arange(n), rng.normal(size=n)
    a = 10 + 3 * np.sin(2 * np.pi * hour / 24) + known + 0.2 * rng.normal(size=n)
    b = 50 + 20 * np.cos(2 * np.pi * hour / 24) + rng.normal(size=n)
    return np.column_stack([a, b]).astype(np.float32), known.astype(np.float32)[:, None]


def small(**params):
    base = dict(strategy="recursive", n_estimators=20, learning_rate=0.2, max_leaves=8, n_jobs=2)
    return HBoost(**base | params)


def by_hand(model, X, horizon, F=None):
    """The forecasts of a model of one step, fed back one after the other."""
    path = X.copy()
    for t in range(horizon):
        ahead = None if F is None else F[:, t : t + 1]
        path = np.concatenate([path, model.predict(path[:, -X.shape[1] :], X_future=ahead)], axis=1)
    return path[:, X.shape[1] :]


@pytest.mark.parametrize(
    "params",
    [
        {},
        dict(normalize="mean"),
        dict(normalize="median", objective="l1"),
        dict(baseline="last"),
        dict(baseline=("seasonal", 24)),
        dict(transform=(np.arcsinh, np.sinh)),
        dict(lags=[0, 1, 23], rolling_windows=[6]),
        dict(early_stopping_rounds=5, eval=True),
    ],
)
def test_it_equals_a_model_of_one_step_that_is_fed_back_by_hand(params):
    data, known = series()
    params = dict(params)
    with_eval = params.pop("eval", False)
    w = make_windows(data, 48, 12, future=known)
    one = make_windows(data, 48, 1, future=known)
    sets = [{}, {}]
    if with_eval:
        cut = [dict(eval_set=(v.X[-200:], v.y[-200:], v.X_future[-200:])) for v in (w, one)]
        cut[1] = dict(eval_set=(one.X[-211:], one.y[-211:], one.X_future[-211:]))
        sets = cut
    model = small(**params).fit(w.X, w.y, X_future=w.X_future, **sets[0])
    single = small(**params | dict(strategy="trajectory")).fit(one.X, one.y, X_future=one.X_future, **sets[1])
    assert model.n_rounds_ == single.n_rounds_
    X, F = w.X[::100], w.X_future[::100]
    np.testing.assert_allclose(model.predict(X, X_future=F), by_hand(single, X, 12, F), rtol=1e-4)


@pytest.mark.parametrize("stride", [1, 5, 12, 30, 48])
def test_every_target_of_overlapping_windows_counts_once(stride):
    data, known = series()
    w = make_windows(data, 48, 12, stride=stride, future=known)
    n = len(w.X)
    for features in ([0, 1], [0]):  # All features are targets, or the second one goes missing.
        y = np.array(w.y[:, :, features])
        got = recursive.one_step(Samples(w.X, y, w.X_future), features, 0, share=True)
        there = ~np.isnan(got.y[:, 0, 0])
        targets = np.unique(w.origins[:, None] + np.arange(12))
        assert there.sum() == len(targets) == (min(stride, 12) * (n - 1) + 12)
        order = np.argsort(targets)
        np.testing.assert_array_equal(np.sort(got.y[there, 0, 0]), np.sort(data[targets[order], 0]))


@pytest.mark.parametrize("overlapping", [True, False])
def test_the_past_of_a_later_step_holds_the_targets_before_it_and_nothing_else(overlapping):
    n = 400
    data = np.column_stack([np.arange(n), 1000 + np.arange(n)]).astype(np.float32)
    w = make_windows(data, 20, 8, stride=3, targets=[0], future=np.arange(n)[:, None])
    X = w.X if overlapping else np.array(w.X)
    got = recursive.one_step(Samples(X, np.array(w.y), w.X_future), [0], 0, share=True)
    there = ~np.isnan(got.y[:, 0, 0])
    target, past = got.y[there, 0, 0], got.X[there]
    np.testing.assert_array_equal(past[:, :, 0], target[:, None] - np.arange(20, 0, -1))
    np.testing.assert_array_equal(got.X_future[there, 0, 0], target)
    gone = np.isnan(past[:, :, 1]).sum(axis=1)  # As many as the steps that lie behind.
    assert set(gone) == set(range(8))
    for row, k in zip(past, gone):
        assert np.isnan(row[20 - k :, 1]).all()
        np.testing.assert_array_equal(row[: 20 - k, 1], row[: 20 - k, 0] + 1000)


def test_windows_that_share_a_series_hold_the_same_as_copies():
    rng = np.random.default_rng(0)
    data = Samples(*(rng.normal(size=(30, t, 2)).astype(np.float32) for t in (20, 8, 8)))
    shared, copies = (recursive.one_step(data, [0, 1], 0, share=share) for share in (True, False))
    there = ~np.isnan(shared.y[:, 0, 0])
    assert len(copies.X) == there.sum() == 30 * 8
    for a, b in zip(shared[:3], copies[:3]):
        np.testing.assert_array_equal(a[there], b)


@pytest.mark.parametrize("normalize, distance", [("none", 0), ("mean", 100)])
def test_windows_of_several_series_can_be_put_together(normalize, distance):
    parts = [series(seed=s)[0] + np.float32([distance * s, 0]) for s in range(3)]
    ws = [make_windows(p, 48, 12) for p in parts]
    X, y, new_X, new_y = (
        np.concatenate([getattr(w, k)[rows] for w in ws])
        for rows in (slice(300), slice(-50, None))
        for k in ("X", "y")
    )
    model = small(n_estimators=60, normalize=normalize).fit(X, y)
    assert np.abs(model.predict(new_X) - new_y)[:, :, 0].mean() < 1.1  # The unknown input alone moves it by 0.8.


def test_a_target_without_weight_does_not_count_but_stays_in_the_past():
    data, _ = series()
    w = make_windows(data[:, :1], 48, 12, stride=12)
    X, y, weight = np.array(w.X), np.array(w.y), np.ones(w.y.shape)
    fit = lambda y, **kw: small().fit(X, y, **kw).predict(X)  # noqa: E731
    weight[:, -1] = 0
    want = fit(y, sample_weight=weight)
    broken, gone = y.copy(), y.copy()
    broken[:, -1], gone[:, -1] = 1000, np.nan
    np.testing.assert_array_equal(fit(broken, sample_weight=weight), want)
    np.testing.assert_array_equal(fit(gone), want)

    weight[:, 5] = 0
    past = recursive.one_step(Samples(X, y, weight=weight), [0], 0, share=False).X.reshape(len(X), 12, 48)
    np.testing.assert_array_equal(past[:, 6, -1], y[:, 5, 0])


def test_an_initial_forecast_is_used_step_by_step():
    data, _ = series()
    w = make_windows(data[:, :1], 48, 12)
    init = np.array(w.y) - 5
    p = small(boost_from="auto").fit(w.X, w.y, init_score=init).predict(w.X, init_score=init)
    np.testing.assert_allclose(p, w.y, atol=0.2)


def test_ordered_targets_stay_in_order():
    data, _ = series()
    data = np.sort(data * [1, 0.2], axis=1).astype(np.float32)
    w = make_windows(data, 48, 12)
    p = small(target_order="ascending").fit(w.X, w.y).predict(w.X[::50])
    assert (np.diff(p, axis=2) >= 0).all()


def test_forecasts_do_not_depend_on_the_other_windows_or_on_the_number_of_threads():
    data, known = series()
    w = make_windows(data, 48, 12, targets=[0], future=known)
    model = small().fit(w.X, w.y, X_future=w.X_future)
    p = model.predict(w.X[:20], X_future=w.X_future[:20])
    np.testing.assert_array_equal(p[3:4], model.predict(w.X[3:4], X_future=w.X_future[3:4]))
    again = small(n_jobs=1).fit(w.X, w.y, X_future=w.X_future)
    np.testing.assert_array_equal(p, again.predict(w.X[:20], X_future=w.X_future[:20]))


def test_a_step_does_not_depend_on_later_inputs():
    data, known = series()
    w = make_windows(data, 48, 12, targets=[0], future=known)
    model = small().fit(w.X, w.y, X_future=w.X_future)
    F = np.array(w.X_future[:50])
    before = model.predict(w.X[:50], X_future=F)
    F[:, 6] += 3
    after = model.predict(w.X[:50], X_future=F)
    np.testing.assert_array_equal(after[:, :6], before[:, :6])
    assert (after[:, 6] > before[:, 6]).mean() > 0.9


@pytest.mark.parametrize("params", [{}, dict(normalize="mean"), dict(baseline="last")])
@pytest.mark.parametrize("by", ["feature", "lag"])
def test_contributions_add_up_to_every_step(params, by):
    data, known = series(800)
    w = make_windows(data, 24, 6, future=known)
    model = small(**params).fit(w.X, w.y, X_future=w.X_future)
    X, F = w.X[:10], w.X_future[:10]
    why = model.explain(X, X_future=F, by=by)
    np.testing.assert_allclose(why.base + why.values.sum(-1), model.predict(X, X_future=F), rtol=1e-3)


def test_monotone_constraints_hold_through_the_forecasts_that_are_fed_back():
    data, known = series()
    w = make_windows(data[:, :1], 48, 12, future=known)
    model = small(monotone={0: 1}, monotone_future={0: 1}).fit(w.X, w.y, X_future=w.X_future)
    F = np.array(w.X_future[:100])
    before = model.predict(w.X[:100], X_future=F)
    F[:, 0] += 2
    assert (model.predict(w.X[:100], X_future=F) >= before - 1e-4).all()
    with pytest.raises(ValueError, match=r"add monotone=\{0: 1\}"):
        small(monotone_future={0: 1}).fit(w.X, w.y, X_future=w.X_future)


def test_early_stopping_holds_out_the_latest_windows():
    data, _ = series()
    w = make_windows(data, 48, 12)
    model = small(early_stopping_rounds=3, n_estimators=300).fit(w.X, w.y)
    assert model.n_validation_ == round(0.1 * len(w.X))
    assert model.n_train_ == len(w.X) - model.n_validation_ - 11
    assert model.n_rounds_ < 300


def test_blocks_of_the_subsample_cover_a_horizon_by_default():
    data, _ = series()
    w = make_windows(data, 48, 12)
    fit = lambda block: small(subsample=0.5, subsample_block=block).fit(w.X, w.y).predict(w.X[:9])  # noqa: E731
    np.testing.assert_array_equal(fit(0), fit(12))
    assert (fit(0) != fit(3)).any()


@pytest.mark.parametrize(
    "params, message",
    [
        (dict(objective="quantile", quantiles=[0.5]), "no quantiles"),
        (dict(seasonal_lags=[24]), "seasonal_lags need strategy 'step'"),
        (dict(neighbors=1), "neighbors need strategy 'step'"),
        (dict(target_features=[0, 0]), "a feature of X of its own"),
        (dict(target_features=[0, 2]), "a feature of X of its own"),
        (dict(target_features=[1, 0]), "do not follow"),
        (dict(strategy="recursiv"), "strategy must be one of"),
    ],
)
def test_settings_that_do_not_fit_are_rejected(params, message):
    data, _ = series(400)
    w = make_windows(data, 48, 12)
    with pytest.raises(ValueError, match=message):
        small(**params).fit(w.X, w.y)


def test_models_and_data_without_a_past_of_the_target_are_rejected():
    data, known = series(400)
    w = make_windows(data, 48, 24, future=known)
    params = dict(strategy="recursive", n_estimators=2)
    with pytest.raises(ValueError, match="not a table"):
        HBoost(**params).fit(w.X[:, 0], w.y[:, 0])
    for model in (HBoostClassifier(**params), HBoostExceedance([-1, 1], **params)):
        with pytest.raises(ValueError, match="not classes"):
            model.fit(w.X, np.sign(np.round(w.y)))
    for kind in (Thief, Ensembler):
        with pytest.raises(ValueError, match="which the levels lack"):
            kind(HBoost(**params), [0, 1] * 12).fit(w.X, w.y)
    model = HBoost(**params).fit(w.X, w.y, X_future=w.X_future)
    for F in (w.X_future[:, :23], np.concatenate([w.X_future] * 2, axis=1)):
        with pytest.raises(ValueError, match="must cover 24 steps"):
            HBoost(**params).fit(w.X, w.y, X_future=F)
        with pytest.raises(ValueError, match="must cover 24 steps"):
            model.predict(w.X, X_future=F)


def test_tuning_does_not_compare_the_loss_of_one_step_with_that_of_a_horizon():
    pytest.importorskip("sklearn.model_selection")  # for the default split
    data, _ = series(600)
    w = make_windows(data[:, :1], 24, 6)
    space = {"strategy": ["trajectory", "recursive"]}
    with pytest.raises(ValueError, match="differ in strategy"):
        tune(small(), w.X, w.y, method="grid", space=space)
    found = tune(small(), w.X, w.y, method="grid", space=space, scoring="mae", cv=2)
    assert len(found.trials_) == 2
