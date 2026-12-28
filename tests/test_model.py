import pickle

import numpy as np
import pytest
from hboost import HBoost, make_windows


def daily_series(days=120, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(days * 24)
    driver = rng.normal(size=t.size)
    y = 10 + 5 * np.sin(2 * np.pi * t / 24) + 3 * driver + 0.3 * rng.normal(size=t.size)
    return y, driver


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


@pytest.fixture(scope="module")
def windows():
    y, driver = daily_series()
    return make_windows(y, input_length=48, horizon=24, stride=6, future=driver[:, None])


def test_output_keeps_the_layout_of_the_targets(windows):
    X, y = windows.X, windows.y
    small = dict(n_estimators=3)
    assert HBoost(**small).fit(X, y).predict(X[:5]).shape == (5, 24, 1)
    assert HBoost(**small).fit(X, y[:, :, 0]).predict(X[:5]).shape == (5, 24)
    q = HBoost(objective="quantile", quantiles=[0.1, 0.9], **small)
    assert q.fit(X, y).predict(X[:5]).shape == (5, 24, 1, 2)


def test_multiple_targets_land_in_their_own_column():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 6, 2))
    y = np.stack([np.sign(X[:, -1, :1]) * [1, 2, 3], 50 + np.sign(X[:, -2, 1:]) * [3, 2, 1]], axis=2)
    pred = HBoost(n_estimators=100, learning_rate=0.2, max_leaves=8).fit(X, y).predict(X)
    clear = (np.abs(X[:, -1, 0]) > 0.1) & (np.abs(X[:, -2, 1]) > 0.1)  # Away from the jump.
    assert np.abs(pred - y)[clear].max() < 0.3


def test_step_strategy_exploits_known_future_inputs(windows):
    X, y, F = windows.X, windows.y, windows.X_future
    n = 300
    model = HBoost(strategy="step", seasonal_lags=[24], n_estimators=150, learning_rate=0.1)
    pred = model.fit(X[:n], y[:n], X_future=F[:n]).predict(X[n + 4 :], X_future=F[n + 4 :])
    # The driver alone moves the target by 3; ignoring it cannot do better than that.
    assert rmse(pred, y[n + 4 :]) < 1.5
    assert {d["kind"] for d in model.feature_importances()} >= {"future_aligned", "step"}


def test_causal_strategy_uses_future_inputs_up_to_each_step(windows):
    X, y, F = windows.X, windows.y, windows.X_future
    model = HBoost(strategy="causal", n_estimators=60, learning_rate=0.1)
    model.fit(X[:-40], y[:-40], X_future=F[:-40])
    pred = model.predict(X[-40:], X_future=F[-40:])
    assert pred.shape == (40, 24, 1)
    assert rmse(pred, y[-40:]) < 0.6 * rmse(y[-40:], y[:-40].mean(axis=0))
    assert (model.n_rounds_, model.n_trees_) == (60, 60 * 24)

    later = F[-40:].copy()
    later[:, 12:] = 0
    changed = model.predict(X[-40:], X_future=later)
    np.testing.assert_array_equal(changed[:, :12], pred[:, :12])
    assert not np.array_equal(changed[:, 12:], pred[:, 12:])



def test_neighbors_and_extrapolation_survive_saving(windows, tmp_path):
    X, y, F = windows.X, windows.y, windows.X_future
    for neighbors, expected in [(2, {-2, -1, 1, 2}), ((1, 0), {-1})]:
        model = HBoost(strategy="step", neighbors=neighbors, extrapolate=True, n_estimators=40)
        pred = model.fit(X, y, X_future=F).predict(X, X_future=F)
        offsets = {i["offset"] for i in model.feature_importances() if i["kind"] == "forecast"}
        assert offsets and offsets <= expected
        model.save(tmp_path / "model.json")
        loaded = HBoost.load(tmp_path / "model.json")
        np.testing.assert_array_equal(loaded.predict(X, X_future=F), pred)


def test_extrapolation_follows_a_trend_past_the_training_range():
    x = np.random.default_rng(3).uniform(0, 1, size=(800, 1, 1))
    y = 10 * x[:, :, 0]
    outside = np.array([1.02]).reshape(1, 1, 1)
    kwargs = dict(n_estimators=200, learning_rate=0.1, max_bins=32, linear_leaves=False)
    flat, line = (
        HBoost(extrapolate=e, **kwargs).fit(x, y).predict(outside).item() for e in (False, True)
    )
    assert flat < 10
    assert line == pytest.approx(10.2, abs=0.1)


def test_monotone_inputs_only_move_the_forecast_one_way(windows, tmp_path):
    X, y, F = windows.X, windows.y, windows.X_future
    n_past, n_future = X.shape[2], F.shape[2]
    kwargs = dict(strategy="step", n_estimators=30, learning_rate=0.2)
    listed = HBoost(monotone=[1] + [0] * (n_past - 1), monotone_future={0: -1}, **kwargs)
    model = HBoost(monotone={0: 1}, monotone_future=[-1] + [0] * (n_future - 1), **kwargs)
    pred = model.fit(X, y, X_future=F).predict(X, X_future=F)
    np.testing.assert_array_equal(listed.fit(X, y, X_future=F).predict(X, X_future=F), pred)
    up, lower = X.copy(), F.copy()
    up[:, :, 0] += 0.3
    lower[:, :, 0] -= 0.3
    assert (model.predict(up, X_future=F) >= pred - 1e-5).all()
    assert (model.predict(X, X_future=lower) >= pred - 1e-5).all()
    model.save(tmp_path / "model.json")
    loaded = HBoost.load(tmp_path / "model.json")
    np.testing.assert_array_equal(loaded.predict(X, X_future=F), pred)
    assert loaded.fit(X, y, X_future=F).monotone == {0: 1}
    for wrong in ({n_past: 1}, [1] * (n_past + 1), {0: 2}):
        with pytest.raises(ValueError, match="monotone"):
            HBoost(monotone=wrong, **kwargs).fit(X, y, X_future=F)


def test_linear_leaves_need_fewer_trees_and_survive_saving(tmp_path):
    x = np.random.default_rng(4).uniform(0, 1, size=(800, 1, 1))
    y = 10 * x[:, :, 0]
    kwargs = dict(n_estimators=20, learning_rate=0.5, max_leaves=2)
    flat, line = (HBoost(linear_leaves=v, **kwargs).fit(x, y) for v in (False, True))
    assert rmse(line.predict(x), y) < 0.1 * rmse(flat.predict(x), y)
    line.save(tmp_path / "model.json")
    loaded = HBoost.load(tmp_path / "model.json")
    np.testing.assert_array_equal(loaded.predict(x), line.predict(x))


def test_line_trim_keeps_a_spike_from_running_away(tmp_path):
    x = np.random.default_rng(5).uniform(0, 1, size=(800, 1, 1))
    y = 10 * x[:, :, 0]
    x[::400], y[::400] = 5, 10  # Two spikes, too few to have a leaf of their own or to tilt a line.
    kwargs = dict(objective="l1", n_estimators=30, learning_rate=0.3, max_leaves=2, min_samples_leaf=300)
    spike = np.full((1, 1, 1), 5.0)
    full, trimmed = (HBoost(line_trim=t, **kwargs).fit(x, y) for t in (0.0, 0.1))
    assert full.predict(spike).item() > 30
    assert trimmed.predict(spike).item() == pytest.approx(10, abs=1)
    trimmed.save(tmp_path / "model.json")
    loaded = HBoost.load(tmp_path / "model.json")
    assert loaded.line_trim == 0.1
    np.testing.assert_array_equal(loaded.predict(x), trimmed.predict(x))
    with pytest.raises(ValueError, match="line_trim"):
        HBoost(line_trim=0.5, **kwargs).fit(x, y)


def test_models_from_before_line_trim_load_and_forecast_the_same():
    x = np.random.default_rng(6).uniform(0, 1, size=(200, 1, 1))
    model = HBoost(n_estimators=5).fit(x, 10 * x[:, :, 0])
    state = model._state()
    del state["line_trim"]
    core = state["_model"]
    assert '"line_trim":0.0,' in core
    state["_model"] = core.replace('"line_trim":0.0,', "")
    old = HBoost._from_state(state)
    assert old.line_trim == 0
    np.testing.assert_array_equal(old.predict(x), model.predict(x))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_overlapping_views_and_copies_train_the_same_model(dtype):
    model = dict(n_estimators=5, rolling_windows=[12])
    view = np.lib.stride_tricks.sliding_window_view(np.arange(500, dtype=dtype) % 37, 48)[:, :, None]
    y = np.random.default_rng(0).normal(size=(len(view), 3))
    a = HBoost(**model).fit(view, y).predict(view)
    b = HBoost(**model).fit(view.copy(), y).predict(view.copy())
    np.testing.assert_array_equal(a, b)


def test_unusual_memory_layouts_are_read_correctly():
    X = np.random.default_rng(0).normal(size=(200, 8, 3)).astype(np.float32)
    y = np.sign(X[:, 2, 1])[:, None]
    model = HBoost(n_estimators=5).fit(X, y)
    want = model.predict(X)
    np.testing.assert_array_equal(model.predict(np.asfortranarray(X)), want)
    np.testing.assert_array_equal(model.predict(X[::-1])[::-1], want)
    constant = np.broadcast_to(X[:1, :1], X.shape)
    np.testing.assert_array_equal(model.predict(constant), model.predict(constant.copy()))


def test_validation_is_the_latest_block_and_training_targets_stop_before_it():
    # Targets jump inside the validation block. Any training window whose target reached
    # into that block would lift the constant forecast above zero.
    series = np.zeros(400)
    series[300:] = 1000.0
    w = make_windows(series, input_length=10, horizon=20)
    n_val = int((w.origins >= 300).sum())
    model = HBoost(
        n_estimators=2, early_stopping_rounds=1, validation_fraction=n_val / len(w.y), learning_rate=1e-6
    ).fit(w.X, w.y)
    assert np.abs(model.predict(np.zeros((1, 10, 1)))).max() == 0
    assert model.n_validation_ == n_val
    assert model.n_train_ == len(w.y) - n_val - 19


def test_explicit_eval_set_is_used_as_given(windows):
    X, y = windows.X, windows.y
    model = HBoost(n_estimators=4).fit(X[:300], y[:300], eval_set=(X[310:], y[310:]))
    assert len(model.evals_result_["eval"]) == len(model.evals_result_["train"]) == 4
    want = np.mean((model.predict(X[310:]) - y[310:]) ** 2)
    assert model.evals_result_["eval"][-1] == pytest.approx(want, rel=1e-5)


def test_saved_and_pickled_models_predict_the_same(windows, tmp_path):
    X, y = windows.X, windows.y[:, :, 0]
    model = HBoost(n_estimators=5, baseline=("seasonal", 24)).fit(X, y)
    model.save(tmp_path / "m.json")
    for again in (HBoost.load(tmp_path / "m.json"), pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(again.predict(X), model.predict(X))
        assert again.get_params() == model.get_params()


def test_most_rounds_can_skip_inputs_that_gained_little(windows, tmp_path):
    X, y, F = windows.X, windows.y, windows.X_future
    params = dict(strategy="step", seasonal_lags=[24], n_estimators=40, learning_rate=0.1)
    plain = HBoost(**params).fit(X, y, X_future=F)
    np.testing.assert_array_equal(
        HBoost(colsample_gain=1.0, **params).fit(X, y, X_future=F).predict(X, X_future=F),
        plain.predict(X, X_future=F),
    )
    model = HBoost(colsample_gain=0.2, n_jobs=1, **params).fit(X, y, X_future=F)
    pred = model.predict(X, X_future=F)
    assert len(model.feature_importances()) < len(plain.feature_importances())
    assert rmse(pred, y) < 1.2 * rmse(plain.predict(X, X_future=F), y)
    more = HBoost(colsample_gain=0.2, n_jobs=3, **params).fit(X, y, X_future=F)
    np.testing.assert_array_equal(more.predict(X, X_future=F), pred)
    model.save(tmp_path / "model.json")
    loaded = HBoost.load(tmp_path / "model.json")
    np.testing.assert_array_equal(loaded.predict(X, X_future=F), pred)
    assert loaded.get_params()["colsample_gain"] == 0.2


def test_params_can_be_read_and_changed():
    model = HBoost(max_leaves=7)
    assert model.get_params()["max_leaves"] == 7
    assert model.set_params(max_leaves=9).max_leaves == 9
    with pytest.raises(ValueError, match="leaves"):
        model.set_params(leaves=3)


@pytest.mark.parametrize(
    "params, message",
    [
        (dict(objective="mse"), "objective"),
        (dict(baseline="naive"), "baseline"),
        (dict(objective="quantile"), "quantiles"),
        (dict(max_leaves=1), "max_leaves"),
        (dict(min_samples_leaf=-1), "invalid"),
        (dict(rolling_windows=[99]), "rolling_windows"),
        (dict(colsample_gain=0.0), "colsample_gain"),
    ],
)
def test_bad_parameters_raise_value_errors(windows, params, message):
    with pytest.raises(ValueError, match=message):
        HBoost(**params).fit(windows.X, windows.y)


def test_bad_arrays_raise_value_errors(windows):
    X, y = windows.X, windows.y
    model = HBoost(n_estimators=1)
    with pytest.raises(ValueError, match="fitted"):
        model.predict(X)
    with pytest.raises(ValueError, match="X must"):
        model.fit(X[:, :, 0], y)
    with pytest.raises(ValueError, match="samples"):
        model.fit(X, y[:-1])
    with pytest.raises(ValueError, match="future"):
        model.fit(X, y).predict(X, X_future=windows.X_future)


def test_interrupting_a_callback_stops_training(windows):
    def stop(round, train, eval):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        HBoost(n_estimators=1000).fit(windows.X, windows.y, callback=stop)


def test_numpy_arrays_are_fine_as_parameters():
    model = HBoost(rolling_windows=np.array([2, 3]), monotone=np.array([1, 0]))
    assert repr(model) == "HBoost(rolling_windows=array([2, 3]), monotone=array([1, 0]))"


def test_early_stopping_needs_targets_to_score(windows):
    X, y = windows.X, windows.y
    gaps, zeros = np.full_like(y[:50], np.nan), np.zeros(50)
    for held_out in ((X[:50], gaps), (X[:50], y[:50], None, zeros)):
        with pytest.raises(ValueError, match="evaluation target"):
            HBoost(n_estimators=5, early_stopping_rounds=2).fit(X, y, eval_set=held_out)
    # Without early stopping nothing depends on the score.
    assert HBoost(n_estimators=5).fit(X, y, eval_set=(X[:50], gaps)).n_trees_ == 5
