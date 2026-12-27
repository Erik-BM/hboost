import numpy as np
import pytest
from hboost import make_windows, rolling_origin_splits


def test_windows_line_up_past_target_and_future():
    t = np.arange(10.0)
    series = np.column_stack([t, 100 + t])
    w = make_windows(series, input_length=3, horizon=2, stride=2, targets=[1], future=-t[:, None])
    assert w.X[1, :, 0].tolist() == [2, 3, 4]
    assert w.y[1, :, 0].tolist() == [105, 106]
    assert w.X_future[1, :, 0].tolist() == [-5, -6]
    assert w.origins.tolist() == [3, 5, 7]
    assert (w.X.shape, w.y.shape) == ((3, 3, 2), (3, 2, 1))


def test_windows_are_views_of_the_series():
    series = np.zeros((1000, 2))
    assert np.shares_memory(make_windows(series, 100, 10).X, series)


def test_univariate_series_is_accepted():
    w = make_windows(np.arange(6.0), 2, 1)
    assert w.X.shape == (4, 2, 1)
    assert w.y[:, 0, 0].tolist() == [2, 3, 4, 5]
    assert w.X_future is None


def test_too_short_series_is_rejected():
    with pytest.raises(ValueError, match="too short"):
        make_windows(np.zeros(5), 4, 2)


def test_splits_train_only_on_targets_finished_before_the_test_block():
    horizon, stride = 24, 6
    folds = list(rolling_origin_splits(200, n_splits=3, test_size=20, horizon=horizon, stride=stride))
    assert [f[1][0] for f in folds] == [140, 160, 180]
    for train, test in folds:
        last_train_target = train[-1] * stride + horizon - 1
        assert last_train_target < test[0] * stride
        assert (train[-1] + 1) * stride + horizon - 1 >= test[0] * stride, "purges no more than needed"


def test_splits_can_limit_training_history():
    (train, _), = rolling_origin_splits(100, n_splits=1, test_size=10, horizon=1, max_train_size=30)
    assert train.tolist() == list(range(60, 90))


@pytest.mark.parametrize("wrong", [{"n_splits": 0}, {"n_splits": -1}, {"test_size": 0}, {"test_size": -5}])
def test_splits_need_a_positive_number_and_size(wrong):
    with pytest.raises(ValueError, match="must be positive"):
        list(rolling_origin_splits(100, **{"n_splits": 2, "test_size": 5, "horizon": 1} | wrong))
