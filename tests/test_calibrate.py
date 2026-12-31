import numpy as np
import pytest
from hboost import calibrate

LEVELS = [0.1, 0.5, 0.9]


def narrow(shape, seed=0):
    """Forecasts that are far too narrow for targets drawn from a standard normal, shifted up by 3."""
    y = np.random.default_rng(seed).normal(3, 1, shape)
    forecast = np.broadcast_to([-0.1, 0.0, 0.1], (*shape, 3)).copy()
    return forecast, y


def test_narrow_and_shifted_forecasts_become_calibrated():
    forecast, y = narrow((600, 24))
    out = calibrate(forecast, y, LEVELS, window=100)
    below = (y[100:, :, None] <= out[100:]).mean((0, 1))
    np.testing.assert_allclose(below, LEVELS, atol=0.01)


def test_a_window_is_corrected_by_the_errors_before_it_only():
    forecast, y = narrow((50, 4))
    out = calibrate(forecast, y, LEVELS, window=10)
    errors = y[20:30, :, None] - forecast[20:30]
    shift = [np.quantile(errors[..., q], level) for q, level in enumerate(LEVELS)]
    np.testing.assert_allclose(out[30], np.sort(forecast[30] + shift, axis=-1))
    later = y.copy()
    later[30:] += 100
    np.testing.assert_array_equal(calibrate(forecast, later, LEVELS, window=10)[:31], out[:31])


def test_delay_leaves_out_the_latest_windows():
    forecast, y = narrow((50, 4))
    out = calibrate(forecast, y, LEVELS, window=10, delay=3)
    unknown = y.copy()
    unknown[27:30] += 100
    np.testing.assert_array_equal(calibrate(forecast, unknown, LEVELS, window=10, delay=3)[30], out[30])


def test_windows_without_history_are_left_as_they_were():
    forecast, y = narrow((10, 4))
    out = calibrate(forecast, y, LEVELS, delay=2)
    np.testing.assert_array_equal(out[:3], forecast[:3])
    assert not np.array_equal(out[3], forecast[3])


def test_missing_targets_do_not_count():
    forecast, y = narrow((20, 4))
    y[-1] = np.nan  # Not known yet, as when forecasting.
    y[5, 2] = -99999.0
    out = calibrate(forecast, y, LEVELS, window=10)
    gaps = np.where(y == -99999.0, np.nan, y)
    np.testing.assert_array_equal(out, calibrate(forecast, gaps, LEVELS, window=10, missing=None))
    assert np.isfinite(out).all()


def test_every_target_is_calibrated_by_its_own_errors():
    forecast, y = narrow((40, 4, 2))
    y[..., 1] += 10
    out = calibrate(forecast, y, LEVELS, window=10)
    for k in range(2):
        np.testing.assert_array_equal(out[:, :, k], calibrate(forecast[:, :, k], y[:, :, k], LEVELS, window=10))


def test_forecasts_of_a_table_are_calibrated():
    forecast, y = narrow((40,))
    out = calibrate(forecast, y, LEVELS, window=10)
    np.testing.assert_array_equal(out, calibrate(forecast[:, None], y[:, None], LEVELS, window=10)[:, 0])


def test_forecasts_stay_sorted_and_the_input_is_not_changed():
    forecast, y = narrow((40, 4))
    forecast = forecast * [30, 0, 30]  # A range that is far too wide gets quantiles that would cross.
    before = forecast.copy()
    out = calibrate(forecast, y, LEVELS, window=5)
    assert (np.diff(out, axis=-1) >= 0).all()
    np.testing.assert_array_equal(forecast, before)


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(quantiles=[0.5, 0.1, 0.9]), "increasing"),
        (dict(quantiles=[0.1, 0.9]), "quantile"),
        (dict(y=np.zeros((10, 3))), "shape"),
        (dict(window=0), "window"),
        (dict(delay=-1), "delay"),
    ],
)
def test_wrong_arguments_are_refused(change, message):
    forecast, y = narrow((10, 4))
    args = dict(forecast=forecast, y=y, quantiles=LEVELS) | change
    with pytest.raises(ValueError, match=message):
        calibrate(**args)
