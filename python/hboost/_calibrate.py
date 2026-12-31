"""Rolling calibration of quantile forecasts by their latest errors."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def calibrate(
    forecast: np.ndarray,
    y: np.ndarray,
    quantiles: Sequence[float],
    *,
    window: int = 90,
    delay: int = 0,
    missing: float | None = -99999.0,
) -> np.ndarray:
    """Quantile forecasts, each shifted by what its errors on the latest windows say it was off by.

    A quantile model that fits its training data closely is too sure of itself on new data. For every
    window, this adds to each quantile that quantile of ``y - forecast`` over the ``window`` windows
    before it, so only the past is used. It takes the forecasts of any model.

    Parameters
    ----------
    forecast
        Forecasts of consecutive windows in time order, as ``predict`` returns them: ``(N, T_out, Q)``,
        ``(N, T_out, K, Q)`` with several targets, or ``(N, Q)``. The model should not have trained on them,
        or their errors are too small.
    y
        The targets, laid out like ``forecast`` without its last axis. Those that are not known yet, such as
        of the window to forecast now, are NaN. The steps of a window are pooled, targets are not. For a
        table with several targets, pass ``(N, 1, K)``.
    quantiles
        The levels of the last axis of ``forecast``.
    window
        How many earlier windows the errors come from. The first ones have fewer, and the very first is
        returned as it was.
    delay
        How many of the windows just before one to leave out, as their targets are not all known when it is
        forecast. 0 if a window starts after the one before it has ended, else at least
        ``ceil(T_out / stride) - 1``.
    missing
        A value that marks a missing target, next to NaN.

    Returns
    -------
    numpy.ndarray
        The calibrated forecasts, shaped like ``forecast`` and sorted along the last axis.
    """
    out = np.array(forecast, float)
    y = np.array(y, float)
    levels = np.asarray(quantiles, float)
    if levels.ndim != 1 or not ((levels > 0) & (levels < 1)).all() or (np.diff(levels) <= 0).any():
        raise ValueError("quantiles must be increasing and strictly between 0 and 1")
    if out.ndim < 2 or out.shape[-1] != len(levels):
        raise ValueError(f"the last axis of forecast must have one value per quantile, {len(levels)}")
    if out.shape[:-1] != y.shape:
        raise ValueError(f"y must have the shape of forecast without its last axis, {out.shape[:-1]}, not {y.shape}")
    if window < 1:
        raise ValueError("window must be at least 1")
    if delay < 0:
        raise ValueError("delay must be at least 0")
    if missing is not None:
        y[y.astype(np.float32) == np.float32(missing)] = np.nan
    errors = y[..., None] - out
    # One row per window and step (or one, for a table), then targets and quantiles.
    steps = y.shape[1] if y.ndim > 1 else 1
    errors = errors.reshape(len(y), steps, *out.shape[min(y.ndim, 2) :])
    for t in range(delay + 1, len(out)):
        past = errors[max(0, t - delay - window) : t - delay]
        past = past.reshape(-1, *past.shape[2:])
        for q, level in enumerate(levels):
            known = past[..., q].reshape(len(past), -1)
            for k, column in enumerate(known.T):
                column = column[~np.isnan(column)]
                if len(column):
                    at = (t, ...) if y.ndim < 3 else (t, slice(None), k)
                    out[(*at, q)] += np.quantile(column, level)
    return np.sort(out, axis=-1)
