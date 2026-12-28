"""Turning ordered series into windows, and ordered cross-validation over them."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from numbers import Real
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import as_strided, sliding_window_view


class WindowSet(NamedTuple):
    X: np.ndarray
    """``(N, T_in, F)`` lookback windows."""
    y: np.ndarray
    """``(N, T_out, K)`` values that follow each window."""
    X_future: np.ndarray | None
    """``(N, T_out, F_future)`` inputs known in advance for the forecast steps."""
    origins: np.ndarray
    """``(N,)`` position in the series of each window's first forecast step."""


def make_windows(
    series: np.ndarray,
    input_length: int,
    horizon: int,
    *,
    stride: int = 1,
    targets: Sequence[int] | None = None,
    future: np.ndarray | None = None,
) -> WindowSet:
    """Cut a ``(T, F)`` series into (past, future) pairs without copying it.

    ``targets`` selects the columns to forecast (default: all). ``future`` is a ``(T, F_future)``
    array on the same time axis holding inputs that are known ahead of time.
    """
    series = _as_2d(series, "series")
    if min(input_length, horizon, stride) < 1:
        raise ValueError("input_length, horizon and stride must be positive")
    if len(series) < input_length + horizon:
        raise ValueError(f"series of {len(series)} steps is too short for {input_length} + {horizon}")

    X = cut(series[:-horizon], input_length, stride)
    y_source = series if targets is None else series[:, list(targets)]
    y = cut(y_source[input_length:], horizon, stride)
    X_future = None
    if future is not None:
        future = _as_2d(future, "future")
        if len(future) != len(series):
            raise ValueError(f"future has {len(future)} steps but series has {len(series)}")
        X_future = cut(future[input_length:], horizon, stride)
    return WindowSet(X, y, X_future, input_length + stride * np.arange(len(X)))


def cut(series: np.ndarray, length: int, stride: int) -> np.ndarray:
    """Windows ``(N, length, F)`` of a ``(T, F)`` series, as views of it."""
    return sliding_window_view(series, length, axis=0)[::stride].swapaxes(1, 2)


def rolling_origin_splits(
    n_samples: int,
    *,
    n_splits: int,
    test_size: int,
    horizon: int,
    stride: int = 1,
    max_train_size: int | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(train, test)`` window indices for consecutive test blocks at the end of the data.

    Training windows whose targets overlap the test block are left out. ``stride`` is the number
    of time steps between consecutive windows.
    """
    if min(n_splits, test_size) < 1:
        raise ValueError("n_splits and test_size must be positive")
    gap = purge_gap(horizon, stride)
    if n_samples - n_splits * test_size - gap < 1:
        raise ValueError("not enough samples for the requested splits")
    for start in range(n_samples - n_splits * test_size, n_samples, test_size):
        stop = start - gap
        first = 0 if max_train_size is None else max(0, stop - max_train_size)
        yield np.arange(first, stop), np.arange(start, start + test_size)


def purge_gap(horizon: int, stride: int) -> int:
    """Windows to drop so that no training target reaches into the block that follows."""
    return -(-horizon // stride) - 1


def overlap(X: np.ndarray, horizon: int) -> int:
    """The ``purge_gap`` of windows. Copies do not reveal their spacing, so it assumes the worst case of one
    step."""
    stride = compact(X[:2])[4]
    return purge_gap(horizon, stride if stride < X.shape[1] else 1)


def compact(X: np.ndarray) -> tuple[np.ndarray, int, int, int, int]:
    """Describe ``(N, T, F)`` windows as one buffer plus a stride.

    Sliding views of a series are recognised from their memory strides and stored once.
    Anything else becomes back-to-back windows, i.e. ``stride == T``.
    """
    n, length, n_features = X.shape
    step, inner = X.strides[0], X.strides[1]
    stride = length
    if n > 1 and length > 1 and inner > 0 and step % inner == 0 and 1 <= step // inner < length:
        stride = step // inner
        rows = (n - 1) * stride + length
        X = as_strided(X, (rows, n_features), X.strides[1:], writeable=False)
    values = np.ascontiguousarray(X, dtype=np.float32).reshape(-1)
    return values, n_features, n, length, stride


def without(a: np.ndarray, missing: float | None) -> np.ndarray:
    """``(N, T, F)`` windows with NaN for ``missing`` and for infinities. Overlapping windows stay views
    of one series, and an array that holds neither is returned as it is."""
    if missing is not None and (not isinstance(missing, Real) or isinstance(missing, bool)):
        raise ValueError(f"missing must be a number or None, got {missing!r}")
    with np.errstate(over="ignore"):  # What the trees cannot store counts as infinite too.
        values, n_features, _, length, stride = compact(a)
    bad = np.isinf(values)
    if missing is not None:
        bad |= values == np.float32(missing)
    if not bad.any():
        return a
    series = np.where(bad, np.float32(np.nan), values).reshape(-1, n_features)
    return cut(series, length, stride)


def _as_2d(a: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must have shape (T,) or (T, F), got {a.shape}")
    return a
