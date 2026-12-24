"""A function of the target chosen by the user, and its inverse."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ._windows import compact

Transform = tuple[Callable[[np.ndarray], Any], Callable[[np.ndarray], Any]]


def apply(function: Callable, values: np.ndarray, name: str) -> np.ndarray:
    """``function`` of every value; missing values stay missing."""
    values = np.asarray(values, float)
    out = np.asarray(function(values), float)
    if out.shape != values.shape:
        raise ValueError(f"{name} turned shape {values.shape} into {out.shape}; it must keep the shape")
    lost = np.isfinite(values) & ~np.isfinite(out)
    if lost.any():
        raise ValueError(f"{name} has no finite value for {lost.sum()} numbers, such as {values[lost][0]:g}")
    return np.where(np.isnan(values), np.nan, out)


def target(transform: Any, y: np.ndarray) -> np.ndarray:
    """The transformed target, after checking on it that the pair of functions works."""
    if not (isinstance(transform, (tuple, list)) and len(transform) == 2 and all(map(callable, transform))):
        raise ValueError(f"transform must be a pair (function, inverse), got {transform!r}")
    out = apply(transform[0], y, "transform")
    known = np.unique(np.asarray(y, float)[~np.isnan(y)])
    if len(known):
        there = apply(transform[0], known, "transform")
        if (np.diff(there) < 0).any():
            raise ValueError("transform must rise with its input everywhere")
        back = apply(transform[1], there, "the inverse of transform")
        if not np.allclose(back, known, rtol=1e-3, atol=1e-3 * known.std()):
            worst = np.abs(back - known).argmax()
            raise ValueError(
                f"the inverse of transform does not undo it: {known[worst]:g} comes back as {back[worst]:g}"
            )
    return out.astype(np.float32)


def history(transform: Transform, X: np.ndarray, features: Sequence[int]) -> np.ndarray:
    """``X`` with the past of the targets transformed. Overlapping windows stay views of one series."""
    if not all(0 <= f < X.shape[2] for f in features):
        raise ValueError(f"target_features {list(features)} must name features of X, which has {X.shape[2]}")
    if not len(features):
        return X
    values, n_features, _, length, stride = compact(X)
    series = values.reshape(-1, n_features).copy()
    own = list(features)
    series[:, own] = apply(transform[0], series[:, own], "transform")
    return np.lib.stride_tricks.sliding_window_view(series, length, axis=0)[::stride].swapaxes(1, 2)


def restore(transform: Transform, forecast: np.ndarray) -> np.ndarray:
    return apply(transform[1], forecast, "the inverse of transform").astype(np.float32)
