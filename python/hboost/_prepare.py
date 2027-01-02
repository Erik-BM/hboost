"""What happens to the data between the user and the trees. ``HBoost``, ``Thief`` and ``Ensembler`` share it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from . import _transform
from ._encode import Encoders
from ._scale import Levels, Scaler
from ._windows import compact, overlap, without


class Samples(NamedTuple):
    """Windows and what belongs to them, with one entry per window each."""

    X: np.ndarray
    """``(N, T_in, F)``"""
    y: np.ndarray | None = None
    """``(N, T_out, K)``, or None in a forecast"""
    X_future: np.ndarray | None = None
    """``(N, T_out, F_future)``"""
    weight: np.ndarray | None = None
    """Laid out like ``y``"""
    init: np.ndarray | None = None
    """Laid out like ``y``, plus a last axis for quantiles or classes"""

    def part(self, rows: slice) -> Samples:
        return Samples(*(None if a is None else a[rows] for a in self))

    def hold_out(self, fraction: float) -> tuple[Samples, Samples]:
        """The windows to train on and the latest ``fraction`` of them. Those in between, whose targets overlap
        the latest ones, are left out."""
        if not 0 < fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")
        n, gap = len(self.X), overlap(self.X, self.y.shape[1])
        start = n - max(1, round(n * fraction))
        if start - gap < 1:
            raise ValueError(
                f"{n} windows are too few to hold out {n - start} and drop {gap} overlapping ones; "
                "pass eval_set instead"
            )
        return self.part(slice(0, start - gap)), self.part(slice(start, n))

    def hold_out_last(self, count: int) -> tuple[Samples, Samples]:
        """The windows to train on and the latest ``count`` of them, without those that overlap the latest."""
        start, gap = len(self.X) - count, overlap(self.X, self.y.shape[1])
        if start - gap < 1:
            raise ValueError(f"{len(self.X)} windows are too few to hold out {count} and drop {gap} overlapping ones")
        return self.part(slice(0, start - gap)), self.part(slice(start, len(self.X)))

    def packed(self) -> tuple:
        """What the core takes."""
        X, y, X_future, weight, init = self
        ahead = None if X_future is None else compact(X_future)
        return (compact(X), ahead, *(None if a is None else flat(a) for a in (y, weight, init)))


def read(
    X: np.ndarray,
    y: np.ndarray,
    X_future: np.ndarray | None,
    weight: np.ndarray | None,
    *,
    missing: float | None,
    code: float | None,
    table: bool = False,
    name: str = "",
) -> Samples:
    """The data of the user with all axes and NaN for ``missing``, which for targets is ``code``."""
    X, y = samples(X, f"{name}X", table, missing), np.asarray(y)
    outer, y = y.shape, _targets(y, table, code)
    X_future = None if X_future is None else windows(X_future, f"{name}X_future", missing)
    weight = _weights(weight, outer, y.shape)
    same_length(X=X, y=y, X_future=X_future)
    return Samples(X, y, X_future, weight)


def translated(
    model: Any, encoders: Encoders | None, data: Samples, history: Sequence[int], *, check: bool = False
) -> Samples:
    """``data`` with numbers for categories, and with the target and its past, the features ``history`` of ``X``,
    on the scale that the trees learn. With ``check`` the functions of the transform are tried on the target first.
    Bids are logarithms, whose floor the inverse does not undo, and only a ``baseline`` reads their past."""
    X, y, X_future = data[:3]
    if encoders is not None:
        X, X_future = encoders.apply(X, X_future)
    scale, bid = model._scale, model.objective == "bid"
    if scale is not None:
        if check and not bid:
            y = _transform.target(scale, y)
        elif y is not None:
            y = _transform.apply(scale[0], y, "transform")
        if not bid or model.baseline != "none":
            X = _transform.history(scale, X, history)
    return data._replace(X=X, y=y, X_future=X_future)


def fit_scaler(
    model: Any, encoders: Encoders | None, data: Samples, history: Sequence[int]
) -> tuple[Scaler, Levels]:
    """The scaler that ``model.normalize`` asks for, and what it finds in the windows of ``data``."""
    return Scaler.fit(
        model.normalize,
        data.X,
        0 if data.X_future is None else data.X_future.shape[2],
        [] if model._labels else history,
        model.normalize_future,
        "classes" if model._labels else model.objective,
        [] if encoders is None else encoders.encoded(),
    )


def scaled(
    scaler: Scaler, levels: Levels, data: Samples, horizon: int, *, labels: bool = False
) -> tuple[Samples, float]:
    """``data`` relative to the past of each window, and the factor between the loss there and in the units of the
    target. Classes, ``labels``, have no units."""
    X, y, X_future, weight, init = data
    X, X_future = scaler.past(X, levels), scaler.ahead(X_future, levels, horizon)
    if labels:
        return Samples(X, y, X_future, weight, init), 1.0
    unit = 1.0
    if y is not None:
        weight, unit = scaler.weigh(weight, y, levels)
        y = scaler.shrink(y, levels)
    init = None if init is None else scaler.shrink(init, levels)
    return Samples(X, y, X_future, weight, init), unit


def windows(a: np.ndarray, name: str, missing: float | None) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim != 3 or 0 in a.shape:
        raise ValueError(f"{name} must be a non-empty (samples, time, features) array, got {a.shape}")
    return without(a, missing)


def samples(a: np.ndarray, name: str, table: bool, missing: float | None) -> np.ndarray:
    """Windows; the rows of a table become windows of one step."""
    a = np.asarray(a)
    if table != (a.ndim == 2):
        kind = "a (samples, features) table" if table else "(samples, time, features) windows, not a table"
        raise ValueError(f"{name} must be {kind}, got {a.shape}")
    return windows(a[:, None] if table else a, name, missing)


def same_length(**arrays: np.ndarray | None) -> None:
    sizes = {k: len(v) for k, v in arrays.items() if v is not None}
    if len(set(sizes.values())) > 1:
        raise ValueError(f"arrays differ in number of samples: {sizes}")


def flat(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32).reshape(-1)


def _targets(y: np.ndarray, table: bool, missing: float | None) -> np.ndarray:
    shape = y.shape
    if table and y.ndim == 3:
        raise ValueError(f"X must be (samples, time, features) windows for y of shape {shape}, not a table")
    if table:
        y = y[:, None] if y.ndim in (1, 2) else np.empty(0)
    if y.ndim == 2:
        y = y[:, :, None]
    if y.ndim != 3 or 0 in y.shape:
        want = "(samples[, targets])" if table else "(samples, horizon[, targets])"
        raise ValueError(f"y must have shape {want}, got {shape}")
    return without(y, missing)


def _weights(given: Any, outer: tuple[int, ...], inner: tuple[int, ...]) -> np.ndarray | None:
    """One weight per target of shape ``inner``, which the user knows as ``outer``."""
    if given is None:
        return None
    given = np.asarray(given, float)
    if given.shape == outer:
        return given.reshape(inner)
    if given.shape == outer[:1]:
        return np.broadcast_to(given.reshape(-1, 1, 1), inner)
    raise ValueError(
        f"sample_weight has shape {given.shape}, expected {outer} like y, or {outer[:1]} for one per window"
    )
