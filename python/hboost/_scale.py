"""Windows on a common scale: every input relative to its own past."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# How an error's scale enters the loss, so that training still minimises it in the original units.
# Classes have no units.
_POWER = {"l2": 2, "l1": 1, "quantile": 1, "classes": 0}


KINDS = ("none", "mean", "median")

Levels = tuple[np.ndarray, np.ndarray]
"""Center and scale of every window and past feature."""


@dataclass
class Scaler:
    """Subtracts the center of each window's past and divides by its spread over the typical one, so
    that values keep the size they usually have."""

    kind: str
    center: list[float]  # Typical center of each past feature: the median over the training windows,
    spread: list[float]  # and its typical spread.
    targets: list[int]  # Past feature that scales each target.
    future: list[list[int]]  # Pairs of a future feature and the past feature that scales it.
    n_future: int
    power: int
    fixed: list[int]  # Past features that keep their values.

    @classmethod
    def fit(
        cls,
        kind: str,
        X: np.ndarray,
        n_future: int,
        targets: Sequence[int],
        future: Mapping[int, int] | None,
        objective: str,
        fixed: Sequence[int] = (),
    ) -> tuple[Scaler, Levels]:
        """The scaler for these windows, and their levels."""
        if objective not in _POWER:
            raise ValueError(
                f"normalize does not work with objective {objective!r}, whose loss depends on the scale"
            )
        n_past, future = X.shape[2], dict(future or {})
        if not all(0 <= f < n_past for f in targets):
            raise ValueError(f"target_features {list(targets)} must name features of X, which has {n_past}")
        if not all(0 <= a < n_future and 0 <= b < n_past for a, b in future.items()):
            raise ValueError(
                f"normalize_future must map features of X_future ({n_future}) to features of X ({n_past}), got {future}"
            )
        center, spread = _summary(X, kind)
        # A constant window says nothing about the usual spread.
        usual = np.where(spread > 0, spread, np.nan)
        scaler = cls(
            kind,
            _typical(center, 0.0),
            _typical(usual, 1.0),
            [int(f) for f in targets],
            [[int(a), int(b)] for a, b in future.items()],
            n_future,
            _POWER[objective],
            list(fixed),
        )
        return scaler, scaler._levels(center, spread)

    def levels(self, X: np.ndarray) -> Levels:
        if X.shape[2] != len(self.spread):
            raise ValueError(f"X has {X.shape[2]} features, expected {len(self.spread)}")
        return self._levels(*_summary(X, self.kind))

    def _levels(self, center: np.ndarray, spread: np.ndarray) -> Levels:
        typical = np.array(self.spread)
        center[:, self.fixed], spread[:, self.fixed] = 0, typical[self.fixed]
        center = np.where(np.isnan(center), self.center, center)
        spread = np.where(np.isnan(spread), typical, spread)
        # A quiet past must not blow up what follows it.
        return center, np.maximum(spread, 0.05 * typical) / typical

    def past(self, X: np.ndarray, levels: Levels) -> np.ndarray:
        center, scale = levels
        return ((X - center[:, None]) / scale[:, None]).astype(np.float32)

    def ahead(self, X_future: np.ndarray | None, levels: Levels, horizon: int) -> Any:
        """The future inputs, those with a past on its scale."""
        got = None if X_future is None else X_future.shape[1:]
        if got != ((horizon, self.n_future) if self.n_future else None):
            raise ValueError(
                f"X_future has shape (N, *{got}), expected {self.n_future} features for {horizon} steps"
            )
        if X_future is None:
            return None
        center, scale = levels
        out = np.array(X_future, float)
        for to, source in self.future:
            out[:, :, to] = (out[:, :, to] - center[:, None, source]) / scale[:, None, source]
        return out.astype(np.float32)

    def with_levels(
        self,
        X_future: np.ndarray | None,
        levels: Levels,
        horizon: int,
        every_step: bool,
    ) -> np.ndarray:
        """Future inputs followed by the center and spread of each past feature. Without
        ``every_step`` only the first step holds them: a trajectory needs them just once."""
        center, scale = levels
        flat = np.hstack([center, scale * self.spread]).astype(np.float32)
        extra = np.full((len(flat), horizon, flat.shape[1]), np.nan, np.float32)
        extra[:, : horizon if every_step else 1] = flat[:, None]
        return extra if X_future is None else np.concatenate([X_future, extra], axis=2)

    def shrink(self, y: np.ndarray, levels: Levels) -> np.ndarray:
        """``(N, T, K)`` targets, or ``(N, T, K, Q)`` forecasts of quantiles, on the common scale."""
        shape = (len(y), 1, len(self.targets)) + (1,) * (y.ndim - 3)
        center, scale = (a[:, self.targets].reshape(shape) for a in levels)
        return ((y - center) / scale).astype(np.float32)

    def restore(self, forecast: np.ndarray, levels: Levels) -> np.ndarray:
        """Undo ``shrink`` for ``(N, T, K)``, or ``(N, T, K, Q)`` for quantiles."""
        shape = (len(forecast), 1, len(self.targets)) + (1,) * (forecast.ndim - 3)
        center, scale = (a[:, self.targets].reshape(shape) for a in levels)
        return (forecast * scale + center).astype(np.float32)

    def weigh(
        self, weight: np.ndarray | None, y: np.ndarray, levels: Levels
    ) -> tuple[np.ndarray, float]:
        """Weights of the ``(N, T, K)`` targets ``y`` that turn the scaled loss into the original one,
        and the factor between the two averages."""
        own = levels[1][:, None, self.targets] ** self.power
        given = np.where(np.isnan(y), 0, 1.0 if weight is None else weight)
        total = given.sum()
        return given * own / own.mean(), float((given * own).sum() / total) if total else 1.0


def _summary(X: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Center and spread over time, skipping missing values; NaN where all are."""
    X = np.asarray(X, float)
    missing = np.isnan(X)
    if kind == "median":
        q = [0.25, 0.5, 0.75]
        low, center, high = _quantiles(X, q, missing) if missing.any() else np.quantile(X, q, axis=1)
        spread = (high - low) / 1.349  # The standard deviation, if values are normally distributed.
    else:
        n = (~missing).sum(axis=1).astype(float)
        n[n == 0] = np.nan
        center = np.where(missing, 0, X).sum(axis=1) / n
        spread = np.sqrt((np.where(missing, 0, X - center[:, None]) ** 2).sum(axis=1) / n)
    # Rounding leaves a trace of spread in a constant window.
    return center, np.where(spread <= 1e-6 * np.abs(center), 0, spread)


def _quantiles(X: np.ndarray, q: list[float], missing: np.ndarray) -> np.ndarray:
    """``np.nanquantile`` over time, which would take one window and feature at a time. Here all those
    with the same number of known values go together."""
    rows, length = X.swapaxes(1, 2), X.shape[1]
    known = length - missing.sum(axis=1)
    out = np.full((len(q), *known.shape), np.nan)
    for n in np.unique(known[known > 0]):
        same = known == n
        part = rows[same]
        if n < length:
            part = np.sort(part, axis=1)[:, :n]  # Missing values go last.
        out[:, same] = np.quantile(part, q, axis=1, overwrite_input=True)
    return out


def _typical(a: np.ndarray, empty: float) -> list[float]:
    columns = (c[~np.isnan(c)] for c in a.T)
    return [float(np.median(c)) if len(c) else empty for c in columns]
