"""Standard metrics, all of them to be minimised, by the name that ``tune`` knows them under."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ._classifier import HBoostClassifier
from ._exceedance import HBoostExceedance
from ._model import HBoost

# Weighted mean over the known targets of an error per target.
_Mean = Callable[[np.ndarray], float]

_NUMBERS: dict[str, Callable[[np.ndarray, np.ndarray, _Mean], float]] = {
    "mae": lambda y, f, mean: mean(np.abs(y - f)),
    "mse": lambda y, f, mean: mean((y - f) ** 2),
    "rmse": lambda y, f, mean: mean((y - f) ** 2) ** 0.5,
    "mape": lambda y, f, mean: mean(np.abs(y - f) / np.maximum(np.abs(y), 1)),
    "smape": lambda y, f, mean: mean(_ratio(2 * np.abs(y - f), np.abs(y) + np.abs(f))),
    "wape": lambda y, f, mean: float(_ratio(mean(np.abs(y - f)), mean(np.abs(y)), np.inf)),
    "lost_revenue": lambda y, f, mean: _lost(y, np.where(f <= y, f, 0), mean),
}
_CLASSES = ("log_loss", "brier", "error_rate")
_THRESHOLDS = ("log_loss", "brier")
_TINY = 1e-15  # Keeps the logarithm of a probability of 0 finite.


def names(model: HBoost) -> tuple[str, ...]:
    """The metrics that fit the forecasts of ``model``."""
    if isinstance(model, HBoostExceedance):
        return _THRESHOLDS
    if isinstance(model, HBoostClassifier):
        return _CLASSES
    if model.objective == "bid":  # Its forecasts are bids, which say nothing about the price itself.
        return ("lost_revenue",)
    return ("pinball", "crps", "lost_revenue") if model.objective == "quantile" else tuple(_NUMBERS)


def stopping(model: HBoost) -> tuple[str, ...]:
    """Those that the core can measure after every round, for ``eval_metric``."""
    return tuple(name for name in names(model) if name != "lost_revenue")


def score(
    name: str, model: HBoost, inputs: dict[str, Any], y: np.ndarray, weight: np.ndarray | None
) -> float:
    """The metric ``name`` of a fitted model. Missing targets do not count, and ``weight`` is laid out like
    ``y`` or has one number per window."""
    labels = isinstance(model, HBoostClassifier) and not isinstance(model, HBoostExceedance)
    precision = y.dtype if y.dtype.kind == "f" else float
    if labels:
        known = ~model._absent(y)
    else:
        with np.errstate(over="ignore"):  # What counts as missing is decided as in training.
            stored = np.asarray(y, np.float32)
        known = np.isfinite(stored)
        if model.missing is not None:
            known &= stored != np.float32(model.missing)
        y = np.asarray(y, float)
    w = np.ones(y.shape) if weight is None else np.asarray(weight, float)
    w = np.broadcast_to(w.reshape(w.shape + (1,) * (y.ndim - w.ndim)), y.shape)[known]
    y = y[known]

    def mean(error: np.ndarray) -> float:
        return float(np.average(error, weights=w))

    if labels:
        p = model.predict_proba(**inputs)[known].astype(float)
        own = y[:, None] == model.classes_
        if name == "log_loss":
            return mean(-np.log(np.maximum(p[own], _TINY)))
        if name == "brier":
            return mean(((p - own) ** 2).sum(axis=-1))
        return mean(model.classes_[p.argmax(axis=-1)] != y)
    forecast = np.asarray(model.predict(**inputs)[known], float)
    if isinstance(model, HBoostExceedance):
        # In the precision that the targets came in, as in training, or some equal to a threshold would miss it.
        cuts = np.asarray(model.thresholds, float).astype(precision)
        passed = np.where(cuts > 0, y[:, None] >= cuts, y[:, None] <= cuts)
        if name == "brier":
            return mean(((forecast - passed) ** 2).mean(axis=-1))
        p = np.where(passed, forecast, 1 - forecast)
        return mean(-np.log(np.maximum(p, _TINY)).mean(axis=-1))
    if name in ("pinball", "crps"):
        error, q = y[:, None] - forecast, np.asarray(model.quantiles, float)
        pinball = np.maximum(q * error, (q - 1) * error)
        if name == "pinball":
            return mean(pinball.mean(axis=-1))
        # Each quantile stands for the levels up to halfway to its neighbours, or to 0 and 1.
        edges = np.concatenate([[0], (q[1:] + q[:-1]) / 2, [1]])
        return mean(2 * pinball @ np.diff(edges))
    if name == "lost_revenue" and model.objective == "quantile":  # Every level is a bid of its own.
        return _lost(y, np.where(forecast <= y[:, None], forecast, 0).mean(axis=-1), mean)
    return _NUMBERS[name](y, forecast, mean)


def _lost(y: np.ndarray, earned: np.ndarray, mean: _Mean) -> float:
    """The share of the revenue of an oracle, which bids every threshold ``y``, that is not ``earned``."""
    best = mean(y)
    return 1 - mean(earned) / best if best > 0 else np.inf


def _ratio(a: Any, b: Any, empty: float = 0.0) -> np.ndarray:
    """``a / b``, or ``empty`` where ``b`` is 0; there ``a`` is 0 too, or the ratio has no limit."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.full(b.shape, empty), where=b > 0)
