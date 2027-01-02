"""``objective="bid"``: the trees learn the logarithm of a price."""

from __future__ import annotations

import numpy as np

from ._transform import Transform

FLOOR = 0.01  # Thresholds below it have no logarithm, or one far from all others.


def log_price(y: np.ndarray) -> np.ndarray:
    """The logarithm of every price, no price counting as lower than ``FLOOR``. Missing ones stay missing."""
    return np.log(np.maximum(y, FLOOR))


def revenue_share(y: np.ndarray, bid: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    """The share of the revenue of an oracle that bids earn, if they are paid as bid.

    A bid ``b`` earns itself if it is at or below the threshold ``y`` that comes true, and nothing otherwise.
    An oracle bids every threshold, so the share is ``sum(b * (b <= y)) / sum(y)``, with weighted sums if there
    are weights. Unlike in training with ``objective="bid"``, thresholds are taken as they are, without a floor.

    Parameters
    ----------
    y
        The thresholds that came true. Those that are NaN do not count.
    bid
        A bid for every threshold, in the shape of ``y``.
    sample_weight
        Weights laid out like ``y``, or one per window.

    Returns
    -------
    float
        The share, 1.0 if every bid is its threshold.

    Raises
    ------
    ValueError
        If the shapes differ, or the thresholds that count do not add up to more than 0.
    """
    y, bid = np.asarray(y, float), np.asarray(bid, float)
    if y.shape != bid.shape:
        raise ValueError(f"y and bid must have the same shape, got {y.shape} and {bid.shape}")
    w = np.ones(y.shape) if sample_weight is None else np.asarray(sample_weight, float)
    known = ~np.isnan(y)
    w = np.broadcast_to(w.reshape(w.shape + (1,) * (y.ndim - w.ndim)), y.shape)[known]
    y, bid = y[known], bid[known]
    total = float(np.sum(w * y))
    if not total > 0:
        raise ValueError(f"the thresholds must add up to more than 0, got {total}")
    return float(np.sum(w * np.where(bid <= y, bid, 0.0))) / total


SCALE: Transform = (log_price, np.exp)
