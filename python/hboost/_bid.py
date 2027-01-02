"""``objective="bid"``: the trees learn the logarithm of a price."""

from __future__ import annotations

import numpy as np

from ._transform import Transform

FLOOR = 0.01  # Thresholds below it have no logarithm, or one far from all others.


def log_price(y: np.ndarray) -> np.ndarray:
    """The logarithm of every price, no price counting as lower than ``FLOOR``. Missing ones stay missing."""
    return np.log(np.maximum(y, FLOOR))


SCALE: Transform = (log_price, np.exp)
