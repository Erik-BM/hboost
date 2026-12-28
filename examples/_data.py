"""Made-up hourly data that the examples share: a load, the weather behind it and a price."""

from typing import NamedTuple

import numpy as np


class Hourly(NamedTuple):
    load: np.ndarray
    temperature: np.ndarray
    wind: np.ndarray
    solar: np.ndarray
    price: np.ndarray
    weekday: np.ndarray


def hourly(days: int = 400, seed: int = 0) -> Hourly:
    """Series of ``24 * days`` hours that start at midnight on a Monday."""
    rng = np.random.default_rng(seed)
    n = 24 * days
    hour, weekday = np.arange(n) % 24, np.arange(n) // 24 % 7

    def smooth(width: int) -> np.ndarray:  # Noise that changes slowly, like the weather.
        return np.convolve(rng.normal(size=n + width - 1), np.ones(width), "valid") / np.sqrt(width)

    temperature = 10 + 8 * np.sin(2 * np.pi * (hour - 9) / 24) + 3 * smooth(48)
    wind = 6 * np.abs(smooth(36))
    solar = np.clip(np.sin(np.pi * (hour - 4) / 16), 0, None) * (20 + 4 * smooth(24))
    load = 50 - temperature + 5 * (hour > 7) - 4 * (weekday >= 5) + rng.normal(size=n)
    price = 30 + 1.5 * (load - 45) - 3 * wind + 2 * rng.normal(size=n)  # Negative when it is windy.
    return Hourly(load, temperature, wind, solar, price, weekday.astype(float))


def mae(y: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.abs(y - forecast).mean())
