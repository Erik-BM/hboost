"""Thief forecasts a day from the top down, and Ensembler combines the settings that helped most.

    python examples/combined_models.py
"""

import numpy as np
from _data import hourly, mae
from hboost import Ensembler, HBoost, Thief, make_windows

data = hourly()
w = make_windows(
    np.column_stack([data.price, data.load, data.wind]),
    input_length=168,  # whole days, so every window starts at midnight, as Thief needs
    horizon=24,
    stride=24,
    targets=[0],
    future=np.column_stack([data.load, data.wind]),
)
train, test = slice(None, -30), slice(-30, None)
fit = dict(X_future=w.X_future[train])
blocks = [8 <= hour < 20 for hour in range(24)]  # peak and off-peak; any labels will do

base = HBoost(strategy="step", seasonal_lags=[24, 168], n_estimators=100)
single = base.fit(w.X[train], w.y[train], **fit)
print(f"HBoost     MAE {mae(w.y[test], single.predict(w.X[test], X_future=w.X_future[test])):.2f}")

# The mean of the day, how each block differs from it, how each hour differs from its block.
# The sum is averaged with a model that forecasts the hours directly.
thief = Thief(HBoost(strategy="step", seasonal_lags=[24, 168], n_estimators=100), blocks)
thief.fit(w.X[train], w.y[train], **fit)
print(f"Thief      MAE {mae(w.y[test], thief.predict(w.X[test], X_future=w.X_future[test])):.2f}")

# Two Thief models, normalised by the mean and by the median, and an extra input: the combination of
# the known series that follows the price best. normalize_future names those series and their own past.
ensembler = Ensembler(
    HBoost(
        strategy="step",
        seasonal_lags=[24, 168],
        n_estimators=100,
        early_stopping_rounds=30,
        normalize_future={0: 1, 1: 2},
    ),
    blocks,
)
ensembler.fit(w.X[train], w.y[train], **fit)
print(f"Ensembler  MAE {mae(w.y[test], ensembler.predict(w.X[test], X_future=w.X_future[test])):.2f}")

# combine turns the four forecasts, an array of shape (4, N, T_out, K), into one. It only acts in predict,
# so it can change without training again.
ensembler.combine = lambda forecasts: np.median(forecasts, axis=0)
print(f"  median   MAE {mae(w.y[test], ensembler.predict(w.X[test], X_future=w.X_future[test])):.2f}")

# Early stopping found the number of rounds. Pass them on to train once more on all windows.
final = Ensembler(ensembler.model, ensembler.blocks, rounds=ensembler.rounds_)
final.fit(w.X, w.y, X_future=w.X_future)
