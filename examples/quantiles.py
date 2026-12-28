"""Forecast a range instead of a single number, with quantiles that never cross.

    python examples/quantiles.py
"""

import numpy as np
from _data import hourly
from hboost import HBoost, make_windows

data = hourly()
w = make_windows(
    np.column_stack([data.load, data.temperature]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=data.temperature[:, None],
)
train, test = slice(None, -30), slice(-30, None)

# Small trees: on a year of data, large ones fit the training days too closely and the range gets too narrow.
model = HBoost(
    objective="quantile",
    quantiles=[0.1, 0.5, 0.9],
    strategy="step",
    seasonal_lags=[24, 168],
    n_estimators=100,
    max_leaves=8,
)
model.fit(w.X[train], w.y[train], X_future=w.X_future[train])
forecast = model.predict(w.X[test], X_future=w.X_future[test])
print("forecast", forecast.shape)  # one more axis, with a value per quantile

low, median, high = (forecast[..., q] for q in range(3))
assert (low <= median).all() and (median <= high).all()
inside = (low <= w.y[test]) & (w.y[test] <= high)
print(f"{inside.mean():.0%} of the hours fall between the 10% and 90% quantiles (80% if they were exact)")
