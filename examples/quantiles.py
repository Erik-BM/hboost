"""Forecast a range instead of a single number, with quantiles that never cross.

    python examples/quantiles.py
"""

import numpy as np
from _data import hourly
from hboost import HBoost, calibrate, make_windows

data = hourly()
w = make_windows(
    np.column_stack([data.load, data.temperature]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=data.temperature[:, None],
)
# The last 120 days are not trained on: 90 to calibrate on and 30 to test.
train, unseen = slice(None, -120), slice(-120, None)
test = slice(-30, None)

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
forecast = model.predict(w.X[unseen], X_future=w.X_future[unseen])
print("forecast", forecast.shape)  # one more axis, with a value per quantile
# Each day is corrected by the errors of the 90 days before it.
calibrated = calibrate(forecast, w.y[unseen], model.quantiles, window=90)

for name, f in [("as forecast", forecast[-30:]), ("calibrated", calibrated[-30:])]:
    low, median, high = (f[..., q] for q in range(3))
    assert (low <= median).all() and (median <= high).all()
    inside = (low <= w.y[test]) & (w.y[test] <= high)
    print(f"{name}: {inside.mean():.0%} of the hours between the 10% and 90% quantiles (80% if they were exact)")
