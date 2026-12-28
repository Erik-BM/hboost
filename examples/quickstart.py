"""Forecast the next day of an hourly load from the past week and a weather forecast.

    python examples/quickstart.py
"""

import tempfile
from pathlib import Path

import numpy as np
from _data import hourly, mae
from hboost import HBoost, make_windows

data = hourly()

# One window per day: 168 hours of history go in, the next 24 hours of load come out.
w = make_windows(
    np.column_stack([data.load, data.temperature]),  # (T, F) history
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],  # forecast the load
    future=data.temperature[:, None],  # known ahead of time, e.g. a weather forecast
)
print("X", w.X.shape, "X_future", w.X_future.shape, "y", w.y.shape)

train, test = slice(None, -30), slice(-30, None)  # keep the last 30 days to measure the error
model = HBoost(strategy="step", seasonal_lags=[24, 168], early_stopping_rounds=30)
model.fit(w.X[train], w.y[train], X_future=w.X_future[train])
forecast = model.predict(w.X[test], X_future=w.X_future[test])  # (30, 24, 1)

naive = w.X[test][:, -24:, :1]  # the same hour of the day before
print(f"MAE {mae(w.y[test], forecast):.2f}, naive {mae(w.y[test], naive):.2f}")
# One number per input: the two past series, then the future one.
print("importance of load, temperature and its forecast:", np.round(model.feature_importances_, 2))

# A model is saved as JSON and forecasts the same after loading.
with tempfile.TemporaryDirectory() as folder:
    model.save(Path(folder) / "model.json")
    again = HBoost.load(Path(folder) / "model.json")
assert np.allclose(again.predict(w.X[test], X_future=w.X_future[test]), forecast)
