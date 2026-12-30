"""Compare the strategies, and neighbours, on the same windows.

    python examples/strategies.py
"""

import time

import numpy as np
from _data import hourly, mae
from hboost import HBoost, make_windows

data = hourly(days=200)
w = make_windows(
    np.column_stack([data.load, data.temperature]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=data.temperature[:, None],
)
train, test = slice(None, -30), slice(-30, None)

setups = {
    "trajectory": dict(strategy="trajectory"),  # one leaf holds all 24 hours
    "causal": dict(strategy="causal"),  # an hour starts from the forecast of the hour before
    "recursive": dict(strategy="recursive"),  # one model of the next hour, which reads its own forecasts
    "step": dict(strategy="step"),  # one row per (day, hour), each sees its own temperature
    "step, seasonal_lags": dict(strategy="step", seasonal_lags=[24, 168]),  # and the same hour before
    "step, neighbors=(2, 0)": dict(strategy="step", neighbors=(2, 0)),  # and the forecasts of two hours before
}
for name, params in setups.items():
    model = HBoost(n_estimators=50, **params)
    start = time.perf_counter()
    model.fit(w.X[train], w.y[train], X_future=w.X_future[train])
    seconds = time.perf_counter() - start
    forecast = model.predict(w.X[test], X_future=w.X_future[test])
    print(f"{name:24s} MAE {mae(w.y[test], forecast):.2f}   trained in {seconds:.1f} s")
