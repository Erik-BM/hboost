"""Train on data with gaps, and let recent days count more.

    python examples/missing_and_weights.py
"""

import numpy as np
from _data import hourly, mae
from hboost import HBoost, make_windows

data = hourly()
rng = np.random.default_rng(1)
load = data.load.copy()
load[rng.random(load.size) < 0.05] = np.nan  # 5% of the meter readings are missing
load[2400:2472] = np.nan  # and so are three whole days

w = make_windows(
    np.column_stack([load, data.temperature]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=data.temperature[:, None],
)
train, test = slice(None, -30), slice(-30, None)
print(f"missing: {np.isnan(w.X[train]).mean():.1%} of the inputs, {np.isnan(w.y[train]).mean():.1%} of the targets")

# NaN needs no preparation: splits learn where missing inputs go, and missing targets are ignored.
model = HBoost(strategy="step", seasonal_lags=[24, 168])
model.fit(w.X[train], w.y[train], X_future=w.X_future[train])

# One weight per window, here twice as much for the latest days as for the first ones.
days = w.y[train].shape[0]
recent = HBoost(strategy="step", seasonal_lags=[24, 168])
recent.fit(w.X[train], w.y[train], X_future=w.X_future[train], sample_weight=np.linspace(1, 2, days))

# A weight laid out like y counts for one target of one step. Zero is the same as a missing target.
weights = np.ones_like(w.y[train])
weights[:, :6] = 0  # ignore the night
day = HBoost(strategy="step", seasonal_lags=[24, 168])
day.fit(w.X[train], w.y[train], X_future=w.X_future[train], sample_weight=weights)

seen = ~np.isnan(w.y[test])  # score the hours that were measured
for name, fitted in {"equal weights": model, "recent days count more": recent, "night ignored": day}.items():
    forecast = fitted.predict(w.X[test], X_future=w.X_future[test])
    assert np.isfinite(forecast).all()  # forecasts never have gaps
    print(f"{name:24s} MAE {mae(w.y[test][seen], forecast[seen]):.2f}")
