"""Tell the model that an input holds category codes, here the weekday.

    python examples/categorical.py
"""

import numpy as np
from _data import hourly, mae
from hboost import HBoost, make_windows

data = hourly()
w = make_windows(
    np.column_stack([data.load, data.temperature]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=np.column_stack([data.temperature, data.weekday]),  # the weekday is future input 1
)
train, test = slice(None, -30), slice(-30, None)

weekend = np.array([0, 0, 0, 0, 0, 1, 1.0])  # a table of our own, such as learned embeddings

setups = {
    "a plain number": dict(),
    "fourier (default)": dict(categorical_future=[1], fourier_dim=8),
    "onehot": dict(categorical_future={1: "onehot"}),
    "ordinal": dict(categorical_future={1: "ordinal"}),
    "count": dict(categorical_future={1: "count"}),
    "a function": dict(categorical_future={1: lambda codes: weekend[codes.astype(int)][:, None]}),
}
for name, params in setups.items():
    model = HBoost(strategy="step", n_estimators=100, **params)
    model.fit(w.X[train], w.y[train], X_future=w.X_future[train])
    forecast = model.predict(w.X[test], X_future=w.X_future[test])
    print(f"{name:20s} MAE {mae(w.y[test], forecast):.2f}")
