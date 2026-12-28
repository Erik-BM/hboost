"""Linear leaves, extrapolation and monotonic constraints on a price forecast.

The price rises with the load and falls with the wind. A constraint makes every forecast do so too.

    python examples/constraints.py
"""

import numpy as np
from _data import hourly, mae
from hboost import HBoost, make_windows

data = hourly()
known = np.column_stack([data.load, data.wind])  # stand-ins for day-ahead forecasts of load and wind
w = make_windows(
    np.column_stack([data.price, data.load, data.wind]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=known,
)
train, test = slice(None, -30), slice(-30, None)

setups = {
    "constant leaves": dict(linear_leaves=False),
    "linear leaves (default)": dict(),
    "linear leaves, extrapolate": dict(extrapolate=True),
    "linear leaves, monotone_future": dict(monotone_future={0: 1, 1: -1}),  # up with load, down with wind
}
windier = w.X_future[test].copy()
windier[:, :, 1] += 0.1  # the same days with a little more wind

for name, params in setups.items():
    model = HBoost(strategy="step", seasonal_lags=[24, 168], **params)
    model.fit(w.X[train], w.y[train], X_future=w.X_future[train])
    forecast = model.predict(w.X[test], X_future=w.X_future[test])
    change = model.predict(w.X[test], X_future=windier) - forecast
    print(
        f"{name:32s} MAE {mae(w.y[test], forecast):.2f}   "
        f"a little more wind raises the price in {(change > 1e-9).mean():.1%} of the hours"
    )
    if "monotone_future" in params:
        assert (change <= 1e-9).all()  # holds exactly, also outside the training range
