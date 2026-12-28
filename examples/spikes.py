"""Keep a faulty input from sending the forecast far beyond every price seen.

The load forecast is five times too high in ten hours of the training data, and again at noon of every test day.

    python examples/spikes.py
"""

import numpy as np
from _data import hourly, mae
from hboost import HBoost, make_windows


def slog(x):  # A logarithm that also takes negative prices. Undoing it makes large forecasts much larger.
    return np.sign(x) * np.log1p(np.abs(x))


def sexp(x):
    return np.sign(x) * np.expm1(np.abs(x))


data = hourly()
known = np.column_stack([data.load, data.wind])  # stand-ins for day-ahead forecasts of load and wind
faulty = np.random.default_rng(1).choice(24 * 365, size=10, replace=False)
known[faulty, 0] *= 5
w = make_windows(
    np.column_stack([data.price, data.load, data.wind]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=known,
)
train, test = slice(None, -30), slice(-30, None)
spiky = w.X_future[test].copy()
spiky[:, 12, 0] *= 5

print(f"highest price in training: {w.y[train].max():.0f}")
for line_trim in (0.0, 0.01):  # 0.01 keeps lines flat for the outermost 1% of a leaf's rows
    model = HBoost(
        strategy="step", seasonal_lags=[24, 168], objective="l1", transform=(slog, sexp), line_trim=line_trim
    )
    model.fit(w.X[train], w.y[train], X_future=w.X_future[train])
    ordinary = model.predict(w.X[test], X_future=w.X_future[test])
    highest = model.predict(w.X[test], X_future=spiky)[:, 12].max()
    print(f"line_trim={line_trim:<4}  MAE {mae(w.y[test], ordinary):.2f}   highest forecast at a spike {highest:.0f}")
