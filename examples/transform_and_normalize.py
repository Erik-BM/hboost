"""Train on a transformed target, on deviations from a simple forecast, and on normalised windows.

The level of the series drifts here, so the last days lie outside what the model was trained on.
Which of the settings helps depends on the data: compare them on your own.

    python examples/transform_and_normalize.py
"""

import pickle

import numpy as np
from _data import hourly, mae
from hboost import HBoost, make_windows


def slog(x):  # A logarithm that also takes negative prices.
    return np.sign(x) * np.log1p(np.abs(x))


def sexp(x):  # Its inverse. Named functions, not lambdas, so the model can be pickled.
    return np.sign(x) * np.expm1(np.abs(x))


data = hourly()
drift = np.linspace(0, 150, data.price.size)  # the level of the price and of the load keeps rising
price, load = data.price + 1.5 * drift, data.load + drift
w = make_windows(
    np.column_stack([price, load, data.wind]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=np.column_stack([load, data.wind]),
)
train, test = slice(None, -30), slice(-30, None)

setups = {
    "plain": dict(),
    'baseline="last"': dict(baseline="last"),  # trees learn the deviation from the last price
    'baseline=("seasonal", 24)': dict(baseline=("seasonal", 24)),  # ... from the same hour yesterday
    "transform=(slog, sexp)": dict(transform=(slog, sexp)),
    # Every window on its own scale. Future input 0 (load) goes on the scale of past feature 1 (load).
    'normalize="median"': dict(normalize="median", normalize_future={0: 1}),
    'normalize="mean"': dict(normalize="mean", normalize_future={0: 1}),
}
for name, params in setups.items():
    model = HBoost(strategy="step", seasonal_lags=[24, 168], objective="l1", **params)
    model.fit(w.X[train], w.y[train], X_future=w.X_future[train])
    forecast = model.predict(w.X[test], X_future=w.X_future[test])  # always in the units of the price
    print(f"{name:28s} MAE {mae(w.y[test], forecast):.2f}")
    if "transform" in params:
        again = pickle.loads(pickle.dumps(model))
        assert np.allclose(again.predict(w.X[test], X_future=w.X_future[test]), forecast)
