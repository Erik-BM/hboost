"""Forecast targets that cannot cross: the lowest, typical and highest price of each hour.

    python examples/several_targets.py
"""

import numpy as np
from _data import hourly, mae
from hboost import HBoost, make_windows

data = hourly()
rng = np.random.default_rng(1)
low = data.price - rng.gamma(2, 2, data.price.size)
high = data.price + rng.gamma(2, 4, data.price.size)

w = make_windows(
    np.column_stack([low, data.price, high, data.load, data.wind]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0, 1, 2],  # y[..., 0] <= y[..., 1] <= y[..., 2]
    future=np.column_stack([data.load, data.wind]),
)
train, test = slice(None, -30), slice(-30, None)

setups = {
    "no order": dict(),
    "ascending, chained": dict(target_order="ascending"),  # each target boosts what the one before left
    "ascending, gaps never negative": dict(target_order="ascending", nonnegative_gaps=True),
    "ascending, shared trees": dict(target_order="ascending", chain_targets=False),  # sorted at the end
}
for name, params in setups.items():
    model = HBoost(strategy="step", seasonal_lags=[24, 168], n_estimators=100, **params)
    model.fit(w.X[train], w.y[train], X_future=w.X_future[train])
    forecast = model.predict(w.X[test], X_future=w.X_future[test])  # (30, 24, 3)
    gap = np.diff(forecast, axis=-1).min()
    print(f"{name:32s} MAE {mae(w.y[test], forecast):.2f}   smallest gap between two targets {gap:.2f}")
    if "target_order" in params:
        assert gap >= 0  # guaranteed; without an order it only holds if the data make it so
