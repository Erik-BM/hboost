"""Tell why a forecast came out as it did, and which inputs matter for which hours.

    python examples/explain.py
"""

import numpy as np
from _data import hourly
from hboost import HBoost, make_windows

data = hourly()
PAST, FUTURE = ["price", "load", "wind"], ["load forecast", "wind forecast"]
names = {"past": PAST, "future": FUTURE}
w = make_windows(
    np.column_stack([data.price, data.load, data.wind]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=np.column_stack([data.load, data.wind]),
)
train, test = slice(None, -30), slice(-30, None)
model = HBoost(strategy="step", seasonal_lags=[24, 168], n_estimators=150, learning_rate=0.1)
model.fit(w.X[train], w.y[train], X_future=w.X_future[train])

# One forecast: the hour with the highest price of the first test day.
X, F = w.X[test], w.X_future[test]
forecast = model.predict(X, X_future=F)
e = model.explain(X, X_future=F)
hour = forecast[0, :, 0].argmax()
print(f"hour {hour}: {e.base[0, hour, 0]:.1f} on average")
for i in np.argsort(-np.abs(e.values[0, hour, 0])):
    item = e.inputs[i]
    print(f"  {e.values[0, hour, 0, i]:+6.1f}  {names[item['kind']][item['feature']]}")
print(f"  = {forecast[0, hour, 0]:.1f}")
assert np.allclose(e.base + e.values.sum(axis=-1), forecast, atol=1e-3)

# The same by lag. An aligned future input is the one of the forecast hour itself.
lags = model.explain(X[:1], X_future=F[:1], by="lag")
print("largest contributions by lag:")
for i in np.argsort(-np.abs(lags.values[0, hour, 0]))[:3]:
    print(f"  {lags.values[0, hour, 0, i]:+6.1f}  {lags.inputs[i]}")

# All forecasts: how much each input moves the price, per hour of the day.
share = e.importance()[:, 0]  # (24, 5)
print("mean effect at 3:00 and 18:00")
for name, night, evening in zip(PAST + FUTURE, share[3], share[18]):
    print(f"  {name:14} {night:5.1f} {evening:5.1f}")
