"""Choose where training starts: a constant with boost_from, or another forecast with init_score.

    python examples/starting_point.py
"""

import numpy as np
from _data import hourly, mae
from hboost import HBoost, make_windows

data = hourly()
train, test = slice(None, -30), slice(-30, None)

# Solar power is zero at night. With L1, hours that start from zero can stay at exactly zero.
# strategy="step" has one constant for all hours; the others have one per hour, which is already 0 at night.
w = make_windows(data.solar[:, None], input_length=168, horizon=24, stride=24)
for start in ["auto", "zero"]:
    model = HBoost(strategy="step", objective="l1", boost_from=start, n_estimators=100).fit(w.X[train], w.y[train])
    forecast = model.predict(w.X[test])
    night = w.y[test] == 0
    print(
        f'boost_from="{start}": MAE {mae(w.y[test], forecast):.2f}, '
        f"{(forecast[night] == 0).mean():.0%} of the night hours forecast as exactly 0"
    )

# Start from a forecast of our own, here a straight line in the temperature, and let trees learn the rest.
w = make_windows(
    np.column_stack([data.load, data.temperature]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=data.temperature[:, None],
)
slope, intercept = np.polyfit(w.X_future[train].ravel(), w.y[train].ravel(), 1)
first = intercept + slope * w.X_future  # laid out like y, in its units

model = HBoost(strategy="step", seasonal_lags=[24, 168], n_estimators=100)
model.fit(w.X[train], w.y[train], X_future=w.X_future[train], init_score=first[train])
forecast = model.predict(w.X[test], X_future=w.X_future[test], init_score=first[test])  # needed here too
print(f"line alone: MAE {mae(w.y[test], first[test]):.2f}, line and trees: MAE {mae(w.y[test], forecast):.2f}")
