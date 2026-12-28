"""Forecast a label for every hour, and how likely the target is to pass a threshold.

    python examples/classes.py
"""

import numpy as np
from _data import hourly
from hboost import HBoostClassifier, HBoostExceedance, make_windows

data = hourly()
train, test = slice(None, -30), slice(-30, None)

# Does the load rise, fall or stay within 1 of the same hour yesterday? Labels -1, 0 and 1.
change = data.load - np.roll(data.load, 24)
move = np.sign(change) * (np.abs(change) > 1)
w = make_windows(
    np.column_stack([data.load, move]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[1],
    future=data.temperature[:, None],
)
truth = w.y[test]
# opposite_penalty makes calling a rise a fall cost up to mu more than calling it flat.
for objective, params in {"log_loss": {}, "opposite_penalty": dict(mu=3), "opposite_penalty ": dict(mu=10)}.items():
    model = HBoostClassifier(
        objective=objective.strip(), strategy="step", seasonal_lags=[24, 168], n_estimators=100, **params
    )
    model.fit(w.X[train], w.y[train], X_future=w.X_future[train])
    labels = model.predict(w.X[test], X_future=w.X_future[test])  # (30, 24, 1)
    print(
        f"{objective.strip():16s} {params!s:12s} accuracy {(labels == truth).mean():.1%}, "
        f"called up or down {(labels != 0).mean():.1%}, in the wrong direction {(labels * truth == -1).mean():.1%}"
    )
proba = model.predict_proba(w.X[test], X_future=w.X_future[test])
print("classes", model.classes_, "probabilities", proba.shape)  # (30, 24, 1, 3), in the order of classes_

# How likely is that change to pass each of several thresholds? Here y holds the numbers themselves.
w = make_windows(
    np.column_stack([data.load, change]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[1],
    future=data.temperature[:, None],
)
model = HBoostExceedance([-4, -2, 2, 4], strategy="step", seasonal_lags=[24, 168], n_estimators=100)
model.fit(w.X[train], w.y[train], X_future=w.X_future[train])
p = model.predict(w.X[test], X_future=w.X_future[test])  # (30, 24, 1, 4): P(y <= -4), P(y <= -2), P(y >= 2), P(y >= 4)
print("P(|change| >= 2) at noon of the first test day:", round(float(p[0, 12, 0, 1] + p[0, 12, 0, 2]), 2))
print("that change was", round(float(w.y[test][0, 12, 0]), 1))
assert (p[..., 0] <= p[..., 1]).all() and (p[..., 3] <= p[..., 2]).all()  # further from zero is never more likely
given = model.predict(w.X[test], X_future=w.X_future[test], conditional=True)  # P(y >= 4 | y > 0) and so on
print("P(change >= 4 | change > 0) there:", round(float(given[0, 12, 0, 3]), 2))
