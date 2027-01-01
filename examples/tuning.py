"""Train for a given number of seconds, and search for the parameters that forecast best.

Needs ``pip install scikit-learn optuna``.

    python examples/tuning.py
"""

import numpy as np
from _data import hourly, mae
from hboost import HBoost, make_windows, rolling_origin_splits, tune

data = hourly()
w = make_windows(
    np.column_stack([data.load, data.temperature]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=data.temperature[:, None],
)
train, test = slice(None, -30), slice(-30, None)  # tune on the first days, measure on the last 30
X, y, X_future = w.X[train], w.y[train], w.X_future[train]

# budget: fit chooses the number of rounds and the learning rate that fill this many seconds.
model = HBoost(strategy="step", seasonal_lags=[24, 168]).fit(X, y, X_future=X_future, budget=2)
print("budget of 2 s:", model.budget_params_)
print(f"  MAE {mae(w.y[test], model.predict(w.X[test], X_future=w.X_future[test])):.2f}")


def cost(y, forecast):  # A score of our own: too low costs three times as much as too high.
    return np.where(y > forecast, 3 * (y - forecast), forecast - y).mean()


result = tune(
    HBoost(strategy="step", seasonal_lags=[24, 168], n_estimators=100),
    X,
    y,
    X_future=X_future,
    method="tpe",  # or "random" or "grid"
    n_trials=6,  # at most 6 runs ...
    budget=20,  # ... or 20 seconds, whichever ends first; one of the two is enough
    screen=0.2,  # run them on a fifth of the windows, which gets half the time ...
    finalists=2,  # ... and then the best 2 on all windows
    scoring=["mae", cost],  # minimise the first, report the others
    cv=list(rolling_origin_splits(len(X), n_splits=3, test_size=30, horizon=24, stride=24)),
    space={
        "learning_rate": (0.02, 0.2, "log"),  # a range
        "max_leaves": (7, 31),  # whole numbers, since both ends are
        "linear_leaves": [True, False],  # choices
    },
)
print("best parameters:", result.best_params_)
print("runs:", len(result.trials_), "columns:", sorted(result.trials_[0]))
forecast = result.best_model_.predict(w.X[test], X_future=w.X_future[test])  # trained on all of X
print(f"  MAE {mae(w.y[test], forecast):.2f}")
