"""Offers that are paid what they ask earn that price, or nothing if it is more than what would have been accepted.

    python examples/bids.py
"""

import numpy as np
from _data import hourly
from hboost import HBoost, make_windows, revenue_share

data = hourly()
# The highest price accepted in every hour, shifted up so that all are above 0, as a bid is a price.
threshold = data.price + 50
w = make_windows(
    np.column_stack([threshold, data.load, data.wind]),
    input_length=168,
    horizon=24,
    stride=24,
    targets=[0],
    future=np.column_stack([data.load, data.wind]),  # forecasts of both are known a day ahead
)
# 60 days to fit the factor on, then 60 days to test. Neither model trains on them.
train, recent, test = slice(None, -120), slice(-120, -60), slice(-60, None)
settings = dict(strategy="step", seasonal_lags=[24, 168])


def fitted(objective):
    model = HBoost(objective=objective, **settings)
    return model.fit(w.X[train], w.y[train], X_future=w.X_future[train])


point = fitted("l1")
# Bidding a forecast as it is gets refused half the time, so shade it by the factor that earned most lately.
past = point.predict(w.X[recent], X_future=w.X_future[recent])
factors = np.arange(0.5, 1.01, 0.01)
factor = factors[np.argmax([revenue_share(w.y[recent], f * past) for f in factors])]

forecast = point.predict(w.X[test], X_future=w.X_future[test])
bids = fitted("bid").predict(w.X[test], X_future=w.X_future[test])
print("bids", bids.shape)  # laid out like forecasts
for name, bid in [("L1 forecast", forecast), (f"L1 forecast times {factor:.2f}", factor * forecast), ("bid", bids)]:
    accepted = (bid <= w.y[test]).mean()
    print(f"{name}: {revenue_share(w.y[test], bid):.1%} of the oracle's revenue, {accepted:.0%} of the bids accepted")
