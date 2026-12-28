"""Train on an NVIDIA GPU, or on the CPU if there is none.

    python examples/gpu.py
"""

import time

from _data import hourly, mae
from hboost import HBoost, make_windows

data = hourly()
w = make_windows(data.load[:, None], input_length=168, horizon=24, future=data.temperature[:, None])  # one per hour
train, test = slice(None, -24 * 30), slice(-24 * 30 + 23, None)  # without hours in common

for device in ("cuda", "cpu"):
    model = HBoost(n_estimators=30, device=device)
    start = time.perf_counter()
    try:
        model.fit(w.X[train], w.y[train], X_future=w.X_future[train])
    except (ImportError, RuntimeError) as e:  # hBoost never changes to the CPU by itself.
        print(f"{device}: {e}")
        continue
    seconds = time.perf_counter() - start
    # Forecasts do not need the GPU, also when a model from there is loaded elsewhere.
    print(f"{device}: {seconds:.1f} s, MAE {mae(w.y[test], model.predict(w.X[test], X_future=w.X_future[test])):.3f}")
