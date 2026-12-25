# ruff: noqa: E731
"""Trial: normalise every window by its past week, and forecast Fourier weights instead of hours.

  python benchmarks/fourier.py MARKET l1|l2 KIND

  norm           every series minus the mean of its past week, divided by its standard deviation;
                 the forecast is turned back into prices. One step model with linear leaves.
  norm-catboost  the same inputs and targets for CatBoost, one row per hour
  mean-mix-catboost, median-mix-catboost
                 the inputs of Ensembler for CatBoost: normalised by the mean or by the median, with the
                 combination of the known series that fits the price best
  ensembler-catboost the average of those two, which must have run before
  fourier        normalised, then one model for each of the 24 Fourier weights of the day
  raw-fourier    Fourier weights without normalising

Same protocol as epf.py. Prints a line for trial.jsonl and saves the forecasts of the tuning and the
test year in trial/. Errors are weighted by the standard deviation, so the loss is still in prices.
"""

import json
import os
import sys
from pathlib import Path

market, objective, kind = sys.argv[1:4]
here = Path(__file__).parent
os.environ["RAYON_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from hboost import HBoost, make_windows  # noqa: E402

L1, TEST = objective == "l1", 364
SEASONS = [24 * d for d in range(1, 8)]
k, t = np.arange(13)[:, None], np.arange(24)
C, Z = np.cos(2 * np.pi * k * t / 24), np.sin(2 * np.pi * k * t / 24)
B = np.vstack([C, Z[1:12]])
B /= np.linalg.norm(B, axis=1, keepdims=True)  # 24 orthonormal waves
assert np.allclose(B @ B.T, np.eye(24))

df = pd.read_csv(here / "data" / f"{market}.csv", index_col=0, parse_dates=True)
if "-mix" in kind:  # Weights from the days before the tuning year.
    old = df.iloc[: -48 * TEST].to_numpy(float)
    old = old - old.mean(axis=0)
    df["mix"] = df.iloc[:, 1:3].to_numpy() @ np.linalg.lstsq(old[:, 1:], old[:, 0], rcond=None)[0]
known = np.column_stack([df.iloc[:, 1:], df.index.day_of_week]).astype(np.float32)
w = make_windows(df.to_numpy(np.float32), 168, 24, stride=24, targets=[0], future=known)
X, y, F = np.array(w.X, float), w.y[:, :, 0].astype(float), np.array(w.X_future, float)
n = len(X)
early, val, late, out = (
    slice(0, n - 2 * TEST),
    slice(n - 2 * TEST, n - TEST),
    slice(0, n - TEST),
    slice(n - TEST, n),
)

mean, sd = X.mean(1), X.std(1)
if kind.startswith("median"):
    low, mean, high = np.quantile(X, [0.25, 0.5, 0.75], axis=1)
    sd = (high - low) / 1.349
level = np.hstack([mean, sd])
if kind.startswith("raw"):
    mean, sd = np.zeros_like(mean), np.ones_like(sd)
sd = np.maximum(sd, 0.05 * np.median(sd, axis=0))
Xn = (X - mean[:, None]) / sd[:, None]
Fn = F.copy()
Fn[:, :, :-1] = (F[:, :, :-1] - mean[:, None, 1:]) / sd[:, None, 1:]
yn = (y - mean[:, :1]) / sd[:, :1]
weight = sd[:, 0] if L1 else sd[:, 0] ** 2
weight = weight / weight.mean()
back = lambda p, rows: p * sd[rows, :1] + mean[rows, :1]
X32 = Xn.astype(np.float32)


def catboost_fit(extra):
    """The table of epf.py's long layout, from the normalised windows."""
    from catboost import CatBoostRegressor, Pool

    hour = np.tile(np.arange(24), n)[:, None]
    lags = [Xn[:, 168 - s : 192 - s].reshape(n * 24, -1) for s in SEASONS]
    table = np.hstack([np.repeat(Xn.reshape(n, -1), 24, 0), *lags, extra.reshape(n * 24, -1), hour])
    table = table.astype(np.float32)
    cut = lambda d: slice((d.start or 0) * 24, d.stop * 24)
    pool = lambda d: Pool(table[cut(d)], yn[d].reshape(-1), weight=np.repeat(weight[d], 24))
    best = None
    make = lambda r, s, c, stop=None: CatBoostRegressor(
        loss_function="MAE" if L1 else "RMSE", iterations=r, learning_rate=0.1, depth=int(np.log2(s)),
        rsm=c, border_count=64, l2_leaf_reg=1.0, thread_count=2, allow_writing_files=False,
        verbose=False, early_stopping_rounds=stop,
    )  # fmt: skip
    for size in (8, 32):
        for col in (0.3, 1.0):
            m = make(1000, size, col, 30).fit(pool(early), eval_set=pool(val))
            p = m.predict(table[cut(val)]).reshape(-1, 24)
            e = p - yn[val]
            score = (weight[val][:, None] * (np.abs(e) if L1 else e**2)).mean()
            if best is None or score < best[0]:
                best = score, p, (m.tree_count_, size, col)
    m = make(*best[2]).fit(pool(late))
    return best[1], m.predict(table[cut(out)]).reshape(-1, 24), best[2]


def level_fit(target, extra, steps):
    best = None
    make = lambda r, s, c, stop=0: HBoost(
        objective=objective,
        strategy="step" if steps else "trajectory",
        seasonal_lags=SEASONS if steps else [],
        n_estimators=r,
        learning_rate=0.1,
        max_leaves=s,
        colsample=c,
        early_stopping_rounds=stop,
    )
    target, extra = target.astype(np.float32), extra.astype(np.float32)
    for size in (8, 32):
        for col in (0.3, 1.0):
            m = make(1000, size, col, 30).fit(
                X32[early],
                target[early],
                X_future=extra[early],
                sample_weight=weight[early],
                eval_set=(X32[val], target[val], extra[val]),
            )
            p = m.predict(X32[val], X_future=extra[val])
            e = p - target[val]
            u = weight[val][:, None]
            score = (u * (np.abs(e) if L1 else e**2)).mean()
            if best is None or score < best[0]:
                best = score, p, (m.n_rounds_, size, col)
    m = make(*best[2]).fit(X32[late], target[late], X_future=extra[late], sample_weight=weight[late])
    return best[1], m.predict(X32[out], X_future=extra[out]), best[2]


if kind == "ensembler-catboost":
    parts = [
        np.load(here / "trial" / f"{market}-{objective}-{k}-mix-catboost.npy") for k in ("mean", "median")
    ]
    pv, po = sum(parts) / 2
    setting = []
elif kind.endswith("catboost") or kind == "norm":
    extra = np.concatenate([Fn, np.repeat(level[:, None], 24, 1)], 2)
    pv, po, s = catboost_fit(extra) if kind.endswith("catboost") else level_fit(yn, extra, True)
    setting = [s]
else:
    weights = yn @ B.T
    past = Xn.transpose(0, 2, 1).reshape(n, 3, 7, 24) @ B.T
    ahead = Fn[:, :, :2].transpose(0, 2, 1) @ B.T
    flat = np.hstack([Fn[:, :, :2].reshape(n, -1), Fn[:, 0, 2:], level])
    qv, qo, setting = np.zeros((TEST, 24)), np.zeros((TEST, 24)), []
    for j in range(24):  # Every model also sees the history of its own weight.
        extra = np.hstack([flat, past[:, :, :, j].reshape(n, -1), ahead[:, :, j]])[:, None]
        a, b, s = level_fit(weights[:, j : j + 1], extra, False)
        qv[:, j], qo[:, j] = a[:, 0], b[:, 0]
        setting.append(s)
    pv, po = qv @ B, qo @ B
if setting:
    pv, po = back(pv, val), back(po, out)
(here / "trial").mkdir(exist_ok=True)
np.save(here / "trial" / f"{market}-{objective}-{kind}.npy", np.stack([pv, po]).astype(np.float32))
ev, eo = pv - y[val], po - y[out]
print(
    json.dumps(
        dict(
            market=market,
            objective=objective,
            variant=kind,
            mae=float(np.abs(eo).mean()),
            rmse=float((eo**2).mean() ** 0.5),
            tuning_error=float(np.abs(ev).mean() if L1 else (ev**2).mean() ** 0.5),
            rounds=[s[0] for s in setting],
        )
    )
)
