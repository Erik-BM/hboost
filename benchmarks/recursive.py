"""Recursive forecasts against whole horizons: does the gap grow with the horizon?

A recursive model learns one step and feeds its forecasts back as inputs. A direct model forecasts all steps at once.
CatBoost and hBoost both do both, so that the effect of recursion can be told from that of the library:

  catboost-recursive  hboost-recursive    trained on one step, rolled out over the horizon
  catboost-direct                         one row per (window, step), as `long` in public.py
  trajectory  step  causal  recursive     hBoost's strategies

All get the same lookback of a week, the same calendar and squared error. Every window is on its own scale, minus its
mean and divided by its standard deviation, and weights undo that in the loss, as in public.py. A recursive model scales
its window anew for every step, as it did in training.

The validation period picks the size of the trees and the number of rounds. For the recursive models it does so by the error
of the whole rolled out forecast, not that of one step, which is in their favour. They also get more windows: 60,000
against 10,000, as each has only one target.

`recursive` is the strategy as a user would run it, with `normalize="mean"` and early stopping on the next step. It trains on
all steps of fewer windows, which are as many targets as `hboost-recursive` has. That one was written before the strategy.

  bash   benchmarks/public_download.sh
  python benchmarks/recursive.py --data etth1 --model step --horizon 336
"""

import argparse
import json
import os
import time
from pathlib import Path

DATA = Path(__file__).parent / "data" / "public"
MODELS = ["naive", "catboost-recursive", "hboost-recursive", "catboost-direct", "trajectory", "step", "causal", "recursive"]
parser = argparse.ArgumentParser()
parser.add_argument("--data", choices=["etth1", "electricity"], default="etth1")
parser.add_argument("--model", choices=MODELS, required=True)
parser.add_argument("--horizon", type=int, default=336)
parser.add_argument("--threads", type=int, default=1)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--sizes", type=int, nargs="+", default=[16, 64], help="leaves per tree to choose from")
parser.add_argument("--lr", type=float, default=0.1)
args = parser.parse_args()
os.environ["RAYON_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = str(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

T_IN, H, SEASONS = 168, args.horizon, (24, 168)
LR, MIN_LEAF, L2, PATIENCE, MAX_ROUNDS, COLSAMPLE, BINS = args.lr, 20, 1.0, 30, 1000, 0.5, 64
WINDOWS, VAL_WINDOWS, ONE_STEP, PAIRS = 10_000, 1_500, 60_000, 1_000_000
rng = np.random.default_rng(args.seed)


def load():
    if args.data == "etth1":  # 12, 4 and 4 months.
        a = pd.read_csv(DATA / "ett/ETTh1.csv").iloc[:14400, 1:].to_numpy(np.float64).T
        return a, 8640, 11520, 5
    a = pd.read_csv(DATA / "lai/electricity.txt.gz", header=None).to_numpy(np.float64).T
    n = a.shape[1]
    return a, int(n * 0.7), n - int(n * 0.2), 101


series, VAL, TEST, STRIDE = load()
CALENDAR = np.column_stack([np.arange(series.shape[1]) % 24, np.arange(series.shape[1]) // 24 % 7]).astype(np.float32)
level = series[:, :VAL].std(1)


def origins(start, stop, h, cap=None, stride=1):
    """Series and first target of windows whose targets lie in ``start:stop``."""
    rows, first = (a.ravel() for a in np.meshgrid(np.arange(len(series)), np.arange(start, stop - h + 1, stride), indexing="ij"))
    if cap and len(rows) > cap:
        pick = np.sort(rng.choice(len(rows), cap, replace=False))
        rows, first = rows[pick], first[pick]
    return rows, first


def scale(past, rows):
    center = past.mean(1, keepdims=True)
    spread = np.maximum(past.std(1, keepdims=True), 0.01 * level[rows, None])
    return ((past - center) / spread).astype(np.float32), center, spread


def windows(rows, first, h):
    past = series[rows[:, None], first[:, None] + np.arange(-T_IN, 0)]
    ahead = first[:, None] + np.arange(h)
    X, center, spread = scale(past, rows)
    truth = series[rows[:, None], ahead]
    weight = (spread[:, 0] / level[rows]) ** 2
    return dict(X=X, y=((truth - center) / spread).astype(np.float32), F=CALENDAR[ahead], weight=weight / weight.mean(),
                center=center, spread=spread, truth=truth, past=past, rows=rows, first=first)  # fmt: skip


def table(w, i, s):
    """Rows for CatBoost: window ``i`` and step ``s``, with the latest value at the phase of the step."""
    seasonal = [w["X"][i, T_IN - p * ((s + p) // p) + s] for p in SEASONS]
    return np.column_stack([w["X"][i], *seasonal, w["F"][i, s], s.astype(np.float32)])


def catboost(size, train, val, rounds=MAX_ROUNDS):
    from catboost import CatBoostRegressor, Pool

    m = CatBoostRegressor(
        loss_function="RMSE", iterations=rounds, learning_rate=LR, depth=int(np.log2(size)), rsm=COLSAMPLE,
        border_count=BINS, l2_leaf_reg=L2, thread_count=args.threads, random_seed=args.seed,
        allow_writing_files=False, verbose=False, early_stopping_rounds=PATIENCE,
    )  # fmt: skip
    return m.fit(Pool(train[0], train[1], weight=train[2]), eval_set=Pool(val[0], val[1], weight=val[2]))


def hboost(size, train, val, strategy, rounds=MAX_ROUNDS, stop=PATIENCE):
    from hboost import HBoost

    m = HBoost(
        strategy=strategy, seasonal_lags=SEASONS if strategy == "step" else [], n_estimators=rounds, learning_rate=LR,
        max_leaves=size, colsample=COLSAMPLE, min_samples_leaf=MIN_LEAF, lambda_l2=L2, max_bins=BINS,
        early_stopping_rounds=stop, seed=args.seed, n_jobs=args.threads,
    )  # fmt: skip
    held = (val["X"][..., None], val["y"], val["F"], val["weight"]) if stop else None
    return m.fit(train["X"][..., None], train["y"], X_future=train["F"], sample_weight=train["weight"], eval_set=held)


def rollout(one_step, w):
    """Forecasts of all steps by a model of one step, each of which becomes an input of the next."""
    n = len(w["X"])
    path = np.hstack([w["past"], np.empty((n, H))])
    for t in range(H):
        X, center, spread = scale(path[:, t : t + T_IN], w["rows"])
        path[:, T_IN + t] = one_step(X, w["F"][:, t]) * spread[:, 0] + center[:, 0]
    return path[:, T_IN:]


def error(forecast, w):
    return (forecast - w["truth"]) / level[w["rows"], None]


def candidates():
    """``(description, forecast)`` for everything that the validation period chooses from."""
    if args.model == "naive":
        steps = np.arange(H)
        yield dict(), lambda w: w["past"][:, T_IN - 24 + steps % 24]
        return
    val = windows(*origins(VAL, TEST, H, VAL_WINDOWS), H)
    if args.model.endswith("-recursive"):
        train = windows(*origins(T_IN, VAL, 1, ONE_STEP), 1)
        near = windows(*origins(VAL, TEST, 1, ONE_STEP // 4), 1)
        for size in args.sizes:
            if args.model.startswith("catboost"):
                cols = lambda X, F: np.column_stack([X, F])  # noqa: E731
                a, b = ((cols(w["X"], w["F"][:, 0]), w["y"][:, 0], w["weight"]) for w in (train, near))
                m = catboost(size, a, b)
                full = m.tree_count_
                for k in sorted({min(k, full) for k in (25, 50, 100, 200, full)}):
                    yield dict(size=size, rounds=k), lambda w, m=m, k=k: rollout(
                        lambda X, F: m.predict(cols(X, F), ntree_end=k, thread_count=args.threads), w)  # fmt: skip
            else:
                full = hboost(size, train, near, "trajectory").n_rounds_
                for k in sorted({min(k, full) for k in (25, 50, 100, 200, full)}):
                    m = hboost(size, train, None, "trajectory", k, 0)
                    yield dict(size=size, rounds=k), lambda w, m=m: rollout(
                        lambda X, F: m.predict(X[..., None], X_future=F[:, None]).reshape(-1), w)  # fmt: skip
        return
    if args.model == "recursive":
        from hboost import HBoost

        train = windows(*origins(T_IN, VAL, H, ONE_STEP // H), H)
        near = windows(*origins(VAL, TEST, H, ONE_STEP // 4 // H), H)
        inputs = [(w["past"][..., None], w["truth"], w["F"], level[w["rows"]] ** -2.0) for w in (train, near)]
        for size in args.sizes:
            m = HBoost(
                strategy="recursive", normalize="mean", n_estimators=MAX_ROUNDS, learning_rate=LR, max_leaves=size,
                colsample=COLSAMPLE, min_samples_leaf=MIN_LEAF, lambda_l2=L2, max_bins=BINS,
                early_stopping_rounds=PATIENCE, seed=args.seed, n_jobs=args.threads,
            )  # fmt: skip
            X, y, F, weight = inputs[0]
            m.fit(X, y, X_future=F, sample_weight=weight / inputs[0][3].mean(), eval_set=inputs[1])
            yield dict(size=size, rounds=m.n_rounds_), lambda w, m=m: m.predict(w["past"][..., None], X_future=w["F"])
        return
    train = windows(*origins(T_IN, VAL, H, WINDOWS), H)
    if args.model == "catboost-direct":
        def pairs(w, count):
            i, s = rng.integers(len(w["X"]), size=count), rng.integers(H, size=count)
            return table(w, i, s), w["y"][i, s], w["weight"][i]

        a, b = pairs(train, min(PAIRS, len(train["X"]) * H)), pairs(val, PAIRS // 4)
        for size in args.sizes:
            m = catboost(size, a, b)

            def forecast(w, m=m):
                out = []
                for s in range(H):  # Step by step, as the whole table would be large.
                    i = np.arange(len(w["X"]))
                    out.append(m.predict(table(w, i, np.full(len(i), s)), thread_count=args.threads))
                return np.stack(out, 1) * w["spread"] + w["center"]

            yield dict(size=size, rounds=m.tree_count_), forecast
        return
    for size in args.sizes:
        m = hboost(size, train, val, args.model)
        yield dict(size=size, rounds=m.n_rounds_), lambda w, m=m: (
            m.predict(w["X"][..., None], X_future=w["F"]).reshape(len(w["X"]), H) * w["spread"] + w["center"])  # fmt: skip


start = time.perf_counter()
held = windows(*origins(VAL, TEST, H, VAL_WINDOWS), H)
best = min(((float((error(f(held), held) ** 2).mean()), k, f) for k, f in candidates()), key=lambda c: c[0])
fit_s = time.perf_counter() - start
test = windows(*origins(TEST, series.shape[1], H, stride=STRIDE), H)
start = time.perf_counter()
e = error(best[2](test), test)
folder = DATA / "recursive"
folder.mkdir(parents=True, exist_ok=True)
times = np.unique(test["first"])  # Errors per origin and step, averaged over the series, to resample them later.
by_origin = {k: np.stack([v[test["first"] == t].mean(0) for t in times]) for k, v in dict(mae=abs(e), mse=e**2).items()}
np.savez_compressed(folder / f"{args.data}-{args.model}-{H}-{args.seed}.npz", origins=times, **by_origin)
print(json.dumps(dict(data=args.data, model=args.model, horizon=H, seed=args.seed, lr=LR, mae=abs(e).mean(), mse=(e**2).mean(),
                      val_mse=best[0]) | best[1] | dict(tune_s=round(fit_s, 1), predict_s=round(time.perf_counter() - start, 1))))  # fmt: skip
