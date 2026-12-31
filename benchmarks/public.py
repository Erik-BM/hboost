"""Ten public forecasting datasets: hBoost against LightGBM, XGBoost and CatBoost.

One global model per dataset forecasts all of its series. Every library gets the same windows, the same
inputs and the same loss:

- Every window is put on its own scale: minus the mean of the lookback, divided by its standard deviation.
  Trees cannot extrapolate, so without this all four fail on series with a trend. It happens before any
  library sees the data, and hBoost's own `normalize` stays off.
- Sample weights undo that scale in the loss, so that training minimises the error that is reported.
- Inputs are the lookback, the calendar and, for prices and groceries, inputs that are known in advance.

Layouts, as in epf.py
  long  one row per (window, step), with the step and the latest values at the same phase of each season.
        hBoost's `step` builds these from the windows, the others get them as columns.
  wide  one row per window. hBoost's `trajectory`, CatBoost's MultiRMSE and XGBoost's multi_output_tree fit
        one model; LightGBM fits one per step.

Protocol: train, validation and test follow each other in time. The validation period picks the size of the
trees and the number of rounds, and that model is tested as it is. Run one model per process, as the
libraries bundle conflicting OpenMP runtimes.

  bash   benchmarks/public_download.sh
  python benchmarks/public.py accuracy --data etth1 --model hboost --layout long
  python benchmarks/public.py speed    --data etth1 --model hboost --layout long
"""

import argparse
import json
import os
import time
from pathlib import Path

MODELS = ["naive", "hboost", "hboost-constant", "lightgbm", "lightgbm-linear", "xgboost", "catboost"]
DATASETS = ["etth1", "electricity", "traffic", "solar", "weather", "exchange", "ili", "m4", "grocery", "prices"]

parser = argparse.ArgumentParser()
parser.add_argument("task", choices=["accuracy", "speed", "describe"])
parser.add_argument("--data", choices=DATASETS, required=True)
parser.add_argument("--model", choices=MODELS, default="naive")
parser.add_argument("--layout", default="long", choices=["long", "wide"])
parser.add_argument("--objective", default="l2", choices=["l2", "l1"])
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--bins", type=int, default=64)
parser.add_argument("--rounds", type=int, default=100, help="of the speed task")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--drop-rate", type=float, default=0.0, help="of hBoost")
args = parser.parse_args()
os.environ["RAYON_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = str(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = Path(__file__).parent / "data" / "public"
LR, MIN_LEAF, L2, PATIENCE, MAX_ROUNDS, COLSAMPLE = 0.1, 20, 1.0, 30, 1000, 0.5
SIZES = (16, 64)
L1 = args.objective == "l1"


class Data:
    """Series, how to cut them, and which windows are for training, validation and testing."""

    def __init__(self, target, t_in, horizon, seasons, naive, calendar=None, past=(), future=(), scaled=(),
                 ends=None, first=None, split=None, scale="std", level=None, caps=(10_000, 3_000, 10_000)):  # fmt: skip
        """``target`` is ``(series, time)``, NaN before a series starts, and ``past`` and ``future`` are lists of
        the same shape. ``scaled`` says for each of ``future`` which of ``past`` it shares its scale with."""
        self.target, self.t_in, self.h = target, t_in, horizon
        self.seasons, self.naive = seasons, naive
        self.calendar, self.past, self.future, self.scaled = calendar, past, future, scaled
        n, length = target.shape
        ends = np.full(n, length) if ends is None else ends
        first = np.zeros(n, int) if first is None else first
        # Where the targets of the validation and test periods begin, per series.
        val, test = (ends - 2 * horizon, ends - horizon) if split is None else (np.full(n, s) for s in split)
        self.parts = []
        for name, cap, start, stop in zip(
            ("train", "val", "test"), caps, (first + t_in, np.maximum(val, first + t_in), test), (val, test, ends)
        ):
            count = np.maximum(stop - horizon + 1 - start, 0)  # Targets stay inside their period.
            if name == "test" and split is not None:  # The same times for every series, evenly spaced.
                k = min(count[0], max(cap // n, 48))
                times = np.unique(np.linspace(start[0], start[0] + count[0] - 1, k).astype(int))
                rows, origins = (a.ravel() for a in np.meshgrid(np.arange(n), times, indexing="ij"))
            else:
                total = np.concatenate([[0], np.cumsum(count)])
                rng = np.random.default_rng([args.seed, len(self.parts)])
                pick = np.arange(total[-1])
                if len(pick) > cap and name != "test":
                    pick = np.sort(rng.choice(total[-1], cap, replace=False))
                rows = np.searchsorted(total, pick, side="right") - 1
                origins = start[rows] + pick - total[rows]
                if np.isnan(target).any():  # Targets have to be there, and half of the lookback.
                    enough = ~np.isnan(target[rows[:, None], origins[:, None] + np.arange(horizon)]).any(1)
                    enough &= np.isnan(target[rows[:, None], origins[:, None] + np.arange(-t_in, 0)]).mean(1) <= 0.5
                    rows, origins = rows[enough], origins[enough]
            self.parts.append((rows, origins))
        known = np.arange(length)[None] < val[:, None]  # Scales come from the training period only.
        inside = np.where(known, target, np.nan)
        if level is not None:
            self.level = level
        elif scale == "std":
            self.level = np.nanstd(inside, axis=1)
        else:  # The error of the seasonal naive forecast, as in MASE, on all that comes before the test.
            inside = np.where(np.arange(length)[None] < test[:, None], target, np.nan)
            self.level = np.nanmean(np.abs(inside[:, scale:] - inside[:, :-scale]), axis=1)
        self.level = np.where(self.level > 0, self.level, np.nanmean(np.abs(inside), axis=1) + 1e-6)

    def windows(self, part):
        """``X``, ``y`` and ``X_future`` on the scale of each window, the weights, and how to undo the scale."""
        rows, origins = self.parts[part]
        back = origins[:, None] + np.arange(-self.t_in, 0)
        ahead = origins[:, None] + np.arange(self.h)
        channels, scales = [], []
        for a in (self.target, *self.past):
            x = a[rows[:, None], back].astype(np.float64)
            floor = self.level[rows] if a is self.target else np.nanmean(np.abs(x), 1) + 1e-6
            center, spread = np.nanmean(x, 1), np.maximum(np.nanstd(x, 1), 0.01 * floor)
            channels.append((x - center[:, None]) / spread[:, None])
            scales.append((center, spread))
        X = np.stack(channels, axis=2).astype(np.float32)
        truth = self.target[rows[:, None], ahead].astype(np.float64)
        center, spread = scales[0]
        y = ((truth - center[:, None]) / spread[:, None]).astype(np.float32)
        known = []
        for a, s in zip(self.future, self.scaled):
            f = a[rows[:, None], ahead].astype(np.float64)
            known.append(f if s is None else (f - scales[s][0][:, None]) / scales[s][1][:, None])
        covariates = len(known)
        if self.calendar is not None:
            known += [c[ahead] for c in self.calendar]
        F = np.stack(known, axis=2).astype(np.float32) if known else None
        weight = spread / self.level[rows]
        weight = weight if L1 else weight**2
        assert np.isfinite(y).all() and np.isfinite(weight).all() and weight.min() > 0
        return dict(X=X, y=y, F=F, covariates=covariates, weight=(weight / weight.mean()).astype(np.float32),
                    center=center, spread=spread, truth=truth, level=self.level[rows], origins=origins, rows=rows)  # fmt: skip


def lai(name, t_in, seasons, calendar, **kw):
    a = pd.read_csv(DATA / "lai" / f"{name}.txt.gz", header=None).to_numpy(np.float64).T
    return ratio(a, t_in, 96, seasons, calendar, **kw)


def ratio(a, t_in, horizon, seasons, calendar, **kw):
    """The usual 70% for training, 10% for validation and 20% for testing."""
    n = a.shape[1]
    split = int(n * 0.7), n - int(n * 0.2)
    return Data(a, t_in, horizon, seasons, seasons[-1] if seasons else 1, calendar(n), split=split, **kw)


def nhits(name, t_in, horizon, seasons, calendar):
    df = pd.read_csv(DATA / "nhits/x" / name / "M/df_y.csv")
    return ratio(df.pivot(index="ds", columns="unique_id", values="y").to_numpy().T, t_in, horizon, seasons, calendar)


def hourly(n):
    t = np.arange(n)
    return t % 24, t // 24 % 7


def ten_minutes(n):
    return (np.arange(n) % 144,)


def load(name):
    if name == "etth1":  # 12 months, 4 months and 4 months.
        a = pd.read_csv(DATA / "ett/ETTh1.csv").iloc[:14400, 1:].to_numpy(np.float64).T
        return Data(a, 168, 96, [24, 168], 24, hourly(14400), split=(8640, 11520))
    if name in ("electricity", "traffic"):
        return lai(name, 168, [24, 168], hourly)
    if name == "solar":
        return lai("solar_AL", 144, [144], ten_minutes)
    if name == "weather":
        return nhits("weather", 144, 96, [144], ten_minutes)
    if name == "exchange":
        return lai("exchange_rate", 96, [], lambda n: (np.arange(n) % 5,))
    if name == "ili":
        return nhits("ili", 52, 24, [52], lambda n: (np.arange(n) % 52,))
    if name == "m4":  # The official split: the test values follow the training values.
        train, test = (pd.read_csv(DATA / f"m4/Monthly-{s}.csv").iloc[:, 1:].to_numpy(np.float64) for s in ("Train", "Test"))
        lengths = (~np.isnan(train)).sum(1)
        keep = 24 + 5 * 12 + 2 * 18  # Older values than this are not used.
        a = np.full((len(train), keep + 18), np.nan)
        for i, n in enumerate(lengths):
            a[i, max(keep - n, 0) : keep] = train[i, max(n - keep, 0) : n]
        a[:, keep:] = test
        return Data(a, 24, 18, [12], 12, first=np.maximum(keep - lengths, 0),
                    level=np.nanmean(np.abs(train[:, 12:] - train[:, :-12]), axis=1), caps=(50_000, 10_000, 0))
    if name == "grocery":  # The official test is the last 4 weeks.
        df = pd.read_csv(DATA / "retail/test.csv")
        table = lambda c: df.pivot(index="item_id", columns="timestamp", values=c).to_numpy(np.float64)  # noqa: E731
        promotions = [table(c) for c in ("scaled_price", "promotion_email", "promotion_homepage")]
        return Data(table("unit_sales"), 8, 4, [], 1, future=promotions, scaled=[None] * 3, scale=1)
    df = pd.read_csv(DATA / "epf/EPF_FR_BE.csv")
    table = lambda c: df.pivot(index="unique_id", columns="ds", values=c).to_numpy(np.float64)  # noqa: E731
    known, a = [table("gen_forecast"), table("system_load")], table("y")
    n = a.shape[1]
    calendar = np.arange(n) % 24, df["week_day"].to_numpy()[:n]
    return Data(a, 168, 24, [24, 168], 168, calendar, past=known, future=known, scaled=[1, 2],
                split=(int(n * 0.7), n - int(n * 0.2)))  # fmt: skip


def tabular(w, seasons):
    """The same inputs as a table, for libraries without a time axis."""
    X, F = w["X"], w["F"]
    n, t_in, _ = X.shape
    h = w["y"].shape[1]
    past = X.reshape(n, -1)
    if args.layout == "wide":  # The calendar of the first step tells that of the others.
        parts = [past]
        if F is not None:
            parts += [F[:, :, : w["covariates"]].reshape(n, -1), F[:, 0, w["covariates"] :]]
        return np.hstack(parts), w["y"], w["weight"]
    steps = np.arange(h)
    columns = [np.repeat(past, h, axis=0)]
    columns += [X[:, t_in - s * ((steps + s) // s) + steps].reshape(n * h, -1) for s in seasons]
    if F is not None:
        columns.append(F.reshape(n * h, -1))
    columns.append(np.tile(steps.astype(np.float32), n)[:, None])
    return np.hstack(columns), w["y"].reshape(-1), np.repeat(w["weight"], h)


# Each fit(train, val, rounds, size, colsample) returns (predict, rounds). Without val it trains all rounds.


def fit_hboost(train, val, rounds, size, colsample):
    from hboost import HBoost

    step = args.layout == "long"
    m = HBoost(
        objective=args.objective, strategy="step" if step else "trajectory", seasonal_lags=data.seasons if step else [],
        n_estimators=rounds, learning_rate=LR, max_leaves=size, colsample=colsample, min_samples_leaf=MIN_LEAF,
        lambda_l2=L2, max_bins=args.bins, linear_leaves=args.model == "hboost",
        early_stopping_rounds=PATIENCE if val else 0, seed=args.seed, n_jobs=args.threads, drop_rate=args.drop_rate,
    )  # fmt: skip
    held = val and (val["X"], val["y"], val["F"], val["weight"])
    m.fit(train["X"], train["y"], X_future=train["F"], sample_weight=train["weight"], eval_set=held)
    return (lambda w: m.predict(w["X"], X_future=w["F"]).reshape(len(w["X"]), -1)), m.n_rounds_


def fit_lightgbm(train, val, rounds, size, colsample):
    import lightgbm as lgb

    params = dict(
        objective=args.objective, learning_rate=LR, num_leaves=size, feature_fraction=colsample, max_bin=args.bins,
        min_data_in_leaf=MIN_LEAF, min_sum_hessian_in_leaf=0, lambda_l2=L2, num_threads=args.threads,
        linear_tree=args.model == "lightgbm-linear", seed=args.seed, verbose=-1,
    )  # fmt: skip
    X, y, weight = train
    models = []
    for c in range(1 if y.ndim == 1 else y.shape[1]):
        column = (lambda a: a) if y.ndim == 1 else (lambda a, c=c: a[:, c])
        table = lgb.Dataset(X, column(y), weight=weight)
        kw = {}
        if val:
            held = lgb.Dataset(val[0], column(val[1]), weight=val[2], reference=table)
            kw = dict(valid_sets=[held], callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        models.append(lgb.train(params, table, rounds, **kw))
    trees = float(np.mean([m.best_iteration if val else m.num_trees() for m in models]))
    return (lambda t: np.stack([m.predict(t[0]) for m in models], axis=-1)), trees


def fit_xgboost(train, val, rounds, size, colsample):
    import xgboost as xgb

    X, y, weight = train
    params = dict(
        objective="reg:absoluteerror" if L1 else "reg:squarederror", eta=LR, max_leaves=size, max_depth=0,
        grow_policy="lossguide", colsample_bytree=colsample, max_bin=args.bins, min_child_weight=MIN_LEAF,
        reg_lambda=L2, tree_method="hist", nthread=args.threads, seed=args.seed,
    )  # fmt: skip
    if y.ndim == 2:
        params["multi_strategy"] = "multi_output_tree"
    table = xgb.QuantileDMatrix(X, y, weight=weight, max_bin=args.bins, nthread=args.threads)
    kw = {}
    if val:
        held = xgb.QuantileDMatrix(val[0], val[1], weight=val[2], ref=table, max_bin=args.bins, nthread=args.threads)
        kw = dict(evals=[(held, "val")], early_stopping_rounds=PATIENCE, verbose_eval=False)
    m = xgb.train(params, table, rounds, **kw)
    best = m.best_iteration + 1 if val else rounds
    return (lambda t: m.inplace_predict(t[0], iteration_range=(0, best))), best


def fit_catboost(train, val, rounds, size, colsample):
    from catboost import CatBoostRegressor, Pool

    X, y, weight = train
    loss = "MultiRMSE" if y.ndim == 2 else "MAE" if L1 else "RMSE"
    m = CatBoostRegressor(
        loss_function=loss, iterations=rounds, learning_rate=LR, depth=int(np.log2(size)), rsm=colsample,
        border_count=args.bins, l2_leaf_reg=L2, thread_count=args.threads, random_seed=args.seed,
        allow_writing_files=False, verbose=False, early_stopping_rounds=PATIENCE if val else None,
    )  # fmt: skip
    m.fit(Pool(X, y, weight=weight), eval_set=val and Pool(val[0], val[1], weight=val[2]))
    return (lambda t: m.predict(t[0], thread_count=args.threads)), m.tree_count_


def errors(forecast, w):
    """Errors on the scale of each series, and for every origin, so that they can be resampled."""
    e = (forecast * w["spread"][:, None] + w["center"][:, None] - w["truth"]) / w["level"][:, None]
    keys = w["rows"] if args.data in ("m4", "grocery") else w["origins"]
    frame = pd.DataFrame(dict(key=keys, mae=np.abs(e).mean(1), mse=(e**2).mean(1)))
    folder = DATA / "errors"
    folder.mkdir(exist_ok=True)
    name = "-".join([args.data, args.model, args.layout, args.objective, f"bins{args.bins}", f"seed{args.seed}"])
    name += f"-drop{args.drop_rate}" if args.drop_rate else ""
    frame.groupby("key").mean().to_csv(folder / f"{name}.csv")
    result = dict(mae=frame.mae.mean(), mse=frame.mse.mean())
    if args.data == "m4":
        value, truth = forecast * w["spread"][:, None] + w["center"][:, None], w["truth"]
        result["smape"] = float((200 * np.abs(value - truth) / (np.abs(value) + np.abs(truth))).mean())
    return result


def accuracy(view, fit):
    train, val, test = (data.windows(i) for i in range(3))
    truth = val["y"]
    a, b = view(train), view(val)
    del train
    best, spent = None, 0.0
    for size in SIZES:
        start = time.perf_counter()
        predict, rounds = fit(a, b, MAX_ROUNDS, size, COLSAMPLE)
        spent += time.perf_counter() - start
        e = np.abs(np.asarray(predict(b)).reshape(truth.shape) - truth)
        score = float(np.average((e if L1 else e**2).mean(1), weights=val["weight"]))
        if best is None or score < best[0]:
            best = score, size, rounds, predict
    score, size, rounds, predict = best
    del a, b
    forecast, seconds = [], 0.0
    for i in range(0, len(test["y"]), 5000):  # A table of all test windows can take several gigabytes.
        part = view({k: v[i : i + 5000] if isinstance(v, np.ndarray) else v for k, v in test.items()})
        start = time.perf_counter()
        forecast.append(np.asarray(predict(part)).reshape(-1, data.h))
        seconds += time.perf_counter() - start
    forecast = np.concatenate(forecast)
    return errors(forecast, test) | dict(val=score, size=size, rounds=rounds, tuning_s=spent, predict_s=seconds)


def speed(view, fit):
    """A fixed number of rounds of 32 leaves. Building the table is not part of the time."""
    train = data.windows(0)
    small = {k: v[:500] if isinstance(v, np.ndarray) else v for k, v in train.items()}
    fit(view(small), None, 3, 8, 1.0)  # Imports and thread pools.
    a = view(train)
    wall, cpu = time.perf_counter(), time.process_time()
    fit(a, None, args.rounds, 32, 1.0)
    return dict(threads=args.threads, rounds=args.rounds, fit_s=time.perf_counter() - wall, fit_cpu_s=time.process_time() - cpu)


data = load(args.data)
key = dict(task=args.task, data=args.data, model=args.model, layout=args.layout, objective=args.objective, bins=args.bins, seed=args.seed)
if args.drop_rate:
    key["drop_rate"] = args.drop_rate
if args.task == "describe":
    sizes = [len(p[0]) for p in data.parts]
    key = dict(data=args.data, series=len(data.target), steps=data.target.shape[1], t_in=data.t_in, horizon=data.h,
               train=sizes[0], val=sizes[1], test=sizes[2], origins=len(np.unique(data.parts[2][1])))  # fmt: skip
    result = {}
elif args.model == "naive":
    w = data.windows(2)
    s, steps = data.naive, np.arange(data.h)
    result = errors(np.nan_to_num(w["X"][:, data.t_in - s * ((steps + s) // s) + steps, 0]), w)
else:
    library = args.model.split("-")[0]
    view = (lambda w: w) if library == "hboost" else (lambda w: tabular(w, data.seasons))
    result = {"accuracy": accuracy, "speed": speed}[args.task](view, globals()[f"fit_{library}"])
print(json.dumps(key | result))
