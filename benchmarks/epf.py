"""Day-ahead electricity prices: hBoost against LightGBM, XGBoost and CatBoost.

Every model sees the same information: 168 hours of price and two exogenous series, the
day-ahead forecasts of those two series for the 24 target hours, and the day of the week.

Layouts
  wide  one row per day. hBoost, CatBoost (MultiRMSE) and XGBoost (multi_output_tree) fit all
        24 hours with one model; LightGBM has no such mode and fits 24 models.
  long  one row per (day, hour), with the hour, its own exogenous forecasts and same-hour lags.

Protocol: the last 364 days are the test set and the 364 days before them pick the tree size,
column sampling and number of rounds. Each model is then refitted once on everything before the
test set. Run one model per process: the libraries bundle conflicting OpenMP runtimes.

  python benchmarks/epf.py accuracy --market DE --model hboost --layout wide
  python benchmarks/epf.py speed    --market DE --model hboost --layout wide
  python benchmarks/epf.py forecast --market DE --model hboost --layout long

The forecast task refits the settings recorded in accuracy.jsonl and saves the test-year forecasts
as benchmarks/forecasts/MARKET-MODEL-OBJECTIVE.npy, one value per hour (long layout only).

With --variant the accuracy task tests one hBoost setup, or LightGBM's linear-tree, and saves its forecasts.

With --inputs the accuracy task forecasts one market from several, on the dates that all five share
(2013 to 2016, so the test year is 2016 for every input set), and saves the forecasts too:
  own     the market's own price and its two series, as above
  recent  own, plus yesterday's prices of the other four markets
  prices  own, plus the past week of prices of the other four markets
  all     prices, plus the other markets' own two series and their day-ahead forecasts. PJM's
          forecasts are left out: they appear after the European auctions close.
"""

import argparse
import json
import os
import time
from pathlib import Path

LR = 0.1
# Leaves are constant unless a setup says otherwise, although hBoost now defaults to lines.
VARIANTS = {
    "trajectory": dict(strategy="trajectory"),
    "step": dict(strategy="step"),
    "causal": dict(strategy="causal"),
    # Up to 24 trees a round move the last step, so a smaller learning rate may suit it.
    "causal-slow": dict(strategy="causal", learning_rate=LR / 5),
    "neighbors": dict(strategy="step", neighbors=3),
    "neighbors-1": dict(strategy="step", neighbors=1),
    "neighbors-back": dict(strategy="step", neighbors=(3, 0)),
    "neighbors-all": dict(strategy="step", neighbors=23),
    # Forecasts of separate models as inputs: of the own hour, or of 3 hours either side as well.
    "stacked-own": dict(strategy="step", stack=0),
    "stacked-neighbors": dict(strategy="step", stack=3),
    "trajectory-lines": dict(strategy="trajectory", extrapolate=True),
    "step-lines": dict(strategy="step", extrapolate=True),
    "step-linear": dict(strategy="step", linear_leaves=True),
    "step-linear-lines": dict(strategy="step", linear_leaves=True, extrapolate=True),
    "trajectory-linear": dict(strategy="trajectory", linear_leaves=True),
    # Nine of ten rounds only look at a fifth of the inputs.
    "step-gain": dict(strategy="step", colsample_gain=0.2),
    "step-linear-gain": dict(strategy="step", linear_leaves=True, colsample_gain=0.2),
    "trajectory-linear-gain": dict(strategy="trajectory", linear_leaves=True, colsample_gain=0.2),
    # LightGBM's own version, which has no L1 loss.
    # The price may only rise with the load forecast of its hour and only fall with wind and solar.
    "step-monotone": dict(strategy="step", monotone_future=True),
    "step-linear-monotone": dict(strategy="step", linear_leaves=True, monotone_future=True),
    # Daily mean, peak minus mean, hour minus block; alone, or averaged with the direct model.
    "cascade": dict(strategy="step", linear_leaves=True, thief=0),
    "thief": dict(strategy="step", linear_leaves=True, thief=0.5),
    # Every series on the scale of its past week, the known series on that of their own past.
    "step-linear-normalize": dict(strategy="step", linear_leaves=True, normalize="mean"),
    "thief-normalize": dict(strategy="step", linear_leaves=True, normalize="mean", thief=0.5),
    "step-linear-median": dict(strategy="step", linear_leaves=True, normalize="median"),
    "thief-median": dict(strategy="step", linear_leaves=True, normalize="median", thief=0.5),
    # The average of both, which also see the combination of the known series that fits the price best.
    "ensembler": dict(strategy="step", linear_leaves=True, normalize="both"),
    "linear-tree": dict(linear_tree=True),
}

parser = argparse.ArgumentParser()
parser.add_argument("task", choices=["accuracy", "speed", "forecast"])
parser.add_argument("--market", default="DE")
parser.add_argument("--model", required=True)
parser.add_argument("--layout", default="wide", choices=["wide", "long"])
parser.add_argument("--objective", default="l2", choices=["l2", "l1"])
parser.add_argument("--inputs", choices=["own", "recent", "prices", "all"])
parser.add_argument("--variant", choices=list(VARIANTS), help="accuracy of one setup")
parser.add_argument("--residual", type=float, help="DE only: add load minus this share of wind and solar")
parser.add_argument("--threads", type=int, default=6)
parser.add_argument("--seed", type=int, default=0, help="of hBoost")
parser.add_argument("--drop-rate", type=float, default=0.0, help="of hBoost")
parser.add_argument("--rounds", type=int, default=300, help="rounds for the speed task")
args = parser.parse_args()
os.environ["RAYON_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = str(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from hboost import Ensembler, HBoost, Thief, make_windows  # noqa: E402

# Directions of the future inputs: two series, which differ between the markets, and the weekday.
DIRECTIONS = {
    "DE": [1, -1, 0],  # load, wind and solar
    "BE": [0, 1, 0],  # generation, load
    "FR": [0, 1, 0],
    "NP": [1, -1, 0],  # load, wind
    "PJM": [1, 1, 0],  # load of the system and of the zone
}
L1 = args.objective == "l1"
T_IN, H, TEST, VAL = 168, 24, 364, 364
SEASONS = [24 * d for d in range(1, 8)]
BINS, MIN_LEAF, L2, PATIENCE = 64, 20, 1.0, 30


def read(market):
    df = pd.read_csv(Path(__file__).parent / "data" / f"{market}.csv", index_col=0, parse_dates=True)
    assert (df.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()
    return df


def load_joint(market, inputs):
    """One market's windows with inputs from all five, on their shared dates."""
    markets = [market] + [m for m in ("DE", "BE", "FR", "NP", "PJM") if m != market]
    frames = pd.concat({m: read(m) for m in markets}, axis=1, join="inner", sort=False)
    assert len(frames) == 4 * 8766 and frames.notna().all(axis=None)
    prices = [frames[m].iloc[:, 0] for m in markets]
    series = {m: frames[m].iloc[:, 1:] for m in markets}
    past, known = [prices[0], series[market]], [series[market]]
    if inputs != "own":
        past += prices[1:]
    if inputs == "all":
        past += [series[m] for m in markets[1:]]
        known += [series[m] for m in markets[1:] if m != "PJM"]
    known = np.column_stack([*known, frames.index.day_of_week]).astype(np.float32)
    past = np.column_stack(past).astype(np.float32)
    w = make_windows(past, T_IN, H, stride=24, targets=[0], future=known)
    if inputs == "recent":
        X = w.X.copy()
        X[:, : T_IN - 24, 3:] = np.nan  # Columns without data can't be split on.
        w = w._replace(X=X)
    return w


def load(market):
    df = read(market)
    if args.residual:
        # The load is that of one grid zone, Amprion, but wind and solar are national.
        assert market == "DE"
        df["residual"] = df.iloc[:, 1] - args.residual * df.iloc[:, 2]
    known = np.column_stack([df.iloc[:, 1:], df.index.day_of_week]).astype(np.float32)
    past = df.to_numpy(np.float32)
    return make_windows(past, T_IN, H, stride=24, targets=[0], future=known)


def tabular(w, layout):
    """The same inputs as a feature matrix, for libraries without a time axis."""
    n = len(w.X)
    past = np.ascontiguousarray(w.X).reshape(n, -1)
    y = np.ascontiguousarray(w.y[:, :, 0])
    if layout == "wide":
        future = np.ascontiguousarray(w.X_future[:, :, :-1]).reshape(n, -1)
        return np.hstack([past, future, w.X_future[:, 0, -1:]]), y
    hour = np.tile(np.arange(H, dtype=np.float32), n)[:, None]
    same_hour = [w.X[:, T_IN - s : T_IN - s + H].reshape(n * H, -1) for s in SEASONS]
    aligned = np.ascontiguousarray(w.X_future).reshape(n * H, -1)
    return np.hstack([np.repeat(past, H, axis=0), *same_hour, aligned, hour]), y.reshape(-1)


# Each adapter: fit(data, rounds, size, colsample, eval_data) -> (predict, best_rounds)


first_stage = {}


def stacked(data, train, reach):
    """Add first-stage forecasts of the neighbouring hours to the future inputs. Training windows
    get them from models that were fitted without their own fifth of the training period."""
    X, y, F = train
    n = len(X)
    if n not in first_stage:
        fit = lambda rows: HBoost(  # noqa: E731
            objective=args.objective, strategy="step", seasonal_lags=SEASONS, n_estimators=200,
            learning_rate=LR, max_leaves=32, colsample=0.3, min_samples_leaf=MIN_LEAF, max_bins=BINS,
            linear_leaves=False,
        ).fit(X[rows], y[rows], X_future=F[rows])  # fmt: skip
        own = np.empty_like(y)
        for part in np.array_split(np.arange(n), 5):
            rest = np.setdiff1d(np.arange(n), part)
            own[part] = fit(rest).predict(X[part], X_future=F[part])
        first_stage[n] = own, fit(slice(None))
    own, model = first_stage[n]
    if data is not train:
        own = model.predict(data[0], X_future=data[2])
    padded = np.pad(own[:, :, 0], ((0, 0), (reach, reach)), constant_values=np.nan)
    near = np.stack([padded[:, j : j + H] for j in range(2 * reach + 1)], axis=2)
    return data[0], data[1], np.concatenate([data[2], near], axis=2).astype(np.float32)


def fit_hboost(train, rounds, size, colsample, val=None):
    setup = VARIANTS[args.variant or ("step" if args.layout == "long" else "trajectory")]
    if "stack" in setup:
        reach, plain = setup["stack"], train
        predict, best = fit_setup(
            {"strategy": "step"}, stacked(train, plain, reach), rounds, size, colsample,
            val and stacked(val, plain, reach),
        )  # fmt: skip
        return (lambda d: predict(stacked(d, plain, reach))), best
    return fit_setup(setup, train, rounds, size, colsample, val)


def fit_setup(setup, train, rounds, size, colsample, val):
    X, y, F = train
    if "monotone_future" in setup:
        setup = setup | {"monotone_future": DIRECTIONS[args.market]}
    if "normalize" in setup:  # The first two known series are inputs 1 and 2 of the past.
        setup = setup | {"normalize_future": {f: f + 1 for f in range(F.shape[2] - 1)}}
    direct, every = setup.get("thief"), setup.get("normalize") == "both"
    if every:
        setup = setup | {"normalize": "none"}
    setup = {k: v for k, v in setup.items() if k != "thief"}
    several = not np.isscalar(rounds)
    m = HBoost(
        objective=args.objective,
        seasonal_lags=SEASONS if setup["strategy"] == "step" else [],
        **{"learning_rate": LR, "linear_leaves": False} | setup,
        n_estimators=1 if several else rounds, max_leaves=size, colsample=colsample,
        min_samples_leaf=MIN_LEAF, lambda_l2=L2, max_bins=BINS,
        early_stopping_rounds=PATIENCE if val else 0, seed=args.seed, drop_rate=args.drop_rate,
    )  # fmt: skip
    names, blocks = ["period", "blocks", "steps", "direct"], [8 <= h < 20 for h in range(H)]
    if every:
        kinds = ["mean", "median"]
        split = np.reshape(rounds, (2, 4)).tolist() if several else []
        m = Ensembler(m, blocks, rounds={k: dict(zip(names, r)) for k, r in zip(kinds, split)} or None)
        m.fit(X, y, X_future=F, eval_set=val)
        best = [r for k in kinds for r in m.rounds_[k].values()]
        return (lambda d: m.predict(d[0], X_future=d[2])[:, :, 0]), best
    if direct is not None:
        levels = {k: {"n_estimators": r} for k, r in zip(names, rounds)} if several else None
        m = Thief(m, blocks=blocks, direct=direct, levels=levels)
    m.fit(X, y, X_future=F, eval_set=val)
    best = m.n_rounds_ if direct is None else [level.n_rounds_ for level in m.models_.values()]
    return (lambda d: m.predict(d[0], X_future=d[2])[:, :, 0]), best


def fit_lightgbm(train, rounds, size, colsample, val=None):
    import lightgbm as lgb

    params = dict(
        objective=args.objective, learning_rate=LR, num_leaves=size, feature_fraction=colsample, max_bin=BINS,
        min_data_in_leaf=MIN_LEAF, min_sum_hessian_in_leaf=0, lambda_l2=L2, num_threads=args.threads,
        verbose=-1,
    ) | (VARIANTS[args.variant] if args.variant else {})  # fmt: skip
    X, y = train
    columns = [slice(None)] if y.ndim == 1 else range(H)
    models, best = [], []
    for i, c in enumerate(columns):
        target = y if y.ndim == 1 else y[:, c]
        data = lgb.Dataset(X, target)
        kw = {}
        if val:
            held = lgb.Dataset(val[0], val[1] if y.ndim == 1 else val[1][:, c], reference=data)
            kw = dict(valid_sets=[held], callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        m = lgb.train(params, data, rounds if np.isscalar(rounds) else rounds[i], **kw)
        models.append(m)
        best.append(m.best_iteration if val else m.num_trees())
    predict = lambda d: np.stack([m.predict(d[0]) for m in models], axis=-1).reshape(-1, H)  # noqa: E731
    return predict, best


def fit_xgboost(train, rounds, size, colsample, val=None):
    import xgboost as xgb

    X, y = train
    params = dict(
        objective="reg:absoluteerror" if L1 else "reg:squarederror", eta=LR, max_leaves=size, max_depth=0, grow_policy="lossguide",
        colsample_bytree=colsample, max_bin=BINS, min_child_weight=MIN_LEAF, reg_lambda=L2,
        tree_method="hist", nthread=args.threads,
    )  # fmt: skip
    if y.ndim == 2:
        params["multi_strategy"] = "multi_output_tree"
    data = xgb.QuantileDMatrix(X, y, max_bin=BINS, nthread=args.threads)
    kw = {}
    if val:
        held = xgb.QuantileDMatrix(val[0], val[1], ref=data, max_bin=BINS)
        kw = dict(evals=[(held, "val")], early_stopping_rounds=PATIENCE, verbose_eval=False)
    m = xgb.train(params, data, rounds, **kw)
    best = m.best_iteration + 1 if val else rounds
    return (lambda d: m.inplace_predict(d[0], iteration_range=(0, best)).reshape(-1, H)), best


def fit_catboost(train, rounds, size, colsample, val=None):
    from catboost import CatBoostRegressor

    X, y = train
    if y.ndim == 2 and L1:
        raise SystemExit("CatBoost has no multi-output L1 loss")
    loss = "MultiRMSE" if y.ndim == 2 else "MAE" if L1 else "RMSE"
    m = CatBoostRegressor(
        loss_function=loss, iterations=rounds, learning_rate=LR,
        depth=int(np.ceil(np.log2(size))), rsm=colsample, border_count=BINS, l2_leaf_reg=L2,
        thread_count=args.threads, allow_writing_files=False, verbose=False,
        early_stopping_rounds=PATIENCE if val else None,
    )  # fmt: skip
    m.fit(X, y, eval_set=val)
    return (lambda d: m.predict(d[0], thread_count=args.threads).reshape(-1, H)), m.tree_count_


def errors(forecast, w):
    error = forecast - w.y[-TEST:, :, 0]
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt((error**2).mean())))


def save(forecast):
    folder = Path(__file__).parent / "forecasts"
    folder.mkdir(exist_ok=True)
    name = args.model if args.model == "naive" else f"{args.model}-{args.objective}"
    seed = args.seed and f"seed{args.seed}"
    for part in (args.inputs, args.variant, args.residual and f"residual{args.residual:g}", seed):
        name += f"-{part}" if part else ""
    np.save(folder / f"{args.market}-{name}.npy", forecast.astype(np.float32).reshape(-1))


def forecast(w, view, fit):
    """Refit the settings that the accuracy task chose and save the test-year forecasts."""
    assert args.layout == "long", "per-hour round counts of the wide layout are not recorded"
    runs = pd.read_json(Path(__file__).parent / "accuracy.jsonl", lines=True)
    keys = ["market", "model", "layout", "objective"]
    run = runs[(runs[keys] == [getattr(args, k) for k in keys]).all(axis=1)].iloc[-1]
    n = len(w.X)
    predict, _ = fit(view(slice(0, n - TEST)), int(run["rounds"]), int(run["size"]), run["colsample"])
    values = predict(view(slice(n - TEST, n)))
    save(values)
    return errors(values, w) | dict(recorded_mae=run["mae"], recorded_rmse=run["rmse"])


def accuracy(w, view, fit):
    n = len(w.X)
    truth = w.y[:, :, 0]
    test, val = slice(n - TEST, n), slice(n - TEST - VAL, n - TEST)
    best = None
    for size in (8, 32):
        for colsample in (0.3, 1.0):
            predict, rounds = fit(view(slice(0, n - TEST - VAL)), 1000, size, colsample, view(val))
            error = np.abs(predict(view(val)) - truth[val])
            score = float(np.mean(error if L1 else error**2))
            if best is None or score < best[0]:
                best = (score, size, colsample, rounds)
    score, size, colsample, rounds = best
    predict, _ = fit(view(slice(0, n - TEST)), rounds, size, colsample)
    values = predict(view(test))
    if args.inputs or args.variant:
        save(values)
    return errors(values, w) | dict(
        tuning_error=score if L1 else score**0.5,
        size=size, colsample=colsample, rounds=float(np.mean(rounds)),
    )  # fmt: skip


def naive(w):
    """The usual reference: last week's prices on Mon/Sat/Sun, yesterday's otherwise."""
    price, dow = w.X[-TEST:, :, 0], w.X_future[-TEST:, 0, -1]
    weekly = np.isin(dow, [0, 5, 6])[:, None]
    return np.where(weekly, price[:, :24], price[:, -24:])


def speed(w, view, fit):
    """One timed fit; CPU time is meaningful for --threads 1 even when the machine is busy."""
    train, test = view(slice(0, len(w.X) - TEST)), view(slice(len(w.X) - TEST, None))
    fit(view(slice(0, 200)), 5, 8, 1.0)  # Warm up imports and thread pools.
    wall, cpu = time.perf_counter(), time.process_time()
    predict, _ = fit(train, args.rounds, 32, 1.0)
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    predicts = []
    for _ in range(50):
        t = time.perf_counter()
        predict(test)
        predicts.append(time.perf_counter() - t)
    return dict(
        threads=args.threads, rounds=args.rounds, fit_s=wall, fit_cpu_s=cpu,
        predict_ms=1000 * min(predicts),
    )  # fmt: skip


w = load_joint(args.market, args.inputs) if args.inputs else load(args.market)
if args.model == "naive":
    result = errors(naive(w), w)
    if args.task == "forecast" or args.inputs:
        save(naive(w))
else:
    if args.model == "hboost":
        view = lambda s: (w.X[s], w.y[s], w.X_future[s])  # noqa: E731
    else:
        X, y = tabular(w, args.layout)
        rows = H if args.layout == "long" else 1
        cut = lambda s: slice(s.start * rows, None if s.stop is None else s.stop * rows)  # noqa: E731
        view = lambda s: (X[cut(s)], y[cut(s)])  # noqa: E731
    result = {"accuracy": accuracy, "speed": speed, "forecast": forecast}[args.task](w, view, globals()[f"fit_{args.model}"])
print(json.dumps(dict(task=args.task, market=args.market, model=args.model, layout=args.layout, objective=args.objective)
                 | {k: getattr(args, k) for k in ("inputs", "variant", "residual", "seed", "drop_rate") if getattr(args, k)} | result))
