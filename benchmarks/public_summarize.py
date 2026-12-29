"""Tables from the results of public.sh: errors, training times, and how certain the differences are.

Averages over datasets are geometric means of ratios, so that every dataset counts the same. Intervals resample
blocks of consecutive forecast origins (series for m4 and grocery) and need the errors that public.py left
in benchmarks/data/public/errors.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ORDER = ["grocery", "ili", "prices", "exchange", "etth1", "weather", "solar", "electricity", "traffic", "m4"]
MODELS = ["hboost", "hboost-constant", "lightgbm", "lightgbm-linear", "xgboost", "catboost"]
pd.set_option("display.width", 200)


def mean(ratios):
    return np.exp(np.log(ratios).mean())


def blocks(run, metric):
    """Mean error of up to 200 blocks of consecutive keys, at least one horizon of keys in each where possible."""
    path = HERE / "data/public/errors" / f"{run.data}-{run.model}-{run.layout}-{run.objective}-bins{run.bins}-seed{run.seed}.csv"
    values = pd.read_csv(path)[metric].to_numpy()
    n = 200 if run.data in ("m4", "grocery") else 20
    return np.array([part.mean() for part in np.array_split(values, min(n, len(values)))])


def compare(runs, metric, rival, rng, draws=2000):
    """Error of hBoost relative to a rival, averaged over datasets, with a 95% interval."""
    logs = []
    for data in ORDER:
        pair = [runs[(runs.data == data) & (runs.model == m)] for m in ("hboost", rival)]
        if min(map(len, pair)) == 0:
            continue
        own, other = (blocks(p.iloc[-1], metric) for p in pair)
        pick = rng.integers(len(own), size=(draws, len(own)))
        logs.append(np.log(own[pick].mean(1) / other[pick].mean(1)))
    low, high = np.exp(np.quantile(np.mean(logs, axis=0), [0.025, 0.975]))
    return f"{low:.3f} to {high:.3f}"


runs = pd.read_json(HERE / "public_accuracy.jsonl", lines=True)
runs = runs[(runs.bins == 64) & (runs.seed == 0)]
naive = runs[runs.model == "naive"].set_index("data")
runs = runs[runs.model != "naive"]
for (objective, layout), group in runs.groupby(["objective", "layout"], sort=False):
    for metric in ("mae", "mse"):
        table = group.pivot_table(index="data", columns="model", values=metric)
        table = table.reindex(index=[d for d in ORDER if d in table.index], columns=[m for m in MODELS if m in table])
        print(f"\n{metric.upper()}, {objective.upper()} loss, layout {layout} ({len(table)} datasets)")
        print(table.assign(naive=naive[metric]).round(4).to_string())
        full = table.dropna()
        print("relative to naive  ", mean(full.div(naive[metric].reindex(full.index), axis=0)).round(3).to_dict())
        plain = full[[m for m in ("hboost", "lightgbm", "xgboost", "catboost") if m in full]]
        print("average rank of 4  ", plain.rank(axis=1).mean().round(2).to_dict(), "best", plain.idxmin(axis=1).value_counts().to_dict())
        rng = np.random.default_rng(0)
        for rival in table.columns.drop("hboost"):
            both = table[["hboost", rival]].dropna()
            print(f"  hboost / {rival:16} {mean(both.hboost / both[rival]):.3f}  95% {compare(group, metric, rival, rng)}")

speed = pd.read_json(HERE / "public_speed.jsonl", lines=True).groupby(["layout", "data", "model"]).fit_s.min().unstack()
print("\nSeconds for a fixed number of rounds, best of the sweeps")
print(speed.reindex(ORDER, level="data").round(2).to_string())
print(speed.div(speed.hboost, axis=0).groupby("layout").agg(mean).round(2).to_string())
print("\nTuning until early stopping, both tree sizes, one thread, relative to hboost; and rounds of the chosen model")
for column in ("tuning_s", "rounds"):
    table = runs.pivot_table(index=["objective", "layout", "data"], columns="model", values=column)
    table = table.div(table.hboost, axis=0) if column == "tuning_s" else table
    print(table.groupby(["objective", "layout"]).agg(mean).round(2).to_string())
