"""Tables from accuracy.jsonl, variants.jsonl and speed.jsonl."""

from pathlib import Path

import pandas as pd

here = Path(__file__).parent
acc = pd.read_json(here / "accuracy.jsonl", lines=True)
naive = acc[acc.model == "naive"].set_index("market")
acc = acc[acc.model != "naive"]
for metric in ("mae", "rmse"):
    table = acc.pivot_table(index=["objective", "layout", "model"], columns="market", values=metric)
    # Relative to the naive forecast, averaged over the markets.
    table["relative"] = (table[naive.index] / naive[metric]).mean(axis=1, skipna=False)
    print(f"\n{metric}\n{table.round(3).to_string()}")
print("\nnaive\n" + naive[["mae", "rmse"]].round(3).to_string())
setups = pd.read_json(here / "variants.jsonl", lines=True)
for metric in ("mae", "rmse"):
    setups[metric] /= setups.market.map(naive[metric])
step = setups[setups.variant == "step"].set_index(["market", "objective"]).tuning_error
setups["tuning_%"] = setups.tuning_error / setups.set_index(["market", "objective"]).index.map(step)
setups["tuning_%"] = 100 * (setups["tuning_%"] - 1)
table = setups.pivot_table(index="variant", columns="objective", values=["mae", "rmse", "tuning_%"])
print("\nsetups: test error relative to naive, tuning-year error against step\n" + table.round(3).to_string())
speed = pd.read_json(here / "speed.jsonl", lines=True)
keys = ["threads", "rounds", "layout", "model", "variant"]
best = speed.groupby(keys, dropna=False)[["fit_s", "fit_cpu_s", "predict_ms"]].min()
print("\nbest run\n" + best.round(2).to_string())
