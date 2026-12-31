"""Tables from the results of dropout.sh: the change in error that dropout of trees makes.

Averages are geometric means of ratios to the same run without dropout. "picked" takes the rate with the lowest
error in the validation period, for every dataset and layout by itself.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def summarize(file, data, val, second):
    runs = pd.read_json(HERE / file, lines=True)
    runs["drop_rate"] = runs["drop_rate"].fillna(0.0)
    runs = runs.set_index([data, "layout", "drop_rate"]).sort_index()
    base = runs.xs(0.0, level="drop_rate")
    picked = runs.loc[runs.groupby([data, "layout"])[val].idxmin()].droplevel("drop_rate")
    chosen = {f"{rate:g}": runs.xs(rate, level="drop_rate") for rate in (0.01, 0.02, 0.1)} | {"picked": picked}
    print(file)
    for name, got in chosen.items():
        ratios = got[["mae", second]] / base[["mae", second]]
        change = 100 * (np.exp(np.log(ratios).mean()) - 1)
        lower = (ratios["mae"] < 1).sum()
        print(f"  {name:>6}  MAE {change['mae']:+.1f}%  {second.upper()} {change[second]:+.1f}%  lower MAE in {lower} of {len(ratios)}")
    table = pd.concat({name: 100 * (got["mae"] / base["mae"] - 1) for name, got in chosen.items()}, axis=1)
    print(table.round(1).to_string())
    rounds = pd.concat({f"{rate:g}": runs.xs(rate, level="drop_rate")["rounds"] for rate in (0.0, 0.01, 0.02, 0.1)}, axis=1)
    print("  median rounds", rounds.median().to_dict())


summarize("dropout_prices.jsonl", "market", "tuning_error", "rmse")
summarize("dropout_public.jsonl", "data", "val", "mse")
