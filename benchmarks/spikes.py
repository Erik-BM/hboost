"""How well the saved test-year forecasts handle price spikes and lows.

A spike is one of the 5% of test hours furthest above the median price of the seven days before
delivery, a low one of the 5% furthest below. A model catches a spike when that hour is also among
its own 5% highest forecasts, measured the same way; every model therefore makes the same number of
calls, so forecasting high all year does not help. Prints the averages over the five markets.
"""

from pathlib import Path

import numpy as np
import pandas as pd

MARKETS = ["DE", "BE", "FR", "NP", "PJM"]
# Where the forecasts are saved. The best HorizonBoost setup is the one with the lowest error in the
# tuning year; the second CatBoost gets inputs normalised by their mean.
MODELS = {
    "horizonboost": "forecasts/{market}-horizonboost-{objective}-step-linear.npy",
    "horizonboost best": "forecasts/{market}-horizonboost-{objective}-{best}.npy",
    "catboost": "forecasts/{market}-catboost-{objective}.npy",
    "catboost normalised": "trial/{market}-{objective}-norm-catboost.npy",
    "xgboost": "forecasts/{market}-xgboost-{objective}.npy",
    "lightgbm": "forecasts/{market}-lightgbm-{objective}.npy",
}
BEST = {"l1": "thief-median", "l2": "thief-normalize"}
HOURS, SHARE = 364 * 24, 0.05
here = Path(__file__).parent


def load(market):
    """Actual test-year prices, the median of the week before each day, and every forecast."""
    price = pd.read_csv(here / "data" / f"{market}.csv", index_col=0, parse_dates=True).iloc[:, 0]
    values = price.to_numpy(float)
    first = len(values) - HOURS
    level = np.repeat([np.median(values[d - 168 : d]) for d in range(first, len(values), 24)], 24)
    forecasts = {("naive", "-"): np.load(here / "forecasts" / f"{market}-naive.npy")}
    for objective in ("l2", "l1"):
        for model, file in MODELS.items():
            values = np.load(here / file.format(market=market, objective=objective, best=BEST[objective]))
            forecasts[model, objective] = values.reshape(-1)[-HOURS:]  # Trials also hold the tuning year.
    return price.iloc[first:], level, forecasts


def extreme(deviation, side):
    """Mask of the SHARE of hours with the highest (side=1) or lowest (side=-1) deviation."""
    mask = np.zeros(len(deviation), bool)
    mask[np.argsort(-side * deviation, kind="stable")[: round(SHARE * len(deviation))]] = True
    return mask


def summarize(market):
    actual, level, forecasts = load(market)
    actual, rows = actual.to_numpy(), []
    for kind, side in (("spike", 1), ("low", -1)):
        hours = extreme(actual - level, side)
        for (model, objective), forecast in forecasts.items():
            error = forecast[hours] - actual[hours]
            caught = extreme(forecast - level, side)[hours].mean()
            rows.append(
                dict(market=market, kind=kind, model=model, objective=objective, caught=caught,
                     mae=np.abs(error).mean(), bias=error.mean())
            )  # fmt: skip
    return rows


def table():
    out = pd.DataFrame([row for market in MARKETS for row in summarize(market)])
    naive = out[out.model == "naive"].set_index(["market", "kind"]).mae
    out["relative"] = out.mae / naive.loc[pd.MultiIndex.from_frame(out[["market", "kind"]])].to_numpy()
    return out


if __name__ == "__main__":
    mean = table().groupby(["kind", "objective", "model"])[["caught", "relative", "bias"]].mean()
    print(mean.round(3).to_string())
