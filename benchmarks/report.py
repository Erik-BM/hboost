"""Build report.html, a self-contained page of charts, from accuracy.jsonl and speed.jsonl."""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import spikes

TITLE = "Normalising prices improves forecasts more than switching library"
LEAD = (
    "Four boosting libraries forecast day-ahead electricity prices in five markets. Trained on absolute "
    "error and scaled by the past week, the best setups of hBoost and CatBoost both have a mean absolute "
    "error 40% below a naive forecast. Without scaling, they reach 34% and 29%. Trained on squared error, hBoost’s "
    "best setup leads, 39% against 36%. The default hBoost trains 1.4 times as fast as the next library with one row per hour and "
    "9 times as fast with one row per day, on four threads. Its best setup takes 2.6 times as long as a single CatBoost model."
)

SETUP_TITLE = "Normalising helps most, and combining everything pays off with squared error"
SETUP_TEXT = (
    "Normalising lowers the mean absolute error of hBoost with linear leaves by 9% to 12%, with Nord Pool "
    "gaining most. It is not an advantage of one library, since CatBoost gains 10%. Scaling by the mean is "
    "fragile: after a French price spike in November 2016, Thief trained on absolute error forecast far too high for a week. "
    "The median avoids that. In the tuning year, the median was the better choice for "
    "absolute-error loss and the mean for squared error. Ensembler averages both and had the lowest tuning-year error "
    "with either loss. In the test year it improves the mean absolute error by 4% with squared error, but only ties "
    "with Thief, median, on absolute error, because France still suffers from that spike. CatBoost with the same inputs "
    "and average is level with Ensembler on absolute error and 5% behind on squared error. Predicting Fourier weights does worse than "
    "predicting normalised hours."
)

RESIDUAL_TITLE = "Residual load improves the German forecast"
RESIDUAL_TEXT = (
    "Load minus wind and solar drives the German price, but the load forecast in this dataset covers only one "
    "grid zone, Amprion, while wind and solar are national. In the years before the tuning year, the price correlates "
    "0.70 with the plain difference and 0.83 with load minus 0.4 times wind and solar. Adding the latter as an input lowers "
    "the mean absolute error of the normalised setups by 4% to 9%, and their tuning-year error by 2% to 5%. Without "
    "normalising, the test error also falls, but hBoost’s tuning-year error does not."
)

JOINT_TITLE = "Other markets’ data does not improve the German forecast"
JOINT_TEXT = (
    "Adding the past week of prices from four other markets raises the mean absolute error for six of the "
    "eight models by 3% to 7%. Adding their other series as well raises it for seven of them by 7% to 12%. "
    "Yesterday’s prices alone change little on average. CatBoost with squared error is the exception, which "
    "starts from the weakest result. In 2015, the year used for tuning, the differences were smaller and mixed."
)

here = Path(__file__).parent
acc = pd.read_json(here / "accuracy.jsonl", lines=True)
naive = acc[acc.model == "naive"].set_index("market")[["mae", "rmse"]].round(4)
columns = ["objective", "layout", "model", "market", "mae", "rmse"]
variants = pd.read_json(here / "variants.jsonl", lines=True)
variants = variants.drop_duplicates(["market", "objective", "variant"], keep="last")
trial = pd.read_json(here / "trial.jsonl", lines=True)


def chosen(runs, model, layout, by_objective):
    """The runs of one setup per training loss, under the name that the charts use."""
    runs = runs[runs.variant == runs.objective.map(by_objective)]
    assert len(runs) == 2 * len(spikes.MARKETS), model
    return runs.assign(model=model, layout=layout)[columns]


both = lambda name: {"l1": name, "l2": name}  # noqa: E731
models = pd.concat(
    [
        acc.loc[~acc.model.isin(["naive", "hboost"]), columns],
        chosen(variants, "hboost", "long", both("step-linear")),
        chosen(variants, "hboost", "wide", both("trajectory-linear")),
        chosen(variants, "hboost best", "long", both("ensembler")),
        chosen(trial, "catboost best", "long", both("ensembler-catboost")),
    ]
).round(4)
speed = pd.read_json(here / "speed.jsonl", lines=True).query("variant != 'thief-normalize'").copy()
speed["model"] += np.where(speed.variant == "ensembler", " best", "")
speed = speed.groupby(["layout", "threads", "rounds", "model"], as_index=False).agg(
    fit=("fit_s", "min"), cpu=("fit_cpu_s", "min"), pred=("predict_ms", "min")
)


def pack(values):
    """Tenths as little-endian 16-bit integers, to keep a year of hourly forecasts small."""
    tenths = np.round(np.asarray(values, float) * 10)
    assert np.abs(tenths).max() < 2**15
    return base64.b64encode(tenths.astype("<i2").tobytes()).decode()


forecasts, peaks = {}, {}
for market in spikes.MARKETS:
    actual, level, series = spikes.load(market)
    for (model, objective), values in series.items():
        if model != "naive":  # The saved forecasts must be the ones behind the accuracy numbers.
            run = models.query(
                "market == @market and model == @model and objective == @objective and layout == 'long'"
            )
            assert abs(np.abs(values - actual.to_numpy()).mean() / run.mae.iloc[0] - 1) < 0.01, (
                market,
                model,
            )
    named = {f"{model}-{objective}": v for (model, objective), v in series.items() if model != "naive"}
    forecasts[market] = {
        "start": actual.index[0].isoformat(),
        "series": {name: pack(v) for name, v in ({"actual": actual} | named).items()},
    }
    deviation = actual.to_numpy() - level
    peaks[market] = {"spike": int(deviation.argmax()), "low": int(deviation.argmin())}

joint = pd.read_json(here / "joint.jsonl", lines=True)
joint = joint[["model", "objective", "inputs", "mae", "rmse", "tuning_error"]].round(4)

# hBoost setups next to CatBoost. A trial is not part of the library.
SETUPS = [
    ("hBoost, constant leaves", "accuracy", dict(model="hboost", layout="long")),
    ("hBoost, linear leaves", "variants", dict(variant="step-linear")),
    ("hBoost, Thief", "variants", dict(variant="thief")),
    ("hBoost, normalised by mean", "variants", dict(variant="step-linear-normalize")),
    ("hBoost, normalised by median", "variants", dict(variant="step-linear-median")),
    ("hBoost, Thief, normalised by mean", "variants", dict(variant="thief-normalize")),
    ("hBoost, Thief, normalised by median", "variants", dict(variant="thief-median")),
    ("hBoost, Ensembler", "variants", dict(variant="ensembler")),
    ("hBoost, Fourier weights (trial)", "trial", dict(variant="fourier")),
    ("CatBoost", "accuracy", dict(model="catboost", layout="long")),
    ("CatBoost, normalised by mean (trial)", "trial", dict(variant="norm-catboost")),
    ("CatBoost, inputs of Ensembler (trial)", "trial", dict(variant="ensembler-catboost")),
]
setups = []
for name, file, keys in SETUPS:
    runs = pd.read_json(here / f"{file}.jsonl", lines=True)
    runs = runs[(runs[list(keys)] == list(keys.values())).all(axis=1)]
    runs = runs.drop_duplicates(["market", "objective"], keep="last")
    assert len(runs) == 2 * len(spikes.MARKETS), name
    setups += runs[["market", "objective", "mae", "rmse"]].round(4).assign(setup=name).to_dict("records")

# Germany with and without load minus 0.4 times wind and solar.
RESIDUAL = {
    "hBoost, linear leaves": "step-linear",
    "hBoost, normalised by mean": "step-linear-normalize",
    "hBoost, normalised by median": "step-linear-median",
    "hBoost, Thief, normalised by mean": "thief-normalize",
    "hBoost, Thief, normalised by median": "thief-median",
    "CatBoost": None,
}
runs = pd.read_json(here / "residual.jsonl", lines=True).query("residual == 0.4")
residual = []
for name, variant in RESIDUAL.items():
    own = runs[runs.variant.isna() if variant is None else runs.variant == variant]
    assert len(own) == 2, name
    residual += own[["objective", "mae", "rmse"]].round(4).assign(setup=name).to_dict("records")

data = {
    "setups": setups,
    "residual": residual,
    "joint": json.loads(joint.to_json(orient="records")),
    "ext": spikes.table().round(4).to_dict("records"),
    "fc": forecasts,
    "peaks": peaks,
    "acc": models.to_dict("records"),
    "naive": naive.to_dict("index"),
    "speed": speed.round(3).to_dict("records"),
}
page = (here / "report.template.html").read_text()
slots = {
    "TITLE": TITLE,
    "LEAD": LEAD,
    "SETUP_TITLE": SETUP_TITLE,
    "SETUP_TEXT": SETUP_TEXT,
    "RESIDUAL_TITLE": RESIDUAL_TITLE,
    "RESIDUAL_TEXT": RESIDUAL_TEXT,
    "JOINT_TITLE": JOINT_TITLE,
    "JOINT_TEXT": JOINT_TEXT,
    "DATA": json.dumps(data),
}
for slot, text in slots.items():
    page = page.replace(f"__{slot}__", text)
(here / "report.html").write_text(page)
