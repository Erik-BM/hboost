# hBoost

<!-- --8<-- [start:intro] -->
Gradient boosting for forecasting, with a Rust core and a Python interface. The time axis is part
of the data model: a lookback window `(N, T_in, F)` goes in and a horizon `(N, T_out, K)` comes out.

```python
import numpy as np
from hboost import HBoost, make_windows

hours = np.arange(24 * 400)
temperature = 10 + 8 * np.sin(2 * np.pi * hours / 24) + np.random.normal(size=hours.size)
load = 50 - temperature + 5 * (hours % 24 > 7) + np.random.normal(size=hours.size)

w = make_windows(
    np.column_stack([load, temperature]),   # (T, F) history
    input_length=168, horizon=24, stride=24,
    targets=[0],                            # forecast the load
    future=temperature[:, None],            # known ahead of time, e.g. a weather forecast
)
model = HBoost(strategy="step", seasonal_lags=[24, 168], early_stopping_rounds=30)
model.fit(w.X[:-30], w.y[:-30], X_future=w.X_future[:-30])
forecast = model.predict(w.X[-30:], X_future=w.X_future[-30:])   # (30, 24, 1)
```
<!-- --8<-- [end:intro] -->

## Install

<!-- --8<-- [start:install] -->
Needs Python 3.10 or newer.

```bash
pip install hboost
```

`pip install "hboost[tune]"` adds scikit-learn and Optuna, which `tune` needs. Nightly builds of `main` are among the
[releases on GitHub](https://github.com/Erik-BM/hboost/releases). To build from source, install a Rust toolchain and
run `pip install .` in a clone of the repository.

### Optional: train on a GPU

With many windows, an NVIDIA GPU makes training faster. Add the GPU build, and choose the device:

```bash
pip install "hboost[cuda]"
```

```python
model = HBoost(device="cuda")   # the default is "cpu"
```

With 100,000 windows, a Tesla T4 was 5 times as fast as 4 cores of a recent server for `strategy="trajectory"`, and 9 times for
`"step"`. Every loss, strategy and parameter works, and forecasting does not need the GPU. It takes 64-bit Linux
on x86, a GPU from 2018 (Turing) or newer and driver 525 or newer, but no CUDA toolkit.
[Training on a GPU](https://hboost.readthedocs.io/en/latest/gpu/) has the details and more times.
<!-- --8<-- [end:install] -->

## How it uses the time axis

<!-- --8<-- [start:time] -->
![A table that repeats the same past in every row, next to one stored series with overlapping windows](https://raw.githubusercontent.com/Erik-BM/hboost/main/docs/images/one_series.svg)

*The same data twice, with a lookback of 14 steps and a horizon of 4. Darker cells are higher values.*

- **Splits know about time.** A split reads a feature at a lag, a rolling statistic at a lag, a
  known future input, the forecast step, or the latest value at the same phase of a season.
- **One tree covers the horizon.** With `strategy="trajectory"` each leaf stores a whole
  `(T_out, K)` trajectory. Splits are searched on a small random projection of the gradients
  (`sketch_dim`), so the search does not get slower as the horizon grows. Leaf values use every
  output.
- **Overlapping windows are stored once.** `make_windows` returns views, and the model bins the
  underlying series instead of every copy of it.
- **Order is respected.** Early stopping holds out the latest windows and drops training windows
  whose targets overlap them. Row subsampling draws blocks of consecutive windows.
  `rolling_origin_splits` does the same for cross-validation.
- **Levels can move.** `baseline="last"`, `"mean"` or `("seasonal", s)` makes the trees learn the
  deviation from a simple forecast, since trees alone cannot extrapolate.
- **Targets can be transformed.** `transform=(function, inverse)` trains on any rising function of the
  target and turns the forecast back.

![Errors of 24 hours are mixed into 4 numbers, splits are searched on those, and each leaf holds a 24-hour curve](https://raw.githubusercontent.com/Erik-BM/hboost/main/docs/images/boosting_round.svg)

*One boosting round with `strategy="trajectory"`. The random mixtures are drawn anew for every tree.*
<!-- --8<-- [end:time] -->

## Choosing a strategy

<!-- --8<-- [start:strategy] -->
| | `"trajectory"` (default) | `"step"` | `"causal"` |
|---|---|---|---|
| Tree row | one window | one (window, step) pair | one window, with a tree per step |
| Leaf | `(T_out, K)` trajectory | `K` values | `K` values, added to this step and all later ones |
| Future inputs | any step can split the whole trajectory | each step sees its own value | each step sees values up to its own |
| Use it when | the horizon moves together, or training speed matters | known future inputs drive the target | a step must not depend on later ones |
<!-- --8<-- [end:strategy] -->

## Guide

Every topic has a page in the [documentation](https://hboost.readthedocs.io/en/latest/) with the details, and a script in
[`examples/`](https://github.com/Erik-BM/hboost/tree/main/examples/) that runs as it is, on made-up data:

| Topic | Documentation | Example |
|---|---|---|
| A first forecast, importances, saving and loading | this page | [quickstart.py](https://github.com/Erik-BM/hboost/blob/main/examples/quickstart.py) |
| Strategies and dependence between steps | [Strategies](https://hboost.readthedocs.io/en/latest/strategies/) | [strategies.py](https://github.com/Erik-BM/hboost/blob/main/examples/strategies.py) |
| Linear leaves, extrapolation, monotonic constraints, shape and randomness of trees | [Leaves and constraints](https://hboost.readthedocs.io/en/latest/leaves/) | [constraints.py](https://github.com/Erik-BM/hboost/blob/main/examples/constraints.py) |
| Rare spikes in an input: `line_trim` | [Leaves and constraints](https://hboost.readthedocs.io/en/latest/leaves/#rare-spikes-in-an-input) | [spikes.py](https://github.com/Erik-BM/hboost/blob/main/examples/spikes.py) |
| Missing values and weights | [Preparing the data](https://hboost.readthedocs.io/en/latest/data/#missing-values) | [missing_and_weights.py](https://github.com/Erik-BM/hboost/blob/main/examples/missing_and_weights.py) |
| Several targets, of different size or in order | [Preparing the data](https://hboost.readthedocs.io/en/latest/data/#targets-of-different-size) | [several_targets.py](https://github.com/Erik-BM/hboost/blob/main/examples/several_targets.py) |
| Transforming the target, normalising windows | [Preparing the data](https://hboost.readthedocs.io/en/latest/data/#transforming-the-target) | [transform_and_normalize.py](https://github.com/Erik-BM/hboost/blob/main/examples/transform_and_normalize.py) |
| Categorical inputs | [Preparing the data](https://hboost.readthedocs.io/en/latest/data/#categorical-inputs) | [categorical.py](https://github.com/Erik-BM/hboost/blob/main/examples/categorical.py) |
| Where training starts: `boost_from` and `init_score` | [Preparing the data](https://hboost.readthedocs.io/en/latest/data/#choosing-where-training-starts) | [starting_point.py](https://github.com/Erik-BM/hboost/blob/main/examples/starting_point.py) |
| Quantiles | [Also supported](#also-supported) | [quantiles.py](https://github.com/Erik-BM/hboost/blob/main/examples/quantiles.py) |
| `Thief` and `Ensembler` | [Combined models](https://hboost.readthedocs.io/en/latest/combined/) | [combined_models.py](https://github.com/Erik-BM/hboost/blob/main/examples/combined_models.py) |
| `HBoostClassifier` and `HBoostExceedance` | [Forecasting classes](https://hboost.readthedocs.io/en/latest/classes/) | [classes.py](https://github.com/Erik-BM/hboost/blob/main/examples/classes.py) |
| Training for a given time, tuning the parameters | [Training time and tuning](https://hboost.readthedocs.io/en/latest/tuning/) | [tuning.py](https://github.com/Erik-BM/hboost/blob/main/examples/tuning.py) |
| Training on an NVIDIA GPU | [Training on a GPU](https://hboost.readthedocs.io/en/latest/gpu/) | [gpu.py](https://github.com/Erik-BM/hboost/blob/main/examples/gpu.py) |
| Why a forecast came out as it did | [Explaining forecasts](https://hboost.readthedocs.io/en/latest/explain/) | [explain.py](https://github.com/Erik-BM/hboost/blob/main/examples/explain.py) |

```bash
python examples/quickstart.py
```

The [API reference](https://hboost.readthedocs.io/en/latest/api/) comes from the docstrings, so `help(HBoost)` shows the same.

## Also supported

<!-- --8<-- [start:more] -->
L2, L1, Huber, MAPE and multi-quantile losses (`objective="quantile", quantiles=[0.1, 0.5, 0.9]`, sorted
so they never cross), missing inputs and targets, weights for every target, callbacks, `n_jobs` to limit the threads,
`save`/`load` as JSON, and pickling. `feature_importances_` has one number per input feature and
`feature_importances()` one per lag, and `explain` splits every forecast into what the inputs contributed. MAPE divides by the size of the target, or by 1 for smaller ones, so
targets should be well above 1.

`X` can also be a plain `(N, F)` table with `(N,)` or `(N, K)` targets, for problems without a time axis.

Windows from several series can be concatenated. The model then cannot infer their time order, so
pass `eval_set` instead of relying on the automatic hold-out.
<!-- --8<-- [end:more] -->

## Benchmark: day-ahead electricity prices

<!-- --8<-- [start:benchmark] -->
Five markets from the [open-access EPF dataset](https://zenodo.org/records/4624805), 24 hourly
prices per day. Every model gets the same inputs: 168 hours of price and two exogenous series,
day-ahead forecasts of those two series, and the weekday. The last 364 days are the test set. The
364 days before them choose the tree size, column sampling and number of rounds, and each model is
then refitted once. Numbers are the error relative to the naive forecast, averaged over the markets.

| Layout | Model | MAE, L2 loss | RMSE, L2 loss | MAE, L1 loss | RMSE, L1 loss |
|---|---|---|---|---|---|
| one row per (day, hour) | hBoost `step`, linear leaves | **0.745** | **0.776** | **0.682** | **0.712** |
| | hBoost `step` | 0.749 | 0.815 | 0.743 | 0.777 |
| | CatBoost | 0.758 | 0.807 | 0.708 | 0.756 |
| | XGBoost | 0.752 | 0.816 | 0.751 | 0.790 |
| | LightGBM | 0.796 | 0.907 | 0.735 | 0.783 |
| one row per day | hBoost `trajectory`, linear leaves | 0.810 | 0.791 | **0.720** | **0.727** |
| | hBoost `trajectory` | 0.841 | 0.824 | 0.790 | 0.779 |
| | CatBoost `MultiRMSE` | **0.808** | **0.790** | n/a | n/a |
| | XGBoost `multi_output_tree` | 0.850 | 0.817 | 0.781 | 0.768 |
| | LightGBM, 24 models | 0.833 | 0.807 | 0.799 | 0.783 |

<img src="https://raw.githubusercontent.com/Erik-BM/hboost/main/docs/images/error.svg" width="49%" alt="Error relative to the naive forecast by market. Average: hBoost 0.682, CatBoost 0.708, LightGBM 0.735, XGBoost 0.751."> <img src="https://raw.githubusercontent.com/Erik-BM/hboost/main/docs/images/training_time.svg" width="49%" alt="Training time in seconds. One row per hour: hBoost 2.7, LightGBM 3.9, XGBoost 5.4, CatBoost 9.9. One row per day: hBoost 0.8, CatBoost 6.7, LightGBM 12.5, XGBoost 20.7.">

*Left: one row per (day, hour), L1 loss, hBoost `step` with linear leaves. Right: L2 loss, 1,456 days and up to 32 leaves. LightGBM\* is 24 models, one per hour.*

![Hourly German prices for 16 to 22 October 2017 with the hBoost forecast and the naive forecast](https://raw.githubusercontent.com/Erik-BM/hboost/main/docs/images/week.svg)

*A week of the test year, picked because its error relative to the naive forecast (0.48) equals that of the full year.*
<!-- --8<-- [end:benchmark] -->

With constant leaves hBoost is on par with the established libraries. With linear leaves, the default, and the L1
loss it is ahead of them, and a single model trains fastest in every setup.
[The benchmark page](https://hboost.readthedocs.io/en/latest/benchmark/) has the intervals, the speed, price spikes and lows, the other hBoost settings, and the scripts that reproduce the runs.

## Development

```bash
cargo test --release -p hboost-core
maturin develop --release && pytest
pip install -r docs/requirements.txt && mkdocs serve
```

`crates/hboost-core` is plain Rust without Python dependencies, `crates/hboost-py` holds
the bindings, `python/hboost` the user-facing API, and `packages/cuda` the package `hboost-cuda`. `docs/` builds the
documentation for Read the Docs. Its home page and the two tables above take their text from this file, between
the `--8<--` comments, the examples page from `examples/`, and the API reference from the docstrings. The tests run
every script in `examples/`.

To release, set the version in `Cargo.toml`, describe the changes in `CHANGELOG.md` and push a tag such as `v0.1.0`.
That uploads `hboost` and `hboost-cuda` to PyPI and makes a GitHub release, and Read the Docs builds the documentation of that version.
The Nightly workflow makes a prerelease of `main` after every day with new commits.

## License

[Apache-2.0](https://github.com/Erik-BM/hboost/blob/main/LICENSE)
