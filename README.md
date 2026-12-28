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
Needs Python 3.10 or newer, and the [GitHub CLI](https://cli.github.com) signed in to an account that can see this
private repository.

```bash
gh release download --repo Erik-BM/hboost --dir hboost-dist
pip install numpy
pip install --no-index --find-links hboost-dist hboost
```

`--no-index` keeps pip from looking for `hboost` on PyPI, where it is not published. For a nightly build of `main`,
name its release, as in `gh release download nightly-20270131`. To build from source, install a Rust toolchain and run
`pip install .` in a clone of the repository.
<!-- --8<-- [end:install] -->

## How it uses the time axis

<!-- --8<-- [start:time] -->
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

Every topic has a page in [`docs/`](docs/) with the details, and a script in [`examples/`](examples/) that runs as it
is, on made-up data:

| Topic | Documentation | Example |
|---|---|---|
| A first forecast, importances, saving and loading | this page | [quickstart.py](examples/quickstart.py) |
| Strategies and dependence between steps | [Strategies](docs/strategies.md) | [strategies.py](examples/strategies.py) |
| Linear leaves, extrapolation, monotonic constraints, shape and randomness of trees | [Leaves and constraints](docs/leaves.md) | [constraints.py](examples/constraints.py) |
| Missing values and weights | [Preparing the data](docs/data.md#missing-values) | [missing_and_weights.py](examples/missing_and_weights.py) |
| Several targets, of different size or in order | [Preparing the data](docs/data.md#targets-of-different-size) | [several_targets.py](examples/several_targets.py) |
| Transforming the target, normalising windows | [Preparing the data](docs/data.md#transforming-the-target) | [transform_and_normalize.py](examples/transform_and_normalize.py) |
| Categorical inputs | [Preparing the data](docs/data.md#categorical-inputs) | [categorical.py](examples/categorical.py) |
| Where training starts: `boost_from` and `init_score` | [Preparing the data](docs/data.md#choosing-where-training-starts) | [starting_point.py](examples/starting_point.py) |
| Quantiles | [Also supported](#also-supported) | [quantiles.py](examples/quantiles.py) |
| `Thief` and `Ensembler` | [Combined models](docs/combined.md) | [combined_models.py](examples/combined_models.py) |
| `HBoostClassifier` and `HBoostExceedance` | [Forecasting classes](docs/classes.md) | [classes.py](examples/classes.py) |
| Training for a given time, tuning the parameters | [Training time and tuning](docs/tuning.md) | [tuning.py](examples/tuning.py) |

```bash
python examples/quickstart.py
```

The docstrings hold the API reference: `help(HBoost)`.

## Also supported

<!-- --8<-- [start:more] -->
L2, L1, Huber, MAPE and multi-quantile losses (`objective="quantile", quantiles=[0.1, 0.5, 0.9]`, sorted
so they never cross), missing inputs and targets, weights for every target, callbacks, `n_jobs` to limit the threads,
`save`/`load` as JSON, and pickling. `feature_importances_` has one number per input feature and
`feature_importances()` one per lag. MAPE divides by the size of the target, or by 1 for smaller ones, so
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
<!-- --8<-- [end:benchmark] -->

With constant leaves hBoost is on par with the established libraries. With linear leaves, the default, and the L1
loss it is ahead of them, and a single model trains fastest in every setup. [docs/benchmark.md](docs/benchmark.md) has
the intervals, the speed, price spikes and lows, the other hBoost settings, and the scripts that reproduce the runs.

## Development

```bash
cargo test --release -p hboost-core
maturin develop --release && pytest
pip install -r docs/requirements.txt && mkdocs serve
```

`crates/hboost-core` is plain Rust without Python dependencies, `crates/hboost-py` holds
the bindings, and `python/hboost` the user-facing API. `docs/` builds the
documentation for Read the Docs. Its home page and the two tables above take their text from this file, between
the `--8<--` comments, the examples page from `examples/`, and the API reference from the docstrings. The tests run
every script in `examples/`.

To release, set the version in `Cargo.toml`, describe the changes in `CHANGELOG.md` and push a tag such as `v0.1.0`.
That makes a GitHub release. The Nightly workflow makes a prerelease of `main` after every day with new commits.

## License

[Apache-2.0](https://github.com/Erik-BM/hboost/blob/main/LICENSE)
