# HorizonBoost

Gradient boosting for forecasting, with a Rust core and a Python interface. The time axis is part
of the data model: a lookback window `(N, T_in, F)` goes in and a horizon `(N, T_out, K)` comes out.

```python
import numpy as np
from horizonboost import HorizonBoost, make_windows

hours = np.arange(24 * 400)
temperature = 10 + 8 * np.sin(2 * np.pi * hours / 24) + np.random.normal(size=hours.size)
load = 50 - temperature + 5 * (hours % 24 > 7) + np.random.normal(size=hours.size)

w = make_windows(
    np.column_stack([load, temperature]),   # (T, F) history
    input_length=168, horizon=24, stride=24,
    targets=[0],                            # forecast the load
    future=temperature[:, None],            # known ahead of time, e.g. a weather forecast
)
model = HorizonBoost(strategy="step", seasonal_lags=[24, 168], early_stopping_rounds=30)
model.fit(w.X[:-30], w.y[:-30], X_future=w.X_future[:-30])
forecast = model.predict(w.X[-30:], X_future=w.X_future[-30:])   # (30, 24, 1)
```

## Install

Needs a Rust toolchain and Python 3.10 or newer.

```bash
pip install .
```

## How it uses the time axis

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

## Choosing a strategy

| | `"trajectory"` (default) | `"step"` | `"causal"` |
|---|---|---|---|
| Tree row | one window | one (window, step) pair | one window, with a tree per step |
| Leaf | `(T_out, K)` trajectory | `K` values | `K` values, added to this step and all later ones |
| Future inputs | any step can split the whole trajectory | each step sees its own value | each step sees values up to its own |
| Use it when | the horizon moves together, or training speed matters | known future inputs drive the target | a step must not depend on later ones |

### Dependence between steps

- **One-way:** `strategy="causal"` starts the forecast of step `t+1` from that of step `t` and boosts
  the remaining error, so corrections add up along the horizon.
- **Two-way:** `strategy="step", neighbors=(n, m)` lets step `t` split on the forecasts of steps
  `t-n` to `t+m` from the previous boosting round. Every step reads forecasts that already exist, so
  nothing is circular. `neighbors=(n, 0)` only looks back. This suits horizons that are settled
  together, such as the 24 prices of a day-ahead auction.

### Beyond the training range

With `extrapolate=True`, a leaf that reaches the outermost bin of an input it was split on follows a
straight line there instead of a constant. The line ends at twice the distance from the bin's edge
that the training rows covered, so extreme inputs cannot send the forecast to infinity.

### Lines instead of constants

By default (`linear_leaves=True`), every leaf gets a slope in one past or future input: the one, among
those the leaf was split on, that fits best. The line ends where the leaf's training data does, unless
`extrapolate` is on as well. `linear_leaves=False` keeps leaves constant.

### Monotonic constraints

`monotone_future={0: 1, 1: -1}` makes every forecast rise, or at least not fall, with the first future
input and never rise with the second, for instance a price with the load and the wind forecast of its
hour. `monotone` does the same for inputs in `X`, for all lags of a feature. The constraints hold
exactly for every step and quantile, also outside the training range, with every strategy and with
linear leaves. Two limits:

- They rule out the rolling `"std"` and `"diff"` of a constrained feature, and a baseline that rises
  with a feature that must lower the forecast.
- They fit `strategy="step"` best. One leaf of a `trajectory` settles all hours at once, so a
  constraint also holds back hours that the input does not affect, which costs accuracy.

### Temporal hierarchy (THieF)

`Thief` forecasts a day from the top down: its mean, then how each block of hours differs from that
mean, then how each hour differs from its block. The sum is averaged with a model that forecasts the
hours directly.

```python
from horizonboost import HorizonBoost, Thief

model = Thief(
    HorizonBoost(strategy="step", seasonal_lags=[24, 168], objective="l1"),
    blocks=[8 <= hour < 20 for hour in range(24)],   # peak and off-peak
)
model.fit(w.X[:-30], w.y[:-30], X_future=w.X_future[:-30])
```

`blocks` takes any labels, `period` any number of steps, `direct` the weight of the direct model, and
`levels` parameters for single levels. Every window must start at the beginning of a period.
Quantiles, baselines and monotonic constraints do not carry over from the levels to their sum, so
`Thief` refuses them.

### Normalising windows

When the level and spread of a series drift, put every window on a common scale:

```python
HorizonBoost(strategy="step", normalize="median", normalize_future={0: 1})
```

Every past feature has its center in the window subtracted and is divided by its spread there, and the
forecast is turned back into the original units. Center and spread become inputs too. `"mean"` uses the
mean and standard deviation, `"median"` the median and interquartile range, which one spike does not move.
`normalize_future={0: 1}` puts the first future input on the scale of the second past feature, for
instance a load forecast on that of the load; others stay as they are. The loss is still measured in the
original units. `Thief` normalises once, before it splits the day.

It does not work with the Huber loss or with `monotone` (`monotone_future` is fine), and overlapping
windows are no longer stored once, so many of them need more memory.

## Also supported

L2, L1, Huber and multi-quantile losses (`objective="quantile", quantiles=[0.1, 0.5, 0.9]`, sorted
so they never cross), NaN in inputs and targets, sample weights, column sampling, callbacks,
`feature_importances()`, `save`/`load` as JSON, and pickling.

Windows from several series can be concatenated. The model then cannot infer their time order, so
pass `eval_set` instead of relying on the automatic hold-out.

## Benchmark: day-ahead electricity prices

Five markets from the [open-access EPF dataset](https://zenodo.org/records/4624805), 24 hourly
prices per day. Every model gets the same inputs: 168 hours of price and two exogenous series,
day-ahead forecasts of those two series, and the weekday. The last 364 days are the test set. The
364 days before them choose the tree size, column sampling and number of rounds, and each model is
then refitted once. Numbers are the error relative to the naive forecast, averaged over the markets.

| Layout | Model | MAE, L2 loss | RMSE, L2 loss | MAE, L1 loss | RMSE, L1 loss |
|---|---|---|---|---|---|
| one row per (day, hour) | HorizonBoost `step`, linear leaves | **0.745** | **0.776** | **0.682** | **0.712** |
| | HorizonBoost `step` | 0.749 | 0.815 | 0.743 | 0.777 |
| | CatBoost | 0.758 | 0.807 | 0.708 | 0.756 |
| | XGBoost | 0.752 | 0.816 | 0.751 | 0.790 |
| | LightGBM | 0.796 | 0.907 | 0.735 | 0.783 |
| one row per day | HorizonBoost `trajectory`, linear leaves | 0.810 | 0.791 | **0.720** | **0.727** |
| | HorizonBoost `trajectory` | 0.841 | 0.824 | 0.790 | 0.779 |
| | CatBoost `MultiRMSE` | **0.808** | **0.790** | n/a | n/a |
| | XGBoost `multi_output_tree` | 0.850 | 0.817 | 0.781 | 0.768 |
| | LightGBM, 24 models | 0.833 | 0.807 | 0.799 | 0.783 |

With constant leaves HorizonBoost is on par with the established libraries. With linear leaves,
the default, and the L1 loss it is ahead of them: 0.027 below CatBoost, the runner-up (95% interval 0.012 to 0.042,
resampling weeks). With the L2 loss its lead over CatBoost and XGBoost in MAE is within the noise.
LightGBM's own version, `linear_tree`, has no L1 loss and did not help it with L2 (0.809 against
0.796). Linear leaves were one of about a dozen setups tried, listed below; the year before the test
year favours them too. Early test results prompted a look at HorizonBoost's
weaknesses, although the resulting fixes were diagnosed on earlier years only.

Speed on the German market: 1,456 training days, up to 32 leaves, L2 loss, 300 rounds with one row per
(day, hour) and 100 rounds with one row per day. Prediction covers 364 days. Each time is the better
of two runs, taken in turn on a 10-core machine.

| Layout | Model | Train, 1 thread | Train, 4 threads | Predict, 1 thread | Predict, 4 threads |
|---|---|---|---|---|---|
| one row per (day, hour) | HorizonBoost `step` | **7.4 s** | **2.8 s** | 48 ms | 13 ms |
| | HorizonBoost `Thief`, normalised by the mean | 31.2 s | 10.8 s | 122 ms | 43 ms |
| | CatBoost | 38.4 s | 10.1 s | **25 ms** | **8 ms** |
| | XGBoost | 11.6 s | 5.5 s | 29 ms | 9 ms |
| | LightGBM | 9.9 s | 4.2 s | 96 ms | 27 ms |
| one row per day | HorizonBoost `trajectory` | **2.2 s** | **0.8 s** | 1.4 ms | 0.8 ms |
| | CatBoost `MultiRMSE` | 23.2 s | 6.7 s | **1.0 ms** | **0.7 ms** |
| | XGBoost `multi_output_tree` | 37.7 s | 20.7 s | 1.5 ms | **0.7 ms** |
| | LightGBM, 24 models | 23.0 s | 12.5 s | 86 ms | 28 ms |

With its default linear leaves, a single HorizonBoost model trains fastest in every setup, by a wide margin with
one row per day. With one row per (day, hour) it predicts more slowly than CatBoost and XGBoost. `Thief` trains
four models, which takes about four times as long.

Price spikes and lows are the 5% of hours furthest above and below the previous week's median price.
With one row per (day, hour), average of the five markets:

| Model | Spikes caught, L2 / L1 loss | Error in spikes, L2 / L1 | Lows caught, L2 / L1 | Error in lows, L2 / L1 |
|---|---|---|---|---|
| HorizonBoost `Thief`, normalised | **64% / 65%** | **0.77 / 0.78** | **60% / 60%** | **0.66 / 0.67** |
| HorizonBoost `step`, linear leaves | 59% / 61% | 0.86 / 0.90 | 58% / 59% | 0.73 / 0.67 |
| HorizonBoost `step`, constant leaves | 60% / 58% | 0.84 / 1.00 | 57% / 57% | 0.77 / 0.71 |
| CatBoost, normalised by the mean | 63% / 64% | 0.81 / 0.83 | 59% / 57% | 0.74 / 0.73 |
| CatBoost | 61% / 60% | 0.84 / 0.96 | 57% / 59% | 0.79 / 0.69 |
| XGBoost | 59% / 60% | 0.88 / 0.96 | 56% / 56% | 0.75 / 0.74 |
| LightGBM | 58% / 58% | 0.87 / 1.00 | 55% / 57% | 0.90 / 0.74 |
| Naive | 50% | 1.00 | 37% | 1.00 |

An hour is caught when it is also among the model's own 5% most extreme forecasts; errors are relative
to the naive forecast. `Thief` is normalised by the setting with the lower error in the tuning year: the mean
for L2, the median for L1. Without normalising, L2 is better on spikes. Every model forecasts spikes too low
and lows too high.

Data from the other four markets does not improve the German forecast. The table shows the mean
absolute error in euros per MWh for 2016, the last year all five datasets share:

| Model | Loss | Germany only | + yesterday's prices | + past week's prices | + their other series |
|---|---|---|---|---|---|
| HorizonBoost `step` | L1 | **3.45** | 3.47 | 3.69 | 3.85 |
| CatBoost | L1 | **3.61** | 3.62 | 3.71 | 3.90 |
| XGBoost | L1 | 3.54 | **3.49** | 3.76 | 3.87 |
| LightGBM | L1 | **3.56** | 3.60 | 3.73 | 3.98 |
| HorizonBoost `step` | L2 | 3.80 | **3.67** | 3.78 | 4.18 |
| CatBoost | L2 | 4.28 | **3.97** | 4.05 | 4.15 |
| XGBoost | L2 | 3.80 | **3.68** | 4.04 | 4.24 |
| LightGBM | L2 | **3.80** | 3.90 | 4.04 | 4.08 |

The other HorizonBoost settings, on the same five markets. Leaves are constant unless
`linear_leaves` is listed. Test errors are relative to the naive
forecast. The tuning column is the change in error against `step` in the year before the test year,
which is the fairer basis for choosing a setting:

| Setup | MAE, L2 / L1 | RMSE, L2 / L1 | Tuning year, L2 / L1 |
|---|---|---|---|
| `step` | 0.749 / 0.743 | 0.815 / 0.777 | |
| + `linear_leaves` | 0.745 / 0.682 | 0.776 / 0.712 | -1.9% / -1.1% |
| + `linear_leaves`, `extrapolate` | 0.742 / 0.681 | 0.766 / 0.709 | -1.9% / -0.9% |
| + `linear_leaves`, `monotone_future` | 0.748 / 0.691 | 0.803 / 0.722 | -1.3% / -0.6% |
| + `linear_leaves`, `Thief` | 0.709 / 0.656 | 0.762 / 0.692 | -3.7% / -3.8% |
| + `linear_leaves`, `Thief(direct=0)` | 0.733 / 0.672 | 0.766 / 0.700 | -0.5% / -0.6% |
| + `linear_leaves`, `normalize="mean"` | 0.653 / 0.619 | 0.683 / 0.662 | -2.1% / -4.9% |
| + `linear_leaves`, `normalize="median"` | 0.646 / 0.609 | 0.733 / 0.682 | -2.1% / -6.4% |
| + `linear_leaves`, `normalize="mean"`, `Thief` | 0.632 / 0.644 | **0.664** / 0.692 | **-5.9%** / -6.6% |
| + `linear_leaves`, `normalize="median"`, `Thief` | **0.626 / 0.595** | 0.708 / **0.669** | -4.3% / **-8.4%** |
| Fourier weights, normalised by the mean (trial) | 0.712 / 0.663 | 0.743 / 0.690 | -4.1% / -4.6% |
| + `extrapolate` | 0.784 / 0.760 | 0.845 / 0.765 | +1.8% / +2.4% |
| + `neighbors=3` | 0.782 / 0.733 | 0.861 / 0.767 | +3.4% / +2.3% |
| + `neighbors=(3, 0)` | 0.760 / 0.773 | 0.816 / 0.833 | +0.8% / +0.9% |
| two models, the second reads the first's forecasts 3 hours either side | 0.757 / 0.735 | 0.825 / 0.781 | +1.8% / -0.7% |
| `causal` | 0.981 / 0.905 | 0.895 / 0.824 | +18.4% / +17.0% |
| `trajectory` | 0.841 / 0.790 | 0.824 / 0.779 | +5.9% / +3.5% |
| `trajectory`, `linear_leaves` | 0.810 / 0.720 | 0.791 / 0.727 | +2.3% / +1.5% |

- **Normalising** lowers the MAE of `step` by 9 to 12%. Nord Pool gains most (26 to 30%). It is not an
  advantage over other libraries: with inputs normalised by the mean, CatBoost improves as much (MAE 0.671 /
  0.628, RMSE 0.712 / 0.694).
- **Mean or median:** the tuning year favours the median with the L1 loss and the mean with L2. The mean
  is fragile. After the French spike of 7 November 2016, `Thief` with the L1 loss forecast far too high for a week, which
  made its MAE there 21% worse than without normalising. The median avoids that, but has the higher RMSE with L2.
- **`Thief`** with normalising is the most accurate setup, but it averages two models, which helps by
  itself: in a separate trial without normalising, averaging two direct models with different seeds gained 2% in the
  tuning year, against 3% for `Thief`. The hierarchy alone only ties with the direct model.
- **Fourier weights** of the day as targets, one model each, do not beat normalised hours. Without
  normalising they do worse than plain hours. One shared L2 model gives the same forecast either way.
- **Linear leaves** help most among the settings of the trees. Extrapolation adds little on top of them
  and does harm without them.
- **Monotonic constraints** (price up with load, down with wind and solar) cost 0 to 2% in MAE. They
  are worth it for forecasts that respond sensibly to a changed input, not for accuracy: without
  them, the German model moves the wrong way in 2 to 4% of small changes, by up to 3 euros per MWh.
- **One-way** (`causal`) loses: errors carry over from step to step, and the 24 prices come out of
  one auction, so no hour comes before another.
- **Neighbours** do not pay off. In training, a neighbour's forecast has been fitted to the same day,
  so it gives away more than it can on new days. Training on forecasts that leave out the day's own
  block reduces this but does not remove it, and the version with two models, which does, is no
  better than plain `step`.

**Residual load.** The German dataset holds the load forecast of one grid zone, Amprion, but national wind and
solar, so load minus renewables mixes two scopes. Before the tuning year the price correlates 0.65 with the
load, 0.70 with that difference and 0.83 with the load minus 0.4 times the renewables. Adding the last one as an
input (`epf.py --residual 0.4`) changes the German MAE, in euros per MWh, as follows:

| Setup | L2 loss | L1 loss | Tuning year, L2 / L1 |
|---|---|---|---|
| `step` | 4.70 to 4.53 | 4.71 to 4.50 | +3.2% / +0.1% |
| `normalize="mean"` | 4.63 to 4.21 | 4.46 to 4.26 | -4.1% / -3.2% |
| `normalize="mean"`, `Thief` | 4.42 to **4.15** | 4.40 to **4.23** | -4.1% / -2.2% |

`benchmarks/accuracy.sh` and `benchmarks/speed.sh` reproduce the runs, and
`benchmarks/summarize.py` prints the tables per market. `benchmarks/forecasts.sh` then saves the
hourly test-year forecasts, `benchmarks/spikes.py` prints the spike and low results,
`benchmarks/joint.sh` runs the multi-market test and `benchmarks/variants.sh` the setups above, `benchmarks/residual.sh` the residual-load cases,
`benchmarks/fourier.py` one case of the CatBoost and Fourier trials, and
`benchmarks/report.py` turns everything into a page of charts, `benchmarks/report.html`.

## Development

```bash
cargo test --release -p horizonboost-core
maturin develop --release && pytest
```

`crates/horizonboost-core` is plain Rust without Python dependencies, `crates/horizonboost-py` holds
the bindings, and `python/horizonboost` the user-facing API.
