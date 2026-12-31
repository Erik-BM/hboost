# Benchmark: day-ahead electricity prices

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

![Error relative to the naive forecast by market. Average: hBoost 0.682, CatBoost 0.708, LightGBM 0.735, XGBoost 0.751.](images/error.svg)

![Training time in seconds. One row per hour: hBoost 2.7, LightGBM 3.9, XGBoost 5.4, CatBoost 9.9. One row per day: hBoost 0.8, CatBoost 6.7, LightGBM 12.5, XGBoost 20.7.](images/training_time.svg)

*First: one row per (day, hour), L1 loss, hBoost `step` with linear leaves. Second: L2 loss, 1,456 days and up to 32 leaves. LightGBM\* is 24 models, one per hour.*

![Hourly German prices for 16 to 22 October 2017 with the hBoost forecast and the naive forecast](images/week.svg)

*A week of the test year, picked because its error relative to the naive forecast (0.48) equals that of the full year.*

With constant leaves hBoost is on par with the established libraries. With linear leaves,
the default, and the L1 loss it is ahead of them: 0.027 below CatBoost, the runner-up (95% interval 0.012 to 0.042,
resampling weeks). With the L2 loss its lead over CatBoost and XGBoost in MAE is within the noise.
LightGBM's own version, `linear_tree`, has no L1 loss and did not help it with L2 (0.809 against
0.796). Linear leaves were one of about a dozen setups tried, listed below; the year before the test
year favours them too. Early test results prompted a look at hBoost's
weaknesses, although the resulting fixes were diagnosed on earlier years only.

Speed on the German market: 1,456 training days, up to 32 leaves, L2 loss, 300 rounds with one row per
(day, hour) and 100 rounds with one row per day. Prediction covers 364 days. Each time is the best
of two to four runs, taken in turn on a 10-core machine.

| Layout | Model | Train, 1 thread | Train, 4 threads | Predict, 1 thread | Predict, 4 threads |
|---|---|---|---|---|---|
| one row per (day, hour) | hBoost `step` | **7.4 s** | **2.7 s** | 48 ms | 13 ms |
| | hBoost `Thief`, normalised by the mean | 30.6 s | 10.4 s | 122 ms | 40 ms |
| | hBoost `Ensembler` | 77.5 s | 25.9 s | 260 ms | 91 ms |
| | CatBoost | 37.9 s | 9.9 s | **24 ms** | **7 ms** |
| | XGBoost | 11.1 s | 5.4 s | 29 ms | 8 ms |
| | LightGBM | 9.8 s | 3.9 s | 96 ms | 27 ms |
| one row per day | hBoost `trajectory` | **2.2 s** | **0.8 s** | 1.4 ms | 0.8 ms |
| | CatBoost `MultiRMSE` | 23.2 s | 6.7 s | **1.0 ms** | **0.7 ms** |
| | XGBoost `multi_output_tree` | 37.7 s | 20.7 s | 1.5 ms | **0.7 ms** |
| | LightGBM, 24 models | 23.0 s | 12.5 s | 86 ms | 28 ms |

With its default linear leaves, a single hBoost model trains fastest in every setup, by a wide margin with
one row per day. With one row per (day, hour) it predicts more slowly than CatBoost and XGBoost. `Thief` trains
four models, which takes about four times as long, and `Ensembler` eight, which takes about ten times as long.

Price spikes and lows are the 5% of hours furthest above and below the previous week's median price.
With one row per (day, hour), average of the five markets:

| Model | Spikes caught, L2 / L1 loss | Error in spikes, L2 / L1 | Lows caught, L2 / L1 | Error in lows, L2 / L1 |
|---|---|---|---|---|
| hBoost `Ensembler` | **66% / 66%** | **0.76 / 0.79** | **61% / 60%** | **0.65 / 0.66** |
| hBoost `step`, linear leaves | 59% / 61% | 0.86 / 0.90 | 58% / 59% | 0.73 / 0.67 |
| hBoost `step`, constant leaves | 60% / 58% | 0.84 / 1.00 | 57% / 57% | 0.77 / 0.71 |
| CatBoost, inputs and average of `Ensembler` | 64% / 65% | 0.78 / 0.80 | 60% / 59% | 0.69 / 0.71 |
| CatBoost | 61% / 60% | 0.84 / 0.96 | 57% / 59% | 0.79 / 0.69 |
| XGBoost | 59% / 60% | 0.88 / 0.96 | 56% / 56% | 0.75 / 0.74 |
| LightGBM | 58% / 58% | 0.87 / 1.00 | 55% / 57% | 0.90 / 0.74 |
| Naive | 50% | 1.00 | 37% | 1.00 |

An hour is caught when it is also among the model's own 5% most extreme forecasts; errors are relative
to the naive forecast. Without normalising, L2 is better on spikes. Every model forecasts spikes too low
and lows too high.

Data from the other four markets hardly helps the German forecast. With the L2 loss, yesterday's prices
lower the error of three of the four models by 3 to 7%. With L1, which is more accurate here, they change
little. More data than that raises most errors, and the lowest one of all needs Germany only. The table
shows the mean absolute error in euros per MWh for 2016, the last year all five datasets share:

| Model | Loss | Germany only | + yesterday's prices | + past week's prices | + their other series |
|---|---|---|---|---|---|
| hBoost `step`, linear leaves | L1 | **3.45** | 3.47 | 3.69 | 3.85 |
| CatBoost | L1 | **3.61** | 3.62 | 3.71 | 3.90 |
| XGBoost | L1 | 3.54 | **3.49** | 3.76 | 3.87 |
| LightGBM | L1 | **3.56** | 3.60 | 3.73 | 3.98 |
| hBoost `step`, linear leaves | L2 | 3.80 | **3.67** | 3.78 | 4.18 |
| CatBoost | L2 | 4.28 | **3.97** | 4.05 | 4.15 |
| XGBoost | L2 | 3.80 | **3.68** | 4.04 | 4.24 |
| LightGBM | L2 | **3.80** | 3.90 | 4.04 | 4.08 |

The other hBoost settings, on the same five markets. Leaves are constant unless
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
| + `linear_leaves`, `normalize="mean"`, `Thief` | 0.632 / 0.644 | **0.664** / 0.692 | -5.9% / -6.6% |
| + `linear_leaves`, `normalize="median"`, `Thief` | 0.626 / **0.595** | 0.708 / 0.669 | -4.3% / -8.4% |
| `Ensembler` | **0.607** / 0.597 | 0.683 / **0.657** | **-8.3% / -9.8%** |
| Fourier weights, normalised by the mean (trial) | 0.712 / 0.663 | 0.743 / 0.690 | -4.1% / -4.6% |
| + `extrapolate` | 0.784 / 0.760 | 0.845 / 0.765 | +1.8% / +2.4% |
| + `neighbors=3` | 0.766 / 0.736 | 0.829 / 0.806 | +1.0% / +1.6% |
| + `neighbors=(3, 0)` | 0.757 / 0.734 | 0.822 / 0.810 | +1.0% / +0.1% |
| two models, the second reads the first's forecasts 3 hours either side | 0.757 / 0.735 | 0.825 / 0.781 | +1.8% / -0.7% |
| `causal` | 0.981 / 0.905 | 0.895 / 0.824 | +18.4% / +17.0% |
| `trajectory` | 0.841 / 0.790 | 0.824 / 0.779 | +5.9% / +3.5% |
| `trajectory`, `linear_leaves` | 0.810 / 0.720 | 0.791 / 0.727 | +2.3% / +1.5% |

- **`Ensembler`** has the lowest error in the tuning year with both losses. In the test year it lowers the MAE with L2 by 4%
  against the best `Thief` (95% interval 1 to 6%), but only ties with it on L1: gains in Germany and Nord Pool
  are offset by France, where the half that is normalised by the mean suffers from the November 2016 spike. The same inputs and average for
  CatBoost give an MAE of 0.637 / 0.604 and an RMSE of 0.713 / 0.693. `Ensembler` is ahead of that in MAE by 0.029 (interval 0.016 to
  0.044) with L2, and within the noise with L1. Left out, since they added nothing or too little in the tuning year:
  `extrapolate`, and twice as many models. `combine` with a median instead of the average makes no difference in the tuning year
  (0.0 and -0.3%, L1 and L2). In the test year it lowers the MAE by 1% to 0.592 and 0.600, since it halves the damage in France.
- **Signed logarithm** as `transform`, tried in the tuning year only: outside Germany it lowers the error of `Ensembler` by 3% with
  L2 and 1% with L1. In Germany, where prices fall far below zero, it raises it to nine times as much and by 4%. On plain `step` it raises the error by
  3% and 1% on average. It is therefore not part of `Ensembler`.
- **Normalising** lowers the MAE of `step` by 9 to 12%. Nord Pool gains most (26 to 30%). It is not an
  advantage over other libraries: with inputs normalised by the mean, CatBoost improves as much (MAE 0.671 /
  0.628, RMSE 0.712 / 0.694).
- **Mean or median:** the tuning year favours the median with the L1 loss and the mean with L2. The mean
  is fragile. After the French spike of 7 November 2016, `Thief` with the L1 loss forecast far too high for a week, which
  made its MAE there 21% worse than without normalising. The median avoids that, but has the higher RMSE with L2.
- **`Thief`** averages two models, which helps by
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
- **Neighbours** do not pay off: the error in the tuning year rises by 0 to 2%. The inputs probably already tell every
  step what the forecasts of its neighbours could add. The version with two models is no better than plain
  `step` either.

**Residual load.** The German dataset holds the load forecast of one grid zone, Amprion, but national wind and
solar, so load minus renewables mixes two scopes. Before the tuning year the price correlates 0.65 with the
load, 0.70 with that difference and 0.83 with the load minus 0.4 times the renewables. Adding the last one as an
input (`epf.py --residual 0.4`) changes the German MAE, in euros per MWh, as follows. All
three setups have linear leaves:

| Setup | L2 loss | L1 loss | Tuning year, L2 / L1 |
|---|---|---|---|
| `step` | 4.70 to 4.53 | 4.71 to 4.50 | +3.2% / +0.1% |
| `normalize="mean"` | 4.63 to 4.21 | 4.46 to 4.26 | -4.1% / -3.2% |
| `normalize="mean"`, `Thief` | 4.42 to **4.15** | 4.40 to **4.23** | -4.1% / -2.2% |

## Dropout of trees

[`drop_rate`](leaves.md#shape-and-randomness-of-trees) trained on the five markets in both layouts, `step` and
`trajectory`, with constant leaves and the L2 loss. Tree size, column sampling and rounds are picked as above, for every
rate. The change in test-year error against no dropout, as a geometric mean over the ten cases:

| `drop_rate` | MAE | RMSE | Cases with a lower MAE |
|---|---|---|---|
| 0.01 | -1.0% | +0.3% | 7 |
| 0.02 | +0.7% | +1.3% | 5 |
| 0.1 | +2.6% | +0.6% | 4 |
| picked on the tuning year | -1.1% | +0.3% | 6 |

There is no clear gain here: single cases go from 5.5% lower to 12.8% higher MAE. The median number of rounds rose from
112 without dropout to 995 at 0.1. On the [public datasets](public_benchmark.md#dropout-of-trees) it helps a little more.
`benchmarks/dropout.sh` repeats both.

`benchmarks/accuracy.sh` and `benchmarks/speed.sh` reproduce the runs, and
`benchmarks/summarize.py` prints the tables per market. `benchmarks/forecasts.sh` then saves the
hourly test-year forecasts, `benchmarks/spikes.py` prints the spike and low results,
`benchmarks/joint.sh` runs the multi-market test and `benchmarks/variants.sh` the setups above, `benchmarks/residual.sh` the residual-load cases,
`benchmarks/fourier.py` one case of the CatBoost and Fourier trials, `benchmarks/explained_days.py` the example in
[Explaining forecasts](explain.md), and
`benchmarks/report.py` turns everything into a page of charts, `benchmarks/report.html`. There is no script for the classifier
losses, the spikes with constant leaves, the trials of the signed logarithm and of `combine`, and the
95% intervals.
