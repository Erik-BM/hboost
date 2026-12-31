# Benchmark: ten public datasets

hBoost against LightGBM, XGBoost and CatBoost on datasets that differ in field and size. On average the mean absolute errors
of the four are within about 1% of each other, except that LightGBM is 3% better where it trains one model per forecast step.
hBoost is usually the fastest to train.

| Dataset | Field | Series | Frequency | Lookback | Horizon | Source |
|---|---|---|---|---|---|---|
| Grocery sales | retail | 319 | weekly | 8 | 4 | [AutoGluon](https://auto.gluon.ai) |
| Influenza | health | 7 | weekly | 52 | 24 | [N-HiTS](https://github.com/Nixtla/neuralforecast) |
| Electricity prices | energy markets | 2 | hourly | 168 | 24 | [Nixtla](https://github.com/Nixtla/neuralforecast), France and Belgium |
| Exchange rates | finance | 8 | daily | 96 | 96 | [Lai et al.](https://github.com/laiguokun/multivariate-time-series-data) |
| ETTh1 | power transformers | 7 | hourly | 168 | 96 | [ETDataset](https://github.com/zhouhaoyi/ETDataset) |
| Weather | meteorology | 21 | 10 minutes | 144 | 96 | [N-HiTS](https://github.com/Nixtla/neuralforecast) |
| Solar | solar power | 137 | 10 minutes | 144 | 96 | [Lai et al.](https://github.com/laiguokun/multivariate-time-series-data) |
| Electricity | power consumption | 321 | hourly | 168 | 96 | [Lai et al.](https://github.com/laiguokun/multivariate-time-series-data) |
| Traffic | road use | 862 | hourly | 168 | 96 | [Lai et al.](https://github.com/laiguokun/multivariate-time-series-data) |
| M4 Monthly | mixed, mostly business | 48,000 | monthly | 24 | 18 | [M4 competition](https://github.com/Mcompetitions/M4-methods) |

## Setup

- One model per dataset forecasts all of its series. Every library gets the same windows, the same inputs and the same loss.
- Every window is put on its own scale before any library sees it: minus the mean of the lookback, divided by its standard
  deviation. Weights undo this in the loss, so that training minimises the error that is reported. hBoost's own `normalize`
  is off.
- Inputs are the lookback and the calendar. Prices also have the forecasts of generation and load, groceries the price
  and promotions.
- Training uses up to 10,000 windows, drawn at random, or 50,000 for M4. The validation period after the training
  period picks trees of 16 or 64 leaves and the number of rounds. That model is tested on the period after that as it is.
- All use a learning rate of 0.1, 64 bins and half of the inputs per tree. hBoost has linear leaves, its default.

Errors are on the scale of each series: its standard deviation in the training period, or for M4 and groceries the
in-sample error of the seasonal naive forecast, as in MASE. The seasonal naive forecast scores an sMAPE of 15.99 and
a MASE of 1.26 on M4 Monthly, the same as in the competition.

## Accuracy

Error relative to the naive forecast, averaged over the ten datasets. Lower is better. Naive is the last season, or the last value for
exchange rates and groceries.

| Layout | Loss | Metric | hBoost | LightGBM | XGBoost | CatBoost |
|---|---|---|---|---|---|---|
| one row per (window, step) | L1 | MAE | **0.801** | 0.806 | 0.805 | 0.804 |
| | L1 | MSE | **0.664** | 0.672 | 0.672 | 0.677 |
| | L2 | MAE | 0.842 | 0.843 | 0.838 | **0.834** |
| | L2 | MSE | 0.682 | 0.679 | **0.677** | 0.682 |
| one row per window | L2 | MAE | 0.853 | **0.825** | 0.855 | 0.853 |
| | L2 | MSE | 0.687 | **0.673** | 0.693 | 0.688 |

- **L1 loss** has the lowest MAE for every library. hBoost is ahead by 0.5 to 0.7% in MAE, which is within the noise or at its edge:
  the 95% intervals are 0.0 to 1.3% against LightGBM, -0.4 to 1.4% against XGBoost and -0.2 to 1.1% against CatBoost.
- **L2 loss, one row per step:** hBoost's MAE is 0.9% above CatBoost's (interval 0.2 to 1.8%) and 0.5% above XGBoost's (0.1 to
  1.0%). It ties with LightGBM.
- **L2 loss, one row per window:** LightGBM fits one model per step, up to 96, and hBoost's MAE is 3.4% above its (2.7 to 4.1%). Among
  the three that fit a single model there is no difference.

The intervals resample blocks of the test period. They cover neither the choice of datasets nor that of the training windows.

MAE per dataset with the L1 loss and one row per (window, step):

| Dataset | hBoost | LightGBM | XGBoost | CatBoost | Naive |
|---|---|---|---|---|---|
| Grocery sales | 0.854 | 0.859 | 0.869 | **0.842** | 1.328 |
| Influenza | **0.7922** | 0.8082 | 0.7945 | 0.8078 | 1.004 |
| Electricity prices | 0.2352 | 0.2358 | **0.2346** | 0.2364 | 0.377 |
| Exchange rates | **0.1984** | 0.2012 | 0.1990 | 0.2004 | 0.196 |
| ETTh1 | **0.3919** | 0.3942 | 0.3941 | 0.3945 | 0.433 |
| Weather | **0.2021** | 0.2031 | 0.2040 | 0.2026 | 0.288 |
| Solar | **0.2470** | 0.2500 | 0.2541 | 0.2514 | 0.268 |
| Electricity | 0.2409 | 0.2412 | **0.2401** | 0.2413 | 0.280 |
| Traffic | 0.2590 | 0.2605 | **0.2579** | 0.2586 | 0.294 |
| M4 Monthly | 0.961 | **0.957** | 0.961 | 0.962 | 1.260 |

No library beats the last value on exchange rates.

- **Linear leaves** hardly matter here. They lower the MAE by 0.4% with the L1 loss and 0.2% with L2, both within the noise, unlike on
  [day-ahead prices](benchmark.md).
- **LightGBM's `linear_tree`**, tried with the L2 loss and one row per step, is the best of all on influenza but
  fails on solar, where a few extreme forecasts raise the MAE to 1.28, against 0.28 for the others.
- **More bins** make no difference: with 254 or 255, the MAE with the L1 loss changes by 0.1% or less on average over five of the
  datasets, for every library.

## Dropout of trees

[`drop_rate`](leaves.md#shape-and-randomness-of-trees) is off in everything above. Here hBoost, with linear leaves and
the L2 loss, is trained with and without it in both layouts. The change in test error against no dropout, as a geometric
mean over 20 cases, ten datasets in two layouts, and with `max_drop=50`:

| `drop_rate` | MAE | MSE | Cases with a lower MAE |
|---|---|---|---|
| 0.01 | -0.7% | -1.3% | 15 |
| 0.02 | -1.2% | -1.4% | 16 |
| 0.1 | -0.2% | -0.6% | 11 |
| picked on the validation period | -1.3% | -1.9% | 14; 3 pick no dropout and 3 are higher |

- **A small gain on average**, from one seed and without intervals. Picked on the validation period, the MAE is up to 4.5%
  lower on traffic, influenza and electricity prices, and changes little on exchange rates, ETTh1, groceries and M4.
- **It can hurt.** With a `drop_rate` of 0.1, electricity with one row per window has a 10% higher MAE.
- **It costs training time.** Trials with both tree sizes until early stopping took 1.4 times as long at 0.01, 2.1 times at
  0.02 and 14 times at 0.1, as medians. These times are rough, as other runs shared the machine. The median number of
  rounds rose from 79 to 104, 139 and 633, and 8 of the 20 runs at 0.1 were still improving near the limit of 1000.

These runs are of the code of hBoost 0.5.0. `bash benchmarks/dropout.sh 4` repeats them and those on
[day-ahead prices](benchmark.md#dropout-of-trees), and `python benchmarks/dropout_summarize.py` prints the tables.

## Training speed

Seconds for 50 rounds of up to 32 leaves with the L2 loss, on 4 cores of an Intel Xeon at 2.1 GHz. Each is the better of two runs,
taken in turn on an idle machine. Building the table that the other libraries need is not counted.

| Dataset | hBoost `step` | LightGBM | XGBoost | CatBoost | hBoost `trajectory` | LightGBM, one model per step | XGBoost `multi_output_tree` | CatBoost `MultiRMSE` |
|---|---|---|---|---|---|---|---|---|
| Grocery sales | 0.12 | **0.05** | 0.07 | 0.06 | **0.09** | 0.15 | 0.17 | **0.09** |
| Influenza | 0.52 | 0.42 | **0.41** | 0.53 | **0.24** | 1.78 | 1.64 | 0.72 |
| Electricity prices | **2.8** | 9.5 | 7.1 | 6.6 | **1.4** | 21.6 | 24.3 | 12.3 |
| Exchange rates | **3.4** | 4.2 | 4.7 | 6.7 | **0.9** | 15.3 | 18.9 | 9.4 |
| ETTh1 | **4.4** | 7.9 | 8.5 | 10.5 | **1.3** | 25.3 | 36.4 | 15.3 |
| Weather | **3.7** | 6.8 | 10.1 | 9.9 | **1.3** | 22.3 | 34.2 | 13.8 |
| Solar | **3.8** | 5.6 | 9.7 | 9.7 | **1.1** | 18.5 | 32.6 | 13.3 |
| Electricity | **4.5** | 8.2 | 11.4 | 10.5 | **1.4** | 26.2 | 42.2 | 15.3 |
| Traffic | **4.9** | 8.2 | 8.6 | 10.2 | **1.4** | 25.8 | 39.9 | 16.2 |
| M4 Monthly | 3.5 | **1.6** | 1.8 | 2.7 | **1.0** | 3.6 | 2.4 | 1.7 |
| Average, relative to hBoost | **1.00** | 1.26 | 1.49 | 1.64 | **1.00** | 10.8 | 13.5 | 6.2 |

- With one row per window hBoost is the fastest on every dataset, or ties on the smallest.
- With one row per step it is the fastest on the seven datasets with long lookbacks and many rows. It is slower than all
  three on M4, with 900,000 rows but few inputs, and on groceries, and slower than LightGBM and XGBoost on influenza.
- Constant leaves take 25 to 29% less time than linear ones.

The libraries need different numbers of rounds. Training both sizes until early stopping, as the accuracy runs do, takes the
others 1.3 to 5.5 times as long as hBoost with one row per step, and 5.9 to 11.8 times with one row per window. These
times are rough, as four runs shared the machine with a thread each.

## Running it

```bash
uv pip install --group bench
bash benchmarks/public_download.sh
bash benchmarks/public.sh speed 2 50
bash benchmarks/public.sh accuracy 4
python benchmarks/public_summarize.py
```

The download is about 450 MB. On 4 cores the speed runs took half an hour and the accuracy runs a little over two hours.
`benchmarks/public.py` runs a single case, such as `accuracy --data m4 --model hboost --layout long --objective l1`, with
`--bins` for the check above. The results here are of the code of hBoost 0.3.0, shortly before its release, LightGBM 4.7.0, XGBoost
3.5.0 and CatBoost 1.2.10.
