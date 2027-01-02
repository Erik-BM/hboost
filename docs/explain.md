# Explaining forecasts

`explain` splits every forecast into what the inputs contributed to it:

```python
e = model.explain(X, X_future=F)
e.base          # (N, T_out, K): the forecast before the model knows any input
e.values        # (N, T_out, K, inputs): what each input adds to that
e.inputs        # what the last axis stands for, such as {"kind": "past", "feature": 0}
e.importance()  # (T_out, K, inputs): the mean size of the contributions, for every step
```

`base` plus the contributions is the forecast. The contributions are the Shapley values of the trees: what the forecast
changes when the model gets to know an input, averaged over every order in which it could learn about them. An input that
the model does not know yet is averaged over the training windows, which count as much as they did in training.

The shapes above are those for one forecast per step and target. Quantiles and classes have an axis of their own before
the inputs, as in what `predict` and `predict_proba` return. For a plain `(N, F)` table with `(N,)` targets, `values` is
`(N, inputs)` and `importance()` has one number per input.

## By feature or by lag

- `by="feature"`, the default, has one contribution for every feature of `X`, then one for every feature of `X_future`. With
  `neighbors`, one more of the kind `"forecast"` holds the effect of the forecasts of nearby steps.
- `by="lag"` has one for every entry of `feature_importances()`, in the same order and with the same names, except for the
  forecast step. They add up to those by feature.

Lags next to each other often say the same. The credit then goes to those that the trees happened to split on, so the
sum over a feature is more reliable than a single lag. Results by lag can also take much memory: pass few windows at a time.

The forecast step is never an input, although the trees of `strategy="step"` can split on it. Every number is for a given step,
and `base` differs between steps.

With `strategy="recursive"`, the past of a later step holds the forecasts of the steps before it. What they add counts as the past
of the target, not as the inputs that those forecasts came from.

## An example: a normal day and a price spike

Two days of German day-ahead prices from the test year of the [benchmark](benchmark.md), forecast by `strategy="step"` with
the L1 loss. The inputs are the past week of prices, the day-ahead forecasts of load and of wind and solar for that week and
for the day itself, and the weekday. The spike day has the highest price of the test year, and the normal day is the
weekday closest to the median profile of that year. By feature, for every hour:

![Hourly forecasts of 23 March and 24 January 2017, split into what past prices, load, wind and solar, and the weekday added to the base](images/explain_features.svg)

The bars start at the base: what raises the forecast is above it, and what lowers it is below. The scales of the two days
differ. By lag, at the hour with the highest price of each day:

![Contributions by lag at 19:00 on the normal day and at 7:00 on the spike day](images/explain_lags.svg)

| Euros per MWh | Normal day, 19:00 | Spike day, 7:00 |
|---|---|---|
| Base | 35.2 | 34.6 |
| Past prices | +4.5 | +34.7 |
| Load | +2.6 | +4.7 |
| Wind and solar | +2.0 | +7.7 |
| Weekday | +0.2 | +0.7 |
| Forecast | 44.5 | 82.5 |
| Actual price | 42.8 | 163.5 |

- On the spike day the model mostly follows prices that were already high, above all those of the same hour on the days before.
  The forecast of little wind and sun for the hour itself adds 8.4.
- It reaches only half of the actual price. The contributions explain the forecast, not the spike: they cannot show what
  the model missed.

[`benchmarks/explained_days.py`](https://github.com/Erik-BM/hboost/blob/main/benchmarks/explained_days.py) trains the model,
picks the days and draws the figures.

## What adds up

| Setting | `base` plus the contributions is |
|---|---|
| By default | the forecast |
| `transform` | the transformed forecast. Apply the inverse to get the forecast. |
| `objective="bid"` | the logarithm of the [bid](bids.md). `np.exp` of it is the bid. |
| `HBoostClassifier`, `HBoostExceedance` | a score for every class. Their softmax is what `predict_proba` returns. |
| `nonnegative_gaps` | the forecast. What was cut off to keep the targets in order is the last input, of the kind `"gap"`. |

Three settings move a part of the forecast into `base`, where no input gets credit for it:

- With `normalize`, the trees only see how a window differs from its own past. If a series has moved to a higher level, that shows
  in `base`.
- A `baseline` is computed from the past of the target, and is all in `base`.
- So is an `init_score`.

Sorted quantiles and targets take their contributions along: each entry explains the number that `predict` returns there.

## What contributions do not say

They tell what the model used, not what drives the target. An input that only moves together with the real cause can get
the credit, and an input without credit may still matter if another one says the same.

`feature_importances()` answers yet another question: by how much splits on an input lowered the training loss, over all steps.

## Limits

`Thief` and `Ensembler` have no `explain`. Models saved by version 0.1.0 do not hold what it needs: they forecast as before,
but have to be trained again to be explained.
