# Strategies

--8<-- "README.md:strategy"

## Dependence between steps

- **One-way:** `strategy="causal"` starts the forecast of step `t+1` from that of step `t` and boosts
  the remaining error, so corrections add up along the horizon.
- **Two-way:** `strategy="step", neighbors=(n, m)` lets step `t` split on the forecasts of steps
  `t-n` to `t+m` from the previous boosting round. Every step reads forecasts that already exist, so
  nothing is circular. `neighbors=(n, 0)` only looks back. This suits horizons that are settled
  together, such as the 24 prices of a day-ahead auction. Training takes several times as long: a
  forecast that was fitted to a window knows too much about its other steps, so every round grows five
  more trees, each without a fifth of the windows, whose forecasts the neighbours read instead.

## Recursive forecasts

`strategy="recursive"` trains one model of the next step. To forecast a horizon, it takes its own forecasts for the past, one
after the other, as ARIMA models do:

```python
model = HBoost(strategy="recursive", normalize="mean")
model.fit(w.X, w.y, X_future=w.X_future)
model.predict(w.X, X_future=w.X_future)   # (N, 24, 1), like every other strategy
```

- **The past of the targets has to be in `X`,** in a feature of its own for each. `target_features` says which, by default the
  first ones.
- **Other features of `X` are missing after the start of the forecast,** in training as well, so that the model learns to do
  without. Pass what is known ahead in `X_future`, where each step sees its own value. To have another feature forecast along
  the way, make it a target too.
- **Every target counts once,** also if windows overlap. With `make_windows(..., stride=1)` training is therefore about as
  fast as with `"trajectory"`. Windows that do not overlap, or that you put together from several series, train on all of their steps.
  With `normalize`, each of these steps needs memory for a lookback window of its own, so pass fewer windows if the horizon is long.
- **`normalize`** puts the past on a new scale for every step, forecasts included.
- **Losses and early stopping** are those of the next step, not of the horizon, and cannot be compared with those of other strategies.
- **Forecasting** runs the model once per step, which takes longer than with the other strategies.
- **Constraints** in `monotone` and `monotone_future` need `monotone={0: 1}` for the past of the targets, or they would only hold for
  the first step.

It does not work for quantiles, since those of one step do not tell how errors add up over the next ones, nor for classes, tables,
`Thief` and `Ensembler`.

### How it compares

Mean squared error for two weeks of hourly values, 336 steps, on two public datasets. It is relative to CatBoost trained on the next step
and used recursively, so lower is better:

| | ETTh1, day 1 | ETTh1, days 8 to 14 | Electricity, day 1 | Electricity, days 8 to 14 |
|---|---|---|---|---|
| hBoost `"recursive"` | **-8%** | **-9%** | **-6%** | -4% |
| hBoost `"trajectory"` | +1% | -6% | +2% | -14% |
| hBoost `"step"` | +6% | -7% | +4% | **-16%** |
| CatBoost, one row per step | +7% | -6% | +12% | -15% |

The first day favours recursion on both. In the second week the lookback of 168 hours holds nothing but forecasts. On Electricity the
strategies that forecast the whole horizon are then far ahead, while on ETTh1 they are not. ETTh1 is the average of three seeds and has a
short test period, so differences of a few percent there are within the noise. `benchmarks/recursive.py` has the setup.
