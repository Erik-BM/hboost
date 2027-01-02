# Quantiles and calibration

`objective="quantile", quantiles=[0.1, 0.5, 0.9]` forecasts each of these quantiles, sorted so that they never cross.
`predict` returns them in a last axis.

## Ranges that are too narrow

A quantile model can fit its training data closely while its ranges are far too narrow on new data: more
rounds make the training days look ever better. Small trees, `strategy="step"`, `linear_leaves=False` and
early stopping help, but early stopping picks the rounds by the loss, not by how often the targets fall in the range.
Check that on data the model has not seen.

## CRPS

`"crps"` scores all quantiles together: twice the sum of their pinball losses, each weighted by the share of the levels
that its quantile stands for. With the levels sorted, that share reaches up to halfway to the neighbouring levels, and
to 0 and 1 at the ends. For 0.05, 0.25, 0.5, 0.75 and 0.95 the weights are 0.15, 0.225, 0.25, 0.225 and 0.15; a single
quantile has weight 1. It is in the units of the target.

It is a metric for [`tune`](tuning.md#tuning-the-parameters), as in `scoring="crps"`, and for early stopping, as in
`HBoost(..., eval_metric="crps")`. The default loss is the plain average of the pinball losses, so `"pinball"` picks
about the same round as the default: they differ where quantiles cross, which the metric sorts, and with several
balanced targets, which the metric counts by their size. `"crps"` differs from both by its weights where the levels are
unevenly spaced.

## Calibrating in `fit`

`fit(..., calibrate=90)` holds out the latest 90 windows from training and shifts every quantile of a target by
what its errors on them say it was off by. `predict` applies the shift from then on, and `save` keeps it. With
early stopping, its windows come before those.

The number counts windows, the rows of `X`, not steps, and `True` is refused. Day-ahead windows of hourly data,
with `stride=24`, make 90 of them 90 days, or 2,160 targets. With `stride=1` they are 90 starting times, less than
four days apart, so take far more. Windows that overlap the held-out ones are not trained on either. For a table
they are rows, so 90 days of hourly data are `calibrate=2160`.

Start with 90 day-ahead windows, and take no fewer than about 30. Compare the coverage on windows kept aside with and
without it: the latest windows are lost to training and say how wrong the model was then, so calibrating can hurt where
levels move. If you refit often and keep the forecasts of windows that the model had not seen, use
[rolling calibration](#rolling-calibration) instead, which holds nothing out of training.

```python
model.fit(X, y, X_future=X_future, calibrate=90)
```

`HBoostClassifier` and `HBoostExceedance` take it too: their probabilities are rescaled until the mean
probability of each class on the held-out windows is its share there. That follows classes that have become
more or less frequent, and undoes what `class_weight` does to the probabilities. It does not correct
probabilities that are too sure in both directions. `Thief` and `Ensembler` do not take `calibrate`.

The correction is the same for every step and stays as it is until the next `fit`. The model has not learnt
from the held-out windows, so choose no more of them than the shares need.

## Rolling calibration

[`calibrate`](api.md) shifts each quantile by what its errors on the latest windows say it was off by. The
`window` windows before one decide its correction, 90 days with one window a day and `window=90`, so it follows
when the errors change:

```python
# Forecasts and targets of consecutive days that the model did not train on, oldest first.
calibrated = calibrate(model.predict(X, X_future=X_future), y, model.quantiles, window=90)
```

To forecast tomorrow, append its forecast and a row of NaN to `y`, and take the last row of the result. With
overlapping windows, set `delay`, so that no window is corrected by targets that are not known yet.

It works on the forecasts of any model. It corrects how often targets fall below a quantile on average, not
for every kind of day. A script is in [the examples](examples.md#quantiles).
