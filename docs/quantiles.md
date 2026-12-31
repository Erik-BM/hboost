# Quantiles and calibration

`objective="quantile", quantiles=[0.1, 0.5, 0.9]` forecasts each of these quantiles, sorted so that they never cross.
`predict` returns them in a last axis.

## Ranges that are too narrow

A quantile model can fit its training data closely while its ranges are far too narrow on new data: more
rounds make the training days look ever better. Small trees, `strategy="step"`, `linear_leaves=False` and
early stopping help, but early stopping picks the rounds by the loss, not by how often the targets fall in the range.
Check that on data the model has not seen.

## Calibrating in `fit`

`fit(..., calibrate=2000)` holds out the latest 2,000 windows from training and shifts every quantile of a
target by what its errors on them say it was off by. `predict` applies the shift from then on, and `save`
keeps it. With early stopping, its windows come before those.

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
forecasts of the 90 days before a day decide its correction, so it follows when the errors change:

```python
# Forecasts and targets of consecutive days that the model did not train on, oldest first.
calibrated = calibrate(model.predict(X, X_future=X_future), y, model.quantiles, window=90)
```

To forecast tomorrow, append its forecast and a row of NaN to `y`, and take the last row of the result. With
overlapping windows, set `delay`, so that no window is corrected by targets that are not known yet.

It works on the forecasts of any model. It corrects how often targets fall below a quantile on average, not
for every kind of day. A script is in [the examples](examples.md#quantiles).
