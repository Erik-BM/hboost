# Quantiles

`objective="quantile", quantiles=[0.1, 0.5, 0.9]` forecasts each of these quantiles, sorted so that they never cross.
`predict` returns them in a last axis.

## Ranges that are too narrow

A quantile model can fit its training data closely while its ranges are far too narrow on new data: more
rounds make the training days look ever better. Small trees, `strategy="step"`, `linear_leaves=False` and
early stopping help, but early stopping picks the rounds by the loss, not by how often the targets fall in the range.
Check that on data the model has not seen.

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
