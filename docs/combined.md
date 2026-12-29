# Combined models

## Temporal hierarchy (THieF)

`Thief` forecasts a day from the top down: its mean, then how each block of hours differs from that
mean, then how each hour differs from its block. The sum is averaged with a model that forecasts the
hours directly.

```python
from hboost import HBoost, Thief

model = Thief(
    HBoost(strategy="step", seasonal_lags=[24, 168], objective="l1"),
    blocks=[8 <= hour < 20 for hour in range(24)],   # peak and off-peak
)
model.fit(w.X[:-30], w.y[:-30], X_future=w.X_future[:-30])
```

`blocks` takes any labels, `period` any number of steps, `direct` the weight of the direct model, and
`levels` parameters for single levels. Every window must start at the beginning of a period.
Quantiles, baselines, monotonic constraints, `strategy="recursive"` and a `target_order` do not carry over from the levels to
their sum, so `Thief` refuses them.

With `early_stopping_rounds` and no `eval_set`, `Thief` holds out the latest windows once, as `HBoost` does: all levels train
on the same windows and stop on the same later ones. So `validation_fraction` belongs on the model and not in `levels`.

## Everything at once

`Ensembler` combines the settings that lowered the error in the price benchmark: linear leaves, two `Thief` models,
one normalised by the mean and one by the median, and an extra input, the combination of the known series that
follows the target best in a linear fit, such as load minus a share of the wind.

```python
from hboost import HBoost, Ensembler

model = Ensembler(
    HBoost(strategy="step", seasonal_lags=[24, 168], early_stopping_rounds=30, normalize_future={0: 1}),
    blocks=[8 <= hour < 20 for hour in range(24)],
)
model.fit(w.X[:-30], w.y[:-30], X_future=w.X_future[:-30])
final = Ensembler(model.model, model.blocks, rounds=model.rounds_)   # to train again on all windows
```

Each `Thief` gives two forecasts, that of its cascade and that of its direct model. `combine` is the function that turns
these four into one; the default is the average. It gets an array of shape `(4, N, T_out, K)`:

```python
model.combine = lambda f: np.median(f, axis=0)                                  # one bad forecast does no harm
model.combine = lambda f: np.average(f, axis=0, weights=[0.1, 0.1, 0.4, 0.4])   # trust the median scaling more
```

The order is cascade and direct model normalised by the mean, then both normalised by the median. The function only acts in
`predict`, so it can change without training again, and `Ensembler(..., combine=...)` sets it from the start.
`Ensembler.load` needs it again.

`normalize_future` names the known series and their own past; the combination needs at least two. It trains eight
models, so it takes about ten times as long as one `HBoost`. The limits of `Thief` and `normalize` apply.
