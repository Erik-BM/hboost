# Forecasting classes

`HBoostClassifier` forecasts a label for every step. It takes the parameters of `HBoost`, except those that need a
numeric target, and adds `predict_proba`:

```python
from hboost import HBoostClassifier

move = np.sign(np.round(np.diff(load, prepend=load[0])))     # -1, 0 or 1
w = make_windows(np.column_stack([load, move]), 168, 24, stride=24, targets=[1], future=temperature[:, None])
model = HBoostClassifier(objective="opposite_penalty", mu=3, strategy="step", seasonal_lags=[24, 168])
model.fit(w.X[:-30], w.y[:-30], X_future=w.X_future[:-30])
model.predict(w.X[-30:], X_future=w.X_future[-30:])          # (30, 24, 1) labels
model.predict_proba(w.X[-30:], X_future=w.X_future[-30:])    # (30, 24, 1, 3), in the order of model.classes_
```

| `objective` | Loss, with `p` the probability of the true class |
|---|---|
| `"log_loss"` | `-ln p`, for two or more classes |
| `"focal"` | `-(1 - p)^gamma ln p`, which cares less about windows that are already right |
| `"opposite_penalty"` | `-ln p + mu * p_opposite` for the labels -1, 0 and 1. The last term only counts when the truth is -1 or 1 |
| `"wrong_side"` | `-ln p - mu * ln(1 - p_opposite)` for the same labels, which keeps rising as the forecast gets surer of the wrong direction |

With `"opposite_penalty"`, calling a rise a fall costs up to `mu` more than calling it flat; with `"wrong_side"` there is no
limit. The probabilities then lean towards 0 on
purpose, so do not read them as frequencies. `class_weight` takes weights per label or `"balanced"`, and `boost_from`
says whether training starts from the shares of the classes, the most common or the least common one. `Thief` and
`Ensembler` add up forecasts and do not take classes.

`classes=[...]` names all labels when the training data may lack some, as with rare events. The missing ones get a
small probability instead of no column. Training also works when only one label occurs.

On the five markets of the price benchmark, with the move against the same hour of the day before as the label (a third of the
training hours count as flat), scored on the tuning year and averaged over the markets:

| `objective` | Accuracy | Hours called up or down | Called in the wrong direction |
|---|---|---|---|
| `"log_loss"` | 66.1% | 63.7% | 4.3% |
| `"focal"` | 65.1% | 60.9% | 4.2% |
| `"opposite_penalty"`, `mu=1` | 66.6% | 61.2% | 3.6% |
| `"opposite_penalty"`, `mu=3` | 66.3% | 56.0% | 2.9% |
| `"opposite_penalty"`, `mu=10` | 62.7% | 43.9% | 1.4% |

The last two columns are shares of all hours. `mu=3` removes a third of the wrong directions at no cost in accuracy;
`mu=10` removes two thirds, mostly by answering 0 more often.

## Passing a threshold

`HBoostExceedance` forecasts how likely the target is to pass each of several thresholds. `y` holds numbers:

```python
from hboost import HBoostExceedance

model = HBoostExceedance([-100, -50, 50, 100], strategy="step", seasonal_lags=[24, 168])
model.fit(w.X[:-30], w.y[:-30], X_future=w.X_future[:-30])
p = model.predict(w.X[-30:], X_future=w.X_future[-30:])       # (30, 24, 1, 4): P(y <= -100) ... P(y >= 100)
p[..., 1] + p[..., 2]                                         # P(|y| >= 50)
model.predict(w.X[-30:], X_future=w.X_future[-30:], conditional=True)    # P(y >= 50 | y > 0) and so on
```

One model learns all intervals between the thresholds, so a threshold further from zero is never more likely to be passed
than a nearer one on the same side. It takes the parameters of `HBoostClassifier` except those about classes and their loss.
