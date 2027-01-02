# Preparing the data

## Missing values

NaN counts as missing in `X`, `X_future` and `y`, and so do infinite values and the number -99999. `missing=-1` names
another number and `missing=None` none at all. Every split learns which side missing inputs go to, and missing
targets are ignored.

## Weights

`sample_weight` is laid out like `y`, with one weight per window, step and target. A weight of 0 is the same as a missing
target. An array of shape `(N,)` holds one weight per window, which counts for all of its targets. The weights of an
`eval_set` work the same way.

## Targets of different size

Targets share the splits of a tree, so one in large units would decide them, above all with the L2 loss.
With several targets, every one is therefore divided by its typical distance from the forecast that training starts
from; `balance_targets=False` turns that off. All then count the same, whatever their units, and forecasts come back
in the original ones. The reported losses, and `huber_delta`, are then those of a target of average size. `Thief` and
`Ensembler` balance the targets of every level.
MAPE and [bids](bids.md) need no balance and refuse `balance_targets=True`.

## Targets in order

Some targets cannot cross, such as the lowest, mean and highest price of an hour. `target_order="ascending"` says that
every target is at least as large as the one before it, `"descending"` that it is at most as large:

```python
HBoost(target_order="ascending").fit(X, y)                            # y[..., 0] <= y[..., 1] <= y[..., 2]
HBoost(target_order="ascending", nonnegative_gaps=True).fit(X, y)     # no crossing during training either
HBoost(target_order="ascending", chain_targets=False).fit(X, y)       # shared trees, sorted at the end
```

- Every round grows a tree per target. The first target is forecast on its own, the second starts from that
  forecast and boosts what is left, the third starts from the second, and so on. With `strategy="causal"` corrections
  also carry over to later steps. `chain_targets=False` lets the targets share their trees instead, as without an
  order.
- Forecasts come sorted, for quantiles at every level.
- `fit` sorts the targets of a step that are out of order and moves their weights along. The first target is then
  the smallest (or largest) one, whatever its column meant before. Missing targets keep their place.
- With `nonnegative_gaps=True` a target never drops below the one before it, or never rises above it if descending:
  after every tree, a gap that would turn negative is set to zero. The loss then sees the forecasts as they will be.
  With `normalize` it needs the same `target_features` entry for every target.

A chain costs accuracy where targets have little to learn from each other: shared trees see all of them at once, while
a chain also hands on the mistakes of earlier targets. On two sets of made-up data with four targets the error was 1%
and 6% higher, with or without `nonnegative_gaps`. Compare with `chain_targets=False` on your own data.
`Thief` and `Ensembler` add up forecasts of parts, which have no order, and refuse it.

## Transforming the target

Pass any function that rises with its input, and its inverse:

```python
slog = lambda x: np.sign(x) * np.log1p(np.abs(x))    # a logarithm that also takes negative prices
sexp = lambda x: np.sign(x) * np.expm1(np.abs(x))

HBoost(strategy="step", objective="l1", transform=(slog, sexp), baseline="last")
```

The function applies to the target and to its history in `X`, before `baseline` and `normalize`.
`target_features` says which features hold that history (default: the first ones); `[]` leaves `X` alone.
`fit` checks on the training targets that the function rises, has a finite value everywhere, and that the
inverse undoes it. `Thief` and `Ensembler` transform once, before they split the day.

The loss is that of the transformed target. With L1 and quantiles the forecast stays a median or
quantile of the original target. With L2 it is no longer the mean: a logarithm makes it lower. A JSON file cannot
hold functions, so pass them again: `HBoost.load(path, transform=(slog, sexp))`. Pickling needs named functions
instead of lambdas.

Try it on your own data first. An exponential inverse blows up small errors: on German prices, which can be
negative, the signed logarithm with normalising and the L2 loss forecast -1,212 euros per MWh for an hour that
cost -30. If rare spikes in an input are the cause, [`line_trim`](leaves.md#rare-spikes-in-an-input) can help.

## Normalising windows

When the level and spread of a series drift, put every window on a common scale:

```python
HBoost(strategy="step", normalize="median", normalize_future={0: 1})
```

Every past feature has its center in the window subtracted and is divided by its spread there, and the
forecast is turned back into the original units. Center and spread become inputs too. `"mean"` uses the
mean and standard deviation, `"median"` the median and interquartile range, which one spike does not move.
`normalize_future={0: 1}` puts the first future input on the scale of the second past feature, for
instance a load forecast on that of the load; others stay as they are. The loss is still measured in the
original units. `Thief` normalises once, before it splits the day.

It does not work with the Huber and MAPE losses or with `monotone` (`monotone_future` is fine), and overlapping
windows are no longer stored once, so many of them need more memory.

## Categorical inputs

Name the features that hold category codes, such as a weekday, a plant or a bidding zone:

```python
HBoost(strategy="step", categorical_future=[0], fourier_dim=8)                    # random Fourier features
HBoost(strategy="step", categorical={1: "onehot"}, categorical_future={0: "count"})
HBoost(strategy="step", categorical_future={0: lambda codes: table[codes.astype(int)]})
```

`categorical` is for `X` and `categorical_future` for `X_future`. The encodings:

- `"fourier"`, the default: `fourier_dim` random waves per feature. Each one puts the categories in another random
  order, so a single split can separate a group of them. Together they approximate a Gaussian kernel for which
  all categories are equally far apart. `seed` sets the draw.
- `"onehot"`: a column per category. `"ordinal"`: the rank of its code. `"count"`: its share of the training data.
- A function: it gets the sorted codes and returns one row of numbers for each, for instance learned embeddings.

Codes must be numbers between -2^24 and 2^24, about 16.8 million, as larger ones are not exact in single precision. A category
that training did not see counts as missing. Encoded features cannot be constrained, and `normalize` leaves them as they
are. Every column costs training time, so prefer a small `fourier_dim` to one-hot columns when there are many categories.

For the weekday in the price benchmark the encoding makes no real difference: on the tuning year, Fourier features
with 4, 8 and 16 waves and one-hot columns all came within 1.3% of the plain number, and another seed alone moved
the error by 0.6%. Expect more from features with many categories in no useful order.

## Choosing where training starts

The first tree starts from a constant, which `boost_from` chooses:

```python
HBoost(objective="l1", boost_from="zero")      # solar power at night, sales on closed days
HBoost(boost_from=100.0)                       # any number, in the units of the target
HBoostClassifier(boost_from="minority")
```

| `boost_from` | Start |
|---|---|
| `"auto"` | the best constant for the loss: the mean for L2, the median for L1, each quantile for itself |
| `"mean"`, `"median"` | that of the training targets, whatever the loss |
| `"mode"` | their most frequent value; the median if none repeats |
| `"zero"` or a number | the same everywhere |
| `"prior"` (classes, default) | the shares of the classes |
| `"majority"`, `"minority"` (classes) | almost certain of the most common class, or of the least common one |

Every target has its own constant, and so has every step unless `strategy="step"`. With L1, windows whose target
is zero can stay at exactly zero when training starts there, since no tree has to move them. With L2 they only
come close. A start far from most targets needs more rounds, so check `n_estimators` along with it.

With a `baseline` the constant is a deviation from that forecast. `normalize` moves every window by another amount, so it
only goes with `"auto"`, `"mean"` and `"median"`, which also holds for `Ensembler`. In a `Thief`, a number is the start of
the level of the forecast, and the differences between blocks and steps start from zero.

## Starting from another forecast

With `init_score`, training starts from a forecast of your own, and the trees learn what it lacks:

```python
model.fit(X, y, init_score=first)                 # laid out like y, in its units
model.predict(X_new, init_score=first_new)        # needed here too
```

For quantiles it has a last axis with one value per quantile. For classes that axis holds one score per class,
such as `np.log(probabilities)`. Use forecasts for windows that the first model was not trained on, or it looks better
than it is. An `eval_set` takes them as fifth entry: `(X, y, X_future, sample_weight, init_score)`.
