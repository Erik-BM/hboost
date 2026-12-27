# hBoost

<!-- --8<-- [start:intro] -->
Gradient boosting for forecasting, with a Rust core and a Python interface. The time axis is part
of the data model: a lookback window `(N, T_in, F)` goes in and a horizon `(N, T_out, K)` comes out.

```python
import numpy as np
from hboost import HBoost, make_windows

hours = np.arange(24 * 400)
temperature = 10 + 8 * np.sin(2 * np.pi * hours / 24) + np.random.normal(size=hours.size)
load = 50 - temperature + 5 * (hours % 24 > 7) + np.random.normal(size=hours.size)

w = make_windows(
    np.column_stack([load, temperature]),   # (T, F) history
    input_length=168, horizon=24, stride=24,
    targets=[0],                            # forecast the load
    future=temperature[:, None],            # known ahead of time, e.g. a weather forecast
)
model = HBoost(strategy="step", seasonal_lags=[24, 168], early_stopping_rounds=30)
model.fit(w.X[:-30], w.y[:-30], X_future=w.X_future[:-30])
forecast = model.predict(w.X[-30:], X_future=w.X_future[-30:])   # (30, 24, 1)
```
<!-- --8<-- [end:intro] -->

## Install

<!-- --8<-- [start:install] -->
Needs Python 3.10 or newer, and the [GitHub CLI](https://cli.github.com) signed in to an account that can see this
private repository.

```bash
gh release download --repo Erik-BM/hboost --dir hboost-dist
pip install numpy
pip install --no-index --find-links hboost-dist hboost
```

`--no-index` keeps pip from looking for `hboost` on PyPI, where it is not published. For a nightly build of `main`,
name its release, as in `gh release download nightly-20270131`. To build from source, install a Rust toolchain and run
`pip install .` in a clone of the repository.
<!-- --8<-- [end:install] -->

## How it uses the time axis

<!-- --8<-- [start:time] -->
- **Splits know about time.** A split reads a feature at a lag, a rolling statistic at a lag, a
  known future input, the forecast step, or the latest value at the same phase of a season.
- **One tree covers the horizon.** With `strategy="trajectory"` each leaf stores a whole
  `(T_out, K)` trajectory. Splits are searched on a small random projection of the gradients
  (`sketch_dim`), so the search does not get slower as the horizon grows. Leaf values use every
  output.
- **Overlapping windows are stored once.** `make_windows` returns views, and the model bins the
  underlying series instead of every copy of it.
- **Order is respected.** Early stopping holds out the latest windows and drops training windows
  whose targets overlap them. Row subsampling draws blocks of consecutive windows.
  `rolling_origin_splits` does the same for cross-validation.
- **Levels can move.** `baseline="last"`, `"mean"` or `("seasonal", s)` makes the trees learn the
  deviation from a simple forecast, since trees alone cannot extrapolate.
- **Targets can be transformed.** `transform=(function, inverse)` trains on any rising function of the
  target and turns the forecast back.
<!-- --8<-- [end:time] -->

## Choosing a strategy

<!-- --8<-- [start:strategy] -->
| | `"trajectory"` (default) | `"step"` | `"causal"` |
|---|---|---|---|
| Tree row | one window | one (window, step) pair | one window, with a tree per step |
| Leaf | `(T_out, K)` trajectory | `K` values | `K` values, added to this step and all later ones |
| Future inputs | any step can split the whole trajectory | each step sees its own value | each step sees values up to its own |
| Use it when | the horizon moves together, or training speed matters | known future inputs drive the target | a step must not depend on later ones |
<!-- --8<-- [end:strategy] -->

### Dependence between steps

<!-- --8<-- [start:steps] -->
- **One-way:** `strategy="causal"` starts the forecast of step `t+1` from that of step `t` and boosts
  the remaining error, so corrections add up along the horizon.
- **Two-way:** `strategy="step", neighbors=(n, m)` lets step `t` split on the forecasts of steps
  `t-n` to `t+m` from the previous boosting round. Every step reads forecasts that already exist, so
  nothing is circular. `neighbors=(n, 0)` only looks back. This suits horizons that are settled
  together, such as the 24 prices of a day-ahead auction. Training takes several times as long: a
  forecast that was fitted to a window knows too much about its other steps, so every round grows five
  more trees, each without a fifth of the windows, whose forecasts the neighbours read instead.
<!-- --8<-- [end:steps] -->

### Beyond the training range

<!-- --8<-- [start:extrapolate] -->
With `extrapolate=True`, a leaf that reaches the outermost bin of an input it was split on follows a
straight line there instead of a constant. The line ends at twice the distance from the bin's edge
that the training rows covered, so extreme inputs cannot send the forecast to infinity.
<!-- --8<-- [end:extrapolate] -->

### Lines instead of constants

<!-- --8<-- [start:lines] -->
By default (`linear_leaves=True`), every leaf gets a slope in one past or future input: the one, among
those the leaf was split on, that fits best. The line ends where the leaf's training data does, unless
`extrapolate` is on as well. `linear_leaves=False` keeps leaves constant.
<!-- --8<-- [end:lines] -->

### Monotonic constraints

<!-- --8<-- [start:monotone] -->
`monotone_future={0: 1, 1: -1}` makes every forecast rise, or at least not fall, with the first future
input and never rise with the second, for instance a price with the load and the wind forecast of its
hour. `monotone` does the same for inputs in `X`, for all lags of a feature. The constraints hold
exactly for every step and quantile, also outside the training range, with every strategy and with
linear leaves. Two limits:

- They rule out the rolling `"std"` and `"diff"` of a constrained feature, and a baseline that rises
  with a feature that must lower the forecast.
- They fit `strategy="step"` best. One leaf of a `trajectory` settles all hours at once, so a
  constraint also holds back hours that the input does not affect, which costs accuracy.
<!-- --8<-- [end:monotone] -->

### Shape and randomness of trees

<!-- --8<-- [start:trees] -->
| Parameter | What it does |
|---|---|
| `grow_policy="symmetric"` | One question per level for the whole tree, instead of always splitting the leaf that gains the most. Leaves that the question would make too small stay whole. |
| `max_leaves`, `max_depth` | Limits on the size. `max_leaves=0` leaves it to the depth. Symmetric trees only use `max_depth`, 6 by default. |
| `min_samples_leaf`, `min_leaf_weight` | Fewest rows in a leaf, and the least sum of their weights. |
| `lambda_l2`, `lambda_l1` | Pull leaf values towards zero. `lambda_l1` sets those of leaves with little to say to exactly zero. The slopes of linear leaves only feel `lambda_l2`. |
| `subsample`, `bagging_temperature` | Train every tree on some of the windows, or on all with random weights (1 is the Bayesian bootstrap). Both draw blocks of consecutive windows. |
| `colsample`, `colsample_split` | Draw some of the inputs for every tree, and again for every split or level. |
| `colsample_gain` | Trains faster on hundreds of lags: in nine of ten rounds, trees only look at this fraction of all inputs, mostly those that gained the most so far. See below. |
| `random_strength` | Adds noise when splits are compared, which fades as the model grows. |

On the price benchmark none of the settings that are off by default clearly helps: over five markets they change the
error in the tuning year by -1.3 to +1.4% on average, about as much as another random seed does. Try them when a
model overfits.

`colsample_gain=0.2` is there for speed. With `strategy="step"` on the price benchmark, where trees choose among some 500
inputs, a round takes about half as long. Tuned as in the benchmark, the mean absolute error of the test year changes by
+0.1% and the root mean squared error by -0.5%, with standard errors of 0.3 and 0.2 over ten seeds. It leaves out inputs from those that
`colsample` drew, so it saves little next to a small `colsample`: `colsample=0.3` alone is as fast. Which of the two
forecasts better differed between the tuning year and the test year.
<!-- --8<-- [end:trees] -->

### Temporal hierarchy (THieF)

<!-- --8<-- [start:thief] -->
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
Quantiles, baselines, monotonic constraints and a `target_order` do not carry over from the levels to
their sum, so `Thief` refuses them.
<!-- --8<-- [end:thief] -->

### Missing values

<!-- --8<-- [start:missing] -->
NaN counts as missing in `X`, `X_future` and `y`, and so do infinite values and the number -99999. `missing=-1` names
another number and `missing=None` none at all. Every split learns which side missing inputs go to, and missing
targets are ignored.
<!-- --8<-- [end:missing] -->

### Weights

<!-- --8<-- [start:weights] -->
`sample_weight` is laid out like `y`, with one weight per window, step and target. A weight of 0 is the same as a missing
target. An array of shape `(N,)` holds one weight per window, which counts for all of its targets. The weights of an
`eval_set` work the same way.
<!-- --8<-- [end:weights] -->

### Targets of different size

<!-- --8<-- [start:balance] -->
Targets share the splits of a tree, so one in large units would decide them, above all with the L2 loss.
With several targets, every one is therefore divided by its typical distance from the forecast that training starts
from; `balance_targets=False` turns that off. All then count the same, whatever their units, and forecasts come back
in the original ones. The reported losses, and `huber_delta`, are then those of a target of average size. `Thief` and
`Ensembler` balance the targets of every level.
MAPE needs no balance and refuses `balance_targets=True`.
<!-- --8<-- [end:balance] -->

### Targets in order

<!-- --8<-- [start:order] -->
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
<!-- --8<-- [end:order] -->

### Transforming the target

<!-- --8<-- [start:transform] -->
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
cost -30.
<!-- --8<-- [end:transform] -->

### Normalising windows

<!-- --8<-- [start:normalize] -->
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
<!-- --8<-- [end:normalize] -->

### Categorical inputs

<!-- --8<-- [start:categorical] -->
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

Codes must be numbers. A category that training did not see counts as missing. Encoded features cannot be
constrained, and `normalize` leaves them as they are. Every column costs training time, so prefer a small `fourier_dim` to
one-hot columns when there are many categories.

For the weekday in the price benchmark the encoding makes no real difference: on the tuning year, Fourier features
with 4, 8 and 16 waves and one-hot columns all came within 1.3% of the plain number, and another seed alone moved
the error by 0.6%. Expect more from features with many categories in no useful order.
<!-- --8<-- [end:categorical] -->

### Choosing where training starts

<!-- --8<-- [start:boost_from] -->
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
<!-- --8<-- [end:boost_from] -->

### Starting from another forecast

<!-- --8<-- [start:init] -->
With `init_score`, training starts from a forecast of your own, and the trees learn what it lacks:

```python
model.fit(X, y, init_score=first)                 # laid out like y, in its units
model.predict(X_new, init_score=first_new)        # needed here too
```

For quantiles it has a last axis with one value per quantile. For classes that axis holds one score per class,
such as `np.log(probabilities)`. Use forecasts for windows that the first model was not trained on, or it looks better
than it is. An `eval_set` takes them as fifth entry: `(X, y, X_future, sample_weight, init_score)`.
<!-- --8<-- [end:init] -->

### Everything at once

<!-- --8<-- [start:ensembler] -->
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
<!-- --8<-- [end:ensembler] -->

## Forecasting classes

<!-- --8<-- [start:classes] -->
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
<!-- --8<-- [end:classes] -->

### Passing a threshold

<!-- --8<-- [start:exceedance] -->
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
<!-- --8<-- [end:exceedance] -->

## Training for a given time

<!-- --8<-- [start:budget] -->
`budget` is the number of seconds that `fit` should take:

```python
model = HBoost(strategy="step").fit(X, y, X_future=X_future, budget=60)
model.budget_params_        # such as {'n_estimators': 1615, 'learning_rate': 0.0097, 'subsample': 1.0}
```

A short trial on your data, about 5% of the budget, tells how long a round takes. From that follow the number of rounds and
the learning rate, whose product stays what `n_estimators` and `learning_rate` make it. If that would take a
learning rate above 0.2, every tree gets fewer windows instead, down to a tenth. With early stopping, its patience grows
as the learning rate shrinks. All other parameters stay as they are, and training ends when the time is up.

It takes less time if early stopping ends it, or on small data, where it ends after 20 000 rounds. It takes more if preparing the
data and the first few rounds already exceed the budget. A long budget on small data gives many trees, which makes `predict` and
saved files slower and larger.

The model depends on how fast the machine is at that moment. To get the same one again, train without a budget:
`model.set_params(**model.budget_params_).fit(X, y, X_future=X_future)`.

The other models take a `budget` too; `Thief` and `Ensembler` divide it among their models. Do not
pass the `rounds_` of an `Ensembler` trained that way to a new one, since its models had learning rates of their own.
<!-- --8<-- [end:budget] -->

## Tuning the parameters

<!-- --8<-- [start:tune] -->
`tune` searches for the parameters that forecast best in cross-validation. Say how to search and for how long:

```python
from hboost import HBoost, tune

result = tune(
    HBoost(strategy="step"), X, y, X_future=X_future,
    method="tpe",         # or "random" or "grid"
    n_trials=50,          # at most 50 runs ...
    budget=600,           # ... or 600 seconds, whichever ends first; one of the two is enough
    scoring="mae",
)
result.best_params_       # such as {'learning_rate': 0.043, 'max_leaves': 18, ..., 'n_estimators': 412}
result.best_model_        # trained with them on all windows
result.trials_            # parameters and scores of every run, ready for pandas.DataFrame
```

It needs `pip install scikit-learn optuna`: scikit-learn for the default split and Optuna for `"tpe"`.

**Score.** `scoring` is what to minimise, by default the loss that the model trains with. It takes the name of a metric:

| Model | Metrics |
|---|---|
| `HBoost` | `"mae"`, `"mse"`, `"rmse"`, `"mape"`, `"smape"`, `"wape"` |
| `HBoost` with quantiles | `"pinball"` |
| `HBoostClassifier` | `"log_loss"`, `"brier"`, `"error_rate"` |
| `HBoostExceedance` | `"log_loss"`, `"brier"` |

or a function of the true targets and what `predict` returns for them. Given several, `tune` minimises the first and
reports the others in `trials_`:

```python
def cost(y, forecast):                      # Too low costs three times as much as too high.
    return np.where(y > forecast, 3 * (y - forecast), forecast - y).mean()

tune(model, X, y, n_trials=50, scoring=[cost, "mae"])
```

The metrics skip missing targets and use `sample_weight`; a function of your own has to do so itself.

**Split.** By default this is `TimeSeriesSplit` of scikit-learn with 5 splits, without the training windows whose
targets overlap the test windows. `cv` takes a number of splits, another splitter or pairs of training and test
indices, such as those of `rolling_origin_splits`. They are used as they are, so leave a gap yourself:

```python
from sklearn.model_selection import TimeSeriesSplit

tune(model, X, y, n_trials=50, cv=TimeSeriesSplit(3, gap=23, max_train_size=5000))
```

**Space.** `space` replaces the parameters to search. A list holds choices, and a tuple is a range:

```python
space = {
    "learning_rate": (0.01, 0.2, "log"),
    "max_leaves": (7, 63),                  # whole numbers, since both ends are
    "baseline": ["none", "last", ("seasonal", 24)],
}
```

The first run takes the parameters of `model` itself. Every run stops early, so the number of rounds needs no search:
`n_estimators` is the most it may take, and more in proportion if its learning rate is smaller. Raise it if the
best run reaches the limit. The splits that end training also give the score, which makes the best score
a little too good, so keep the latest windows aside to measure how good the model is. With a budget in seconds the result
depends on the speed of the machine, and training the best model comes on top.

`tune` does not take a `Thief` or an `Ensembler`; tune their `HBoost` and pass it on.
<!-- --8<-- [end:tune] -->

## Also supported

<!-- --8<-- [start:more] -->
L2, L1, Huber, MAPE and multi-quantile losses (`objective="quantile", quantiles=[0.1, 0.5, 0.9]`, sorted
so they never cross), missing inputs and targets, weights for every target, callbacks, `n_jobs` to limit the threads,
`save`/`load` as JSON, and pickling. `feature_importances_` has one number per input feature and
`feature_importances()` one per lag. MAPE divides by the size of the target, or by 1 for smaller ones, so
targets should be well above 1.

`X` can also be a plain `(N, F)` table with `(N,)` or `(N, K)` targets, for problems without a time axis.

Windows from several series can be concatenated. The model then cannot infer their time order, so
pass `eval_set` instead of relying on the automatic hold-out.
<!-- --8<-- [end:more] -->

## Benchmark: day-ahead electricity prices

<!-- --8<-- [start:benchmark] -->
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

`benchmarks/accuracy.sh` and `benchmarks/speed.sh` reproduce the runs, and
`benchmarks/summarize.py` prints the tables per market. `benchmarks/forecasts.sh` then saves the
hourly test-year forecasts, `benchmarks/spikes.py` prints the spike and low results,
`benchmarks/joint.sh` runs the multi-market test and `benchmarks/variants.sh` the setups above, `benchmarks/residual.sh` the residual-load cases,
`benchmarks/fourier.py` one case of the CatBoost and Fourier trials, and
`benchmarks/report.py` turns everything into a page of charts, `benchmarks/report.html`. There is no script for the classifier
losses, the spikes with constant leaves, the trials of the signed logarithm and of `combine`, and the
95% intervals.
<!-- --8<-- [end:benchmark] -->

## Development

```bash
cargo test --release -p hboost-core
maturin develop --release && pytest
pip install -r docs/requirements.txt && mkdocs serve
```

`crates/hboost-core` is plain Rust without Python dependencies, `crates/hboost-py` holds
the bindings, and `python/hboost` the user-facing API. `docs/` builds the
documentation for Read the Docs. Its pages take their text from this file, between the `--8<--` comments, and
the API reference from the docstrings.

To release, set the version in `Cargo.toml`, describe the changes in `CHANGELOG.md` and push a tag such as `v0.1.0`.
That makes a GitHub release. The Nightly workflow makes a prerelease of `main` after every day with new commits.

## License

[Apache-2.0](https://github.com/Erik-BM/hboost/blob/main/LICENSE)
