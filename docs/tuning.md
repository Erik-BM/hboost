# Training time and tuning

## Training for a given time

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

## Quantiles that are too narrow

A quantile model can overfit. Its band may cover about the right share of the training windows and much less of the
later ones, so compare the coverage on both.

With `strategy="trajectory"`, the default, a tree has one row per window. That leaves few rows for the many values in
each leaf, so settings that suit one model per step and quantile can be too strong for all quantiles in one model.

Remedies: `early_stopping_rounds` stops on the pinball loss averaged over all quantiles, measured on the latest
`validation_fraction` of the windows, which are held out. Or lower the `learning_rate`, and try fewer `max_leaves` or
more `min_samples_leaf`.

`early_stopping_per_output=True` lets every quantile stop at its own best round, as quantiles can differ a lot in how
many rounds they can use. It does not always forecast better than one stop for all: each quantile has less to judge its
round by, so compare the two on windows kept aside.

The rounds that it found are in `best_rounds_`. To train on all windows with them, without holding any out, pass them
as `rounds_per_output`, of shape `(n_targets, n_quantiles)`:

```python
params = dict(objective="quantile", quantiles=[0.05, 0.5, 0.95], n_estimators=5000)
found = HBoost(**params, early_stopping_rounds=200, early_stopping_per_output=True).fit(X, y, X_future=X_future)
HBoost(**params, rounds_per_output=found.best_rounds_).fit(X, y, X_future=X_future)
```

Even then, coverage on later windows can stay below the nominal level, so measure it on windows kept aside:

```python
model = HBoost(objective="quantile", quantiles=[0.05, 0.5, 0.95], n_estimators=5000, early_stopping_rounds=200)
model.fit(X, y, X_future=X_future)
model.n_rounds_
```

Early stopping watches one number: the weighted mean loss over all quantiles, steps and targets of the evaluation
data, or a [metric of your choice](#stopping-on-a-metric). By default any improvement of it, however small, starts the
patience anew, and the best round is kept. With `tol`, a round only counts if it lowers the number by more than `tol`,
in the units of `evals_result_["eval"]`. That stops training sooner and gives a smaller model, which ends at the last
round that counted, so it can be a little worse than the best one.

The patience, `early_stopping_rounds`, needs to be long enough: the loss can stay flat for a while and then fall
again, and a patience of 50 can end training on such a plateau. Compare it with 200 on windows kept aside. If the loss
falls, 50 was too short. A smaller `learning_rate` needs more patience. If `n_rounds_` is near `n_estimators`,
training ran into the limit, so raise it.

## Stopping on a metric

`eval_metric` names what early stopping watches instead of the loss. Training still minimises the `objective`:

```python
model = HBoost(objective="huber", eval_metric="mae", early_stopping_rounds=100)
model.fit(X, y, X_future=X_future)
model.evals_result_["eval"]     # the mean absolute error after every round
model.evals_result_["train"]    # the Huber loss
```

| Model | Metrics |
|---|---|
| `HBoost` | `"mae"`, `"mse"`, `"rmse"`, `"mape"`, `"smape"`, `"wape"` |
| `HBoost` with quantiles | `"pinball"`, [`"crps"`](quantiles.md#crps) |
| `HBoostClassifier` | `"log_loss"`, `"brier"`, `"error_rate"` |
| `HBoostExceedance` | `"log_loss"`, `"brier"` |

The metric is measured on the forecasts that `predict` gives for the evaluation data, in the units of the target, with
quantiles and ordered targets sorted. It skips missing targets, and `sample_weight` gives its only weights: neither
`class_weight` nor `balance_targets` counts. One thing it leaves out is `calibrate`, which shifts the forecasts once
training is over. Without early stopping or an `eval_set`, it does nothing.

With `early_stopping_per_output=True`, every quantile and target stops on its own part of the metric, judged before
sorting. Where sorting changes nothing, the parts add up to the metric.

`eval_metric` does not go with `transform`, `strategy="recursive"` or [`objective="bid"`](bids.md), and
`"lost_revenue"` is only a metric for `tune`. `Thief` judges every level by its own data, which
with `normalize` is on the common scale.

## Tuning the parameters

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

**Score.** `scoring` is what to minimise, by default the `eval_metric` of the model, or else the loss that it trains
with. With an `eval_metric`, models that differ in `objective`, `huber_delta` or `balance_targets` can be compared
without `scoring`. It takes the name of a metric:

| Model | Metrics |
|---|---|
| `HBoost` | `"mae"`, `"mse"`, `"rmse"`, `"mape"`, `"smape"`, `"wape"`, `"lost_revenue"` |
| `HBoost` with quantiles | `"pinball"`, `"crps"`, `"lost_revenue"` |
| `HBoost` with `objective="bid"` | `"lost_revenue"` |
| `HBoostClassifier` | `"log_loss"`, `"brier"`, `"error_rate"` |
| `HBoostExceedance` | `"log_loss"`, `"brier"` |

or a function of the true targets and what `predict` returns for them. Given several, `tune` minimises the first and
reports the others in `trials_`. It needs one to compare `strategy="recursive"` with others, as its own loss is that of the next step:

```python
def cost(y, forecast):                      # Too low costs three times as much as too high.
    return np.where(y > forecast, 3 * (y - forecast), forecast - y).mean()

tune(model, X, y, n_trials=50, scoring=[cost, "mae"])
```

The metrics skip missing targets and use `sample_weight`; a function of your own has to do so itself.

`"lost_revenue"` is the share of an oracle's revenue that forecasts miss if they are [bid](bids.md#how-much-they-earn); every
quantile counts as a bid of its own.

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
best run reaches the limit. The patience is the `early_stopping_rounds` of `model`, or 50 without one, and grows in
the same way. With `early_stopping_per_output=True`, every quantile and target stops on its own in every split, the
score is the loss with each at its own best round, and `best_params_` holds their mean rounds as
`rounds_per_output`. The splits that end training also give the score, which makes the best score
a little too good, so keep the latest windows aside to measure how good the model is. With a budget in seconds the result
depends on the speed of the machine, and training the best model comes on top.

**Staged search.** With many windows, most trials can run on a few of them:

```python
result = tune(HBoost(strategy="step"), X, y, X_future=X_future, n_trials=50, screen=0.1, finalists=10)
```

All 50 trials run on about a tenth of the training and test windows of every split, then the best 10 of them on all.
Only those 10 can win, and the rounds of the best model come from their runs. `screen` is at most 0.2. Windows are
taken every `k` steps, with `k` at least `1 / screen` and sharing no factor with 168, so that hours and weekdays stay
mixed (11 for `screen=0.1`); of a table, random rows. While screening, `min_samples_leaf`, `min_leaf_weight`,
`lambda_l1`, `lambda_l2`, `min_split_gain` and a `subsample_block` of your own shrink with the data; `trials_` holds
the values as you would use them.

In `trials_`, `share` tells the two stages apart, and a score of one stage is not comparable with one of the other.
`n_trials` counts the screened trials, so there are up to `finalists` runs more. With a `budget`, screening gets half
of it, and its first trial and the first finalist always finish. Time that the finalists leave over is not spent, so
raise `finalists` if the search ends early.

Screening can rank parameters differently from a full run, so the result may be worse than that of a full search. It
saves the most time where training takes most of it, and little on small data. With
`early_stopping_per_output=True`, every target needs data in the thinned test windows too.

**Reuse.** Before the first tree, `fit` prepares the data: it encodes, scales and bins it, and on a GPU copies it
there. With `reuse=True`, `tune` does that once per split and keeps it for later runs:

```python
result = tune(HBoost(device="cuda"), X, y, X_future=X_future, n_trials=50, reuse=True)
```

It is off by default. Runs share a preparation if they differ only in parameters that cannot change it: the number of
rounds, the learning rate, the size of trees, penalties, sampling and the like. Any other parameter in `space`, such as
`max_bins` or `normalize`, prepares again whenever its value changes, as every split keeps its latest preparation only.
The search gives the same result with and without, unless a `budget` ends it at another point.

Preparation is a small part of a long fit, so reuse pays off most for short fits on a GPU. On a CPU it hardly saves
anything. On an NVIDIA Tesla T4 with 1 million rows, 40 inputs, 5 quantiles and 200 rounds, it saved about 1.3 s of
11.5 s per reused fit and took about 490 MB of GPU memory for one split. Memory grows with the number of splits, on the
machine and on the GPU. All of it is freed before the best model trains.

`tune` does not take a `Thief` or an `Ensembler`; tune their `HBoost` and pass it on.
