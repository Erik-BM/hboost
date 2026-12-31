# Leaves and constraints

## Lines instead of constants

By default (`linear_leaves=True`), every leaf gets a slope in one past or future input: the one, among
those the leaf was split on, that fits best. The line ends where the leaf's training data does, unless
`extrapolate` is on as well. `linear_leaves=False` keeps leaves constant.

### Rare spikes in an input

With `objective="l1"` a slope follows the ordinary rows and hardly notices a few spikes, yet the line reaches as far as the
largest of them. An input that spikes again can then send the forecast far beyond every target seen, above all when a
`transform` such as a logarithm is undone afterwards. `line_trim=0.01` keeps every line flat for the outermost 1% of its
leaf's rows on either side, and fits the slope as if those rows were no further out. It is off by default.

The number of rows is rounded down, so 0.01 changes nothing in leaves with fewer than 100. A row is one step of a window
with `strategy="step"`, but a whole window with the other strategies. Those have fewer rows, and may need a larger value.
It must be below 0.5. The [example](examples.md#rare-spikes) compares forecasts with and without it.

## Beyond the training range

With `extrapolate=True`, a leaf that reaches the outermost bin of an input it was split on follows a
straight line there instead of a constant. The line ends at twice the distance from the bin's edge
that the training rows covered, so extreme inputs cannot send the forecast to infinity.
With `line_trim`, the rows it leaves out do not count for that distance.

## Monotonic constraints

`monotone_future={0: 1, 1: -1}` makes every forecast rise, or at least not fall, with the first future
input and never rise with the second, for instance a price with the load and the wind forecast of its
hour. `monotone` does the same for inputs in `X`, for all lags of a feature. The constraints hold
exactly for every step and quantile, also outside the training range, with every strategy and with
linear leaves. Two limits:

- They rule out the rolling `"std"` and `"diff"` of a constrained feature, and a baseline that rises
  with a feature that must lower the forecast.
- They fit `strategy="step"` best. One leaf of a `trajectory` settles all hours at once, so a
  constraint also holds back hours that the input does not affect, which costs accuracy.

## Shape and randomness of trees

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
| `drop_rate`, `max_drop` | Dropout of trees (DART): each round is fitted without a random share of the earlier ones. See below. |

On the price benchmark none of the settings that are off by default clearly helps: over five markets they change the
error in the tuning year by -1.3 to +1.4% on average, about as much as another random seed does. Try them when a
model overfits.

With `drop_rate`, every earlier round is left out with this chance while the trees of a new round are fitted, at
most `max_drop` of them at once (50 by default, 0 for no limit). If `k` were left out, the new trees are scaled by
`1 / (k + learning_rate)` and those `k` rounds by `k / (k + learning_rate)`, so that together they do not overshoot. Forecasts use all trees.
Rounds get slower, as the trees that are left out are evaluated twice, and a `budget` can be exceeded by more. It does
not work with `neighbors`, `nonnegative_gaps` or `early_stopping_per_output`.

On [ten public datasets](public_benchmark.md#dropout-of-trees), a rate picked on validation data lowers the error by
1 to 2% on average; on [day-ahead prices](benchmark.md#dropout-of-trees) there is no clear gain. Try small rates, such
as 0.01 and 0.02.

`colsample_gain=0.2` is there for speed. With `strategy="step"` on the price benchmark, where trees choose among some 500
inputs, a round takes about half as long. Tuned as in the benchmark, the mean absolute error of the test year changes by
+0.1% and the root mean squared error by -0.5%, with standard errors of 0.3 and 0.2 over ten seeds. It leaves out inputs from those that
`colsample` drew, so it saves little next to a small `colsample`: `colsample=0.3` alone is as fast. Which of the two
forecasts better differed between the tuning year and the test year.
