# Changelog

## Unreleased

New: `tol`, how much a round has to lower the loss or metric on the evaluation data for early stopping to count it. Training stops, and the model is cut, by the last round that did. The default, 0, changes nothing.

New: `eval_metric` chooses what early stopping watches on the evaluation data, such as `"mae"`, while training still minimises the `objective`. `evals_result_["eval"]` then holds the metric. `tune` ranks models by it unless `scoring` says otherwise, and can then compare different objectives. The default, None, changes nothing. [The documentation](https://hboost.readthedocs.io/en/latest/tuning/#stopping-on-a-metric) lists the metrics.

New: the metric `"crps"` for quantiles, for `tune(scoring="crps")` and `eval_metric="crps"`.

`fit(..., calibrate=True)` and `calibrate=False` now raise a `ValueError`. `True` was taken as 1 and held out a single window. Pass a number of windows, such as 90, and 0 to not calibrate.

Fits on a GPU load the code for it once per process and GPU instead of once per fit, and with `reuse` instead of once per split. The code and the connection to the GPU stay there until the process ends, which takes some GPU memory.

`hboost-cuda` comes with compiled code for Turing, Ampere, Ada and Hopper GPUs, so their drivers no longer compile it when a process first uses it. Newer GPUs still compile it then. The package is larger. This changes no forecasts or saved models.

Fits on a GPU judge the evaluation data there instead of on the CPU, except with `neighbors`, so that a round has less to wait for. This takes more GPU memory, for the evaluation windows on the first GPU. The loss or metric can differ from that of the CPU in the last bits, so where two rounds are almost equally good, early stopping can keep another one, and then forecasts differ from those of earlier versions.

New: `objective="bid"`, for offers that are paid what they ask. `y` is the highest price that would have been accepted, and `predict` returns the bid that earns the most on average, not a forecast of `y`. `bid_smoothing` sets how much the acceptance of a bid is smoothed in training. [The documentation](https://hboost.readthedocs.io/en/latest/bids/) says how to use it and where it falls short.

New: `revenue_share`, the share of an oracle's revenue that bids earn, and the metric `"lost_revenue"` in `tune`. Forecasts of other objectives and saved models are unchanged.

## 0.7.0

New: one model can train on several NVIDIA GPUs. `device="cuda:0,1"` or `"cuda:all"` splits the windows between them, so that training on many windows can be faster, and data that is too large for one GPU can fit. `"cuda:1"` chooses another GPU than the first. `"cuda"` is still the first one alone, and forecasts of `"cpu"` and `"cuda"` and saved models are unchanged. Forecasts from several GPUs can differ slightly from those from one. [The documentation](https://hboost.readthedocs.io/en/latest/gpu/#several-gpus) says more.

## 0.6.0

`sketch_dim` is now `"auto"` by default: trees of up to 8 outputs search their splits exactly, with up to 8 dimensions instead of 4, and larger trees use 4 as before. The outputs of a tree are the quantiles or classes of every target, and with `strategy="trajectory"` of every step. So forecasts change where that is 5 to 8, such as with 5 quantiles and one step, or 5 to 8 classes, and training these takes longer. Pass `sketch_dim=4` for the old forecasts. Others are the same as before, and saved models keep their number.

New: `tune(..., reuse=True)` prepares every split once and keeps the result, on a GPU too, for runs that differ only in parameters such as the learning rate or the size of trees. It saves the most where fits are short, and takes memory for every split. It is off by default, and the scores are the same with it.

New: `tune(..., screen=0.1, finalists=10)` runs all trials on a share of the windows, then the best of them on all, and only those can win. Every entry of `trials_` now says its `share`. Without `screen`, the search and its results are the same as before.

New: `rounds_per_output` gives every target and quantile its own number of rounds, such as the `best_rounds_` of a model with `early_stopping_per_output`, to train on all windows without early stopping. `tune` now takes `early_stopping_per_output` and returns the rounds in `best_params_`. Without these two, models and forecasts are unchanged.

New: `calibrate` corrects quantile forecasts by their errors on the latest windows, so that a range that should hold 80% of the targets does so on new data too.

New: `fit(..., calibrate=n)` holds out the latest `n` windows and corrects all later forecasts by what was seen there: the quantiles of a quantile model, or the class probabilities of `HBoostClassifier` and `HBoostExceedance`. Without it, models and forecasts are unchanged.

## 0.5.0

New: `drop_rate` and `max_drop`, dropout of trees (DART): every round is fitted without a random share of the earlier ones. It is off by default, which leaves models and forecasts as before, bit for bit.

New: `early_stopping_per_output=True` lets every target and quantile stop at its own best round; the classes of a target stop together. It does not work with `neighbors`, with a chain of targets or with `tune`. Forecasts without it are the same as before, and saved models still load.

## 0.4.0

Training on the CPU is faster, most of all for `strategy="step"` and `"causal"` with one target: with 100,000 windows and `"step"` about a quarter less time on an Apple M2 Pro, and with `"trajectory"` a few percent. Models and forecasts are the same as before, bit for bit. On an NVIDIA Tesla T4 with 100,000 windows, rounds take about a fifth less time with `"step"` and a few percent less with `"trajectory"` and `"causal"`, and quantile objectives gain from faster leaf fits.

New: `strategy="recursive"` trains one model of the next step, whose forecasts take the place of the past for the steps that follow. It trains on the GPU as well. [The documentation](https://hboost.readthedocs.io/en/latest/strategies/#recursive-forecasts) says when it does better than forecasting the whole horizon at once, and what it does not support. Models with other strategies are the same as before.

An unknown `strategy` now raises an error that names the known ones.

## 0.3.0

Training with `linear_leaves`, the default, is faster. With 100,000 windows and a horizon of 24 hours, `strategy="trajectory"` trains 1.8 times as fast on 4 cores, or 1.5 times with `objective="l1"`, and with a horizon of a week 2.4 times; `"step"` and `"causal"` gain about a tenth. Apart from the fixes below, models and forecasts are the same as before, bit for bit.

New: a build for NVIDIA GPUs under Linux, the package `hboost-cuda`. `pip install "hboost[cuda]"` installs it next to `hboost`. With it, `HBoost(device="cuda")` runs whole boosting rounds on the GPU, with every loss, strategy and parameter. With 100,000 windows, an NVIDIA Tesla T4 was 6 to 19 times as fast as 4 threads of an Intel Xeon at 2.0 GHz. Next to 4 cores of a newer Xeon at 2.1 GHz, it was 5 times as fast for `"trajectory"` and 9 times for `"step"`. [The documentation](https://hboost.readthedocs.io/en/latest/gpu/) says what it needs and when it pays off. The default stays `"cpu"`, which this does not change.

Fixes that change results:

- The trees of a round draw their random numbers independently of each other. They used to share most of them, so with `strategy="causal"` or several targets in a chain, neighbouring steps or targets got nearly the same sample of windows and inputs. Forecasts of these models change if they use `subsample`, `colsample` or another random parameter, or if a tree has more outputs than `sketch_dim`.
- `Thief` holds out windows for early stopping once for all levels. Each level used to do that by itself, without knowing how the windows overlap: with a horizon of several days, some levels trained on a window that overlaps the held-out ones, and with `normalize`, others dropped far more windows than needed. Forecasts change with `early_stopping_rounds` and no `eval_set`. `levels` no longer takes a `validation_fraction`; set it on the model.
- `neighbors` with more than 200,000 rows, one per window and step, finds the bins of the forecasts nearby from rows drawn at random. It used to take rows at regular distances, which could all be of the same few steps.
- `tune` without `scoring` scores the model that a trial keeps. It used to give the loss of the best round even if early stopping kept no tree at all, because every round made the forecast worse.
- `"brier"` and `"log_loss"` in `tune` treat a target that equals a threshold as passing it, as training does, also in single precision.

Other fixes:

- Category codes of 2^24 (16,777,216) and more are refused. Different ones could silently become the same category. Saved models are not affected.
- `save` works for models with NumPy integers as keys in `monotone`, `categorical` and similar parameters.
- `load` says which class reads a file of another kind of model, now also for `Thief` and `Ensembler`.
- `HBoostExceedance` stays as it was if `fit` fails.

## 0.2.0

The documentation is now at https://hboost.readthedocs.io.

New: `line_trim=0.01` keeps the lines of `linear_leaves` flat for the outermost 1% of a leaf's rows on either side, so that a rare spike in an input does not send the forecast far beyond every target seen. It is off by default.

With `strategy="step"` and 100,000 windows or more, training on several cores takes about a tenth less time. Models and forecasts are the same as before, bit for bit.

New: `explain` splits the forecasts of `HBoost` and the classifiers into what every feature or lag contributed, and `importance()` of its result tells which inputs matter for which steps. Models trained before this forecast as before, but have to be trained again to be explained. Saved models hold one more number per leaf.

Training with `objective` `"l1"`, `"mape"` or `"quantile"` is faster, most of all with many windows. Models and forecasts are the same as before, bit for bit.

## 0.1.0

First release. The rest of this section is for users of earlier builds from source.

Training, data preparation and prediction are faster. Apart from the fixes below, models and forecasts are the same as before, bit for bit.

New: `colsample_gain=0.2` restricts nine of ten rounds to a fifth of the inputs, mostly those that gained the most so far. With hundreds of lags this trains about twice as fast. It is off by default.

New: `boost_from` chooses the constant that training starts from.

Fixes that change results:

- `objective="huber"` starts where the Huber loss is least. It used to start within `huber_delta` of zero, so targets far from zero were hardly fitted or not at all.
- A round without splits is kept as long as its constants lower the training loss, which matters with `init_score`. It used to end training and was thrown away.
- Monotone constraints also hold together with `nonnegative_gaps`. Models saved with both forecast differently from now on and should be trained again.
- Metrics in `tune` skip the same `missing` targets as training does.

Other fixes:

- `Thief`, `Ensembler` and the classifiers stay as they were when a refit fails.
- `rolling_origin_splits` refuses a number or size of splits below one.
