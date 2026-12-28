# Changelog

## Unreleased

Training with `linear_leaves`, the default, is faster. With 100,000 windows and a horizon of 24 hours, `strategy="trajectory"` trains 1.9 times as fast on 4 cores, or 1.5 times with `objective="l1"`; `"step"` and `"causal"` gain about a tenth. Models and forecasts are the same as before, bit for bit.

In preparation: `HBoost(device="cuda")` trains on an NVIDIA GPU under Linux. `strategy` `"trajectory"` and `"causal"` run whole boosting rounds there with `objective` `"l2"` and `"huber"`; everything else uses it for the largest leaves. It needs the package `hboost-cuda`, which is not released yet; [the documentation](https://hboost.readthedocs.io/en/latest/gpu/) says how to try it. The default stays `"cpu"`, whose models and forecasts are the same as before, bit for bit.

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
