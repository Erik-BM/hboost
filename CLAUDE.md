# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

hBoost is gradient boosting for forecasting: lookback windows `(N, T_in, F)` go in and horizons `(N, T_out, K)` come out.
Setup, checks, single tests, pull requests and releases are in the contributing guide:

@CONTRIBUTING.md

## Layers

- `crates/hboost-core`: the algorithm, in Rust without Python dependencies.
- `crates/hboost-py`: a thin PyO3 layer, `hboost._core`. Keep logic and validation out of it.
- `python/hboost`: the public interface, and everything that happens to the data before and after the trees.
- `packages/cuda`: the package `hboost-cuda`, which is `hboost-py` with the feature `cuda`. `_device.py` chooses between the two, and reads which GPUs `device` names.

Parameters go from Python to Rust as JSON, which `Params` in `params.rs` reads. It refuses unknown fields.

## Python

`HBoost.fit` in `_model.py` prepares the data in a fixed order: missing values, order of the targets, categorical encoding,
`transform`, hold-out for early stopping, windows of one step for `strategy="recursive"`, `normalize`. `predict` applies the
same to the inputs, and then undoes `normalize` and `transform` in the forecast. A new step needs its place in both. `explain` shares `_prepared` with
`predict`, but undoes `normalize` and the order of the targets by itself.

The steps are in `_prepare.py`, which `HBoost`, `Thief` and `Ensembler` share: `read` checks what the user gives and makes
`Samples` of it, `translated` encodes and transforms, `Samples.hold_out` splits and `scaled` normalises. `Thief` does all of
it once, so the models of its levels must not repeat it; `whole` in `_new_models` turns it off for them.

- `strategy="recursive"` is only known to Python, in `_recursive.py`. `one_step` cuts the data into windows of one step after the
  hold-out and before `normalize`, so the core trains a `trajectory` with a horizon of 1, on either device. `roll` feeds the forecasts
  back for `predict` and `explain`.
- `objective="bid"` (`_bid.py`) trains on the logarithm of the price: `_scale` is then `SCALE` in place of `transform`, and what the
  core forecasts is the logarithm of the bid.
- `HBoostClassifier` extends `HBoost`, and `HBoostExceedance` extends that. They override hooks such as
  `_core_objective`, `_core_start` and `_last_axis`.
- `Thief` and `Ensembler` are not subclasses. They train several `HBoost` models and take no classifiers.
- A `fit` that fails leaves the model as it was. `HBoost.fit` only sets attributes at the end; any `fit` that sets them
  earlier needs the decorator `_keeps_state_on_error`.
- Overlapping windows are views of one series, and `compact` in `_windows.py` recognises them by their memory strides. A copy
  loses that, and every window is then stored and binned by itself. Keep them views, as `without` does.

## Rust core

`fit` in `booster.rs` bins the inputs (`channels.rs`), finds the constant to start from (`start.rs`) and runs the boosting
rounds. For every tree, `sampling.rs` draws rows and columns, `grower.rs` finds the splits from histograms, `leaves.rs` fits
the values and lines of the leaves, and `monotone.rs` corrects the result to obey the constraints. `targets.rs` knows which
targets belong to which tree of a round, and `objective.rs` holds the losses.
`explain.rs` computes Shapley values; its `pass_on` must spread the outputs of a tree like `add_stage`.

- `Strategy` decides what a row of a tree is, and so what a leaf holds: a whole horizon (`Trajectory`), one step (`Step`), or one
  step added to all later ones (`Causal`). Most code in `booster.rs` depends on it, so test a change with all three.
- Splits are searched on a random projection of the gradients, whose width `W` (`sketch_dim`) is a const generic. Leaf
  values use every output.
- With the feature `cuda`, `Trainer` in `cuda/trainer.rs` does whole rounds on the GPU, for every loss and strategy. `train.cu`, `histogram.cu` and `leaves.cu` repeat the
  gradients, split search, leaves, `add_stage` and, for the evaluation data (`cuda/eval.rs`), `losses` and `metric.rs` of the CPU:
  change both together. A new loss, parameter or kind of column needs its place there too, and a
  line in the cases of `cuda/tests.rs`. The structs in `common.h` and the `.cu` files mirror those in Rust. Without the feature, `cuda/absent.rs` stands in. CI has no GPU.
- `Trainer` splits the windows into one `Part` (`cuda/train.rs`) on every GPU. Histograms are added up on the first, sums of floats on the CPU.
  Start the work of all parts before waiting for any, and bind the context of a part before anything of it is dropped. Tests with
  several parts on one GPU (`Tuning::parts`) do not show a missing bind. `benchmarks/kaggle_several_gpus.py` tests two GPUs.
- `Grower` decides which leaves to split through the trait `Place`, which hides whether rows and histograms are on the CPU (`Local`) or on one GPU (`OnGpu`) or several (`OnGpus`).
- `leaves.rs` adds up the outputs of a leaf in blocks of eight, but quantiles one by one. How many are in a block must not
  change a sum, bit for bit.
- Every tree of a round draws from an `Rng::stream` of its own, so that no step depends on how many follow it.
- NaN means missing, and bin 0 holds it. `ensure!` negates its condition on purpose, so that a NaN parameter fails.

## Adding a parameter

1. Rust: a field in `Params`, its default, and its check in `validate`. Give it `#[serde(default)]`, or older saved models
   no longer load.
2. Python: the signature and docstring of `HBoost`, and `_core_params`. Add a default to `__setstate__` for older models.
3. If it only makes sense for numeric targets, add it to `_NUMBERS` in `_classifier.py`. If it changes the loss or where training
   starts, add it to `_LOSS` or `_START` in `_tune.py`.
4. See whether `Thief` and `Ensembler` can pass it on to their models as it is.

`tests/test_boost_from.py` shows what to cover, including models saved without the parameter.

## Documentation

Update the documentation in the same pull request as the behaviour it describes:

1. Edit the page in `docs/` that covers the topic. If its text is included from `README.md`, edit it there.
2. For a new topic, add a page and list it under `nav` in `mkdocs.yml`. Give it a script in `examples/`, a section in
   `docs/examples.md` that includes the script, and a row in the table under "Guide" in `README.md`.
3. For a new public name, add it to `members` in `docs/api.md`.
4. Run the strict build from the contributing guide. `mkdocs serve` shows the pages while you edit.

There is no step to publish. Read the Docs builds `latest` from `main` after a merge, and `stable` from a release tag.
Link from one page to another by file, such as `data.md#missing-values`, so that the strict build checks it. `README.md` is
also shown on GitHub and PyPI and needs full links. They go to `https://hboost.readthedocs.io/en/latest/`, as it describes `main`.

- The API reference comes from the docstrings, in NumPy style without types. The strict build fails on a documented parameter that is
  not in the signature, so describe what goes through `**params` under that entry.
- Pages in `docs/` include parts of `README.md` between `--8<--` markers. Before you move or rename such a part, search `docs/` for
  its name.

## Style

- Python lines go up to 120 characters. `ruff check` passes, but do not run `ruff format`: it would rewrite half of the files.
- Tests have names that state the behaviour, such as `test_a_class_that_never_occurs_is_not_the_minority`.
- Commit subjects are short imperative sentences without a prefix.
