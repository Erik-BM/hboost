# Training on a GPU

hBoost has a build for NVIDIA GPUs, the package `hboost-cuda`. You install it next to `hboost`, which stays as small as it is.

**Only in nightly builds for now:** `hboost-cuda` is not on PyPI yet. Download the wheels of `hboost` and `hboost_cuda` for Linux on
x86 from the same nightly build among the [releases on GitHub](https://github.com/Erik-BM/hboost/releases), and install both with
`pip install *.whl`.

With many windows, an NVIDIA GPU can take over the slowest part of training:

```python
model = HBoost(device="cuda").fit(X, y, X_future=X_future)
```

It needs 64-bit Linux on x86, a GPU of the Turing generation (2018) or newer and driver 525 or newer. The CUDA toolkit is not
needed. With several GPUs, the first one is used; the environment variable `CUDA_VISIBLE_DEVICES` chooses another one.

`HBoostClassifier`, `HBoostExceedance`, `Thief`, `Ensembler` and `tune` train on the GPU too if their model says so, and every
loss, strategy and parameter works.

## When it pays off

How much the GPU does depends on the model:

- **Whole rounds:** with `strategy="trajectory"` or `"causal"` and the objective `"l2"` or `"huber"`, the binned inputs, targets and
  forecasts are copied to the GPU once, and every round runs there. The CPU only chooses among the best splits of each input and puts the
  trees together. `chain=True` and `line_trim` are the exceptions.
- **Large leaves only:** with everything else, the GPU adds up the gradients of large leaves, and the CPU does the rest: small leaves, comparing
  splits and the values of leaves. A fast CPU still matters then. A leaf goes to the GPU if its number of windows times the number of inputs,
  counting every lag, is at least 4 million. With a week of hourly lags of three series, those are leaves of about 8000 windows.

Preparing the data stays on the CPU, and so does the loss of the data that early stopping watches. On the machine below, whole rounds
of `trajectory` were faster on the GPU from 1000 windows on. Next to a faster CPU, small data may train faster without it.

Training on 100 000 windows of 576 inputs, with a Tesla T4 and the 4 threads of the slow CPU next to it:

| Model | On the GPU | CPU | GPU | |
|---|---|---|---|---|
| `trajectory` | whole rounds | 15.6 s | 3.0 s | 5.2 times as fast |
| `trajectory`, `objective="huber"` | whole rounds | 16.1 s | 3.0 s | 5.3 times |
| `trajectory`, `grow_policy="symmetric"` | whole rounds | 13.9 s | 3.9 s | 3.5 times |
| `causal`, only 5 rounds | whole rounds | 16.5 s | 3.3 s | 5.0 times |
| `trajectory`, `objective="l1"` | large leaves | 26.8 s | 20.6 s | 1.3 times |
| `trajectory`, 3 quantiles | large leaves | 57.2 s | 53.8 s | 1.1 times |
| `step` | large leaves | 48.4 s | 21.7 s | 2.2 times |
| `step`, `neighbors=1` | large leaves | 255.6 s | 99.7 s | 2.6 times |

The times are for 50 rounds, without preparing the data. `"l1"` and quantiles gain least because their leaves need medians, which stay on the CPU.

A better CPU can make up for the GPU: 4 cores of another server, without any GPU, took about 5 s for `trajectory` and 22 s for `step`.
To see how much you gain on your machine, run a script from the [repository](https://github.com/Erik-BM/hboost),
which also compares the forecasts:

```bash
python benchmarks/compare_devices.py --windows 100000
```

## Same forecasts, almost

The GPU rounds gradients to 18 bits, relative to the largest one. This can change the choice between two splits that are almost
equally good, so forecasts can differ a little from those of the CPU, without being better or worse on average.
Two trainings on the GPU with the same data and `seed` give the same model.

A model does not remember where its trees come from: `predict`, `explain`, `save` and `load` run on the CPU, and work on machines
without a GPU or `hboost-cuda`.

## If it does not work

hBoost never changes to the CPU by itself. `fit` raises an error and leaves the model as it was:

- `ImportError` if `hboost-cuda` is missing or has another version than `hboost`. Install both
  from the same nightly build.
- `RuntimeError` if there is no driver or GPU, or if the GPU fails or runs out of memory during training. It holds the series, one
  byte per value, and the gradients of all windows, 4 bytes for each of `sketch_dim + 2` numbers. For whole rounds it also holds the targets, their
  weights, the forecasts and the values of the series, 4 bytes each, and the sums of every leaf of a tree: with 576 inputs and otherwise default
  parameters, about 2 MB per leaf.

`examples/gpu.py` shows how to use the CPU instead [if there is no GPU](examples.md#training-on-a-gpu).
