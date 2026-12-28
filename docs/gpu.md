# Training on a GPU

**Not released yet:** training on a GPU needs the package `hboost-cuda`, which is not on PyPI. To try it, download the wheels of
`hboost` and `hboost_cuda` for Linux on x86 from the same nightly build among the
[releases on GitHub](https://github.com/Erik-BM/hboost/releases), and install both with `pip install *.whl`.

With many windows, an NVIDIA GPU can take over the slowest part of training:

```python
model = HBoost(device="cuda").fit(X, y, X_future=X_future)
```

It needs 64-bit Linux on x86, a GPU of the Turing generation (2018) or newer and driver 525 or newer. The CUDA toolkit is not
needed. With several GPUs, the first one is used; the environment variable `CUDA_VISIBLE_DEVICES` chooses another one.

`HBoostClassifier`, `HBoostExceedance`, `Thief`, `Ensembler` and `tune` train on the GPU too if their model says so, and every
loss, strategy and parameter works.

## When it pays off

The GPU adds up the gradients of large leaves, and the CPU does everything else: small leaves, comparing splits, the values of
leaves and preparing the data. So it helps with many windows and many inputs, and a fast CPU still matters. A leaf goes to the GPU if its number of
windows times the number of inputs, counting every lag, is at least 4 million. With a week of hourly lags of three
series, those are leaves of about 8000 windows. On smaller data, `device="cuda"` changes nothing.

Training on 100 000 windows of 576 inputs, with a Tesla T4 and the 4 threads of the slow CPU next to it:

| Model | CPU | GPU | |
|---|---|---|---|
| `trajectory` | 15.6 s | 8.1 s | 1.9 times as fast |
| `trajectory`, `objective="l1"` | 27.2 s | 19.6 s | 1.4 times |
| `trajectory`, 3 quantiles | 57.4 s | 50.2 s | 1.1 times |
| `step` | 47.8 s | 21.3 s | 2.2 times |
| `step`, `neighbors=1` | 241.9 s | 101.3 s | 2.4 times |
| `causal`, only 5 rounds | 16.4 s | 8.1 s | 2.0 times |

The times are for 50 rounds, without preparing the data. `"l1"` and quantiles gain less because their leaves need medians, which stay on the CPU.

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
  byte per value, and the gradients of all windows, 4 bytes for each of `sketch_dim + 2` numbers.

`examples/gpu.py` shows how to use the CPU instead [if there is no GPU](examples.md#training-on-a-gpu).
