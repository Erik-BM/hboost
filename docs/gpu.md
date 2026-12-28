# Training on a GPU

With many windows, an NVIDIA GPU can take over the slowest part of training:

```bash
pip install "hboost[cuda]"
```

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

In a first measurement, a Tesla T4 added up a leaf of 100 000 windows with 576 inputs 12 times as fast as the 4 threads of the
CPU next to it, and 3.6 times as fast as 4 cores of a newer server. A whole training gains less than that. To see how much
on your machine, run a script from the [repository](https://github.com/Erik-BM/hboost), which also compares the forecasts:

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

- `ImportError` if `hboost-cuda` is missing or has another version than `hboost`. The command above, with `--upgrade`, installs
  the right one.
- `RuntimeError` if there is no driver or GPU, or if the GPU fails or runs out of memory during training. It holds the series, one
  byte per value, and the gradients of all windows, 4 bytes for each of `sketch_dim + 2` numbers.

`examples/gpu.py` shows how to use the CPU instead [if there is no GPU](examples.md#training-on-a-gpu).
