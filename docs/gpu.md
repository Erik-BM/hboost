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

Training on 100 000 windows of 576 inputs, with a Tesla T4 and the 4 threads of the slow CPU next to it:

| Model | CPU | GPU | |
|---|---|---|---|
| `trajectory` | 30.6 s | 22.0 s | 1.4 times as fast |
| `trajectory`, `objective="l1"` | 42.2 s | 32.2 s | 1.3 times |
| `trajectory`, 3 quantiles | 105.6 s | 92.0 s | 1.1 times |
| `step` | 56.0 s | 29.4 s | 1.9 times |
| `step`, `neighbors=1` | 286.5 s | 124.7 s | 2.3 times |
| `causal`, only 5 rounds | 18.2 s | 9.6 s | 1.9 times |

The times are for 50 rounds, without preparing the data. `trajectory` gains less because fitting its leaves, lines above all, takes about half of the time
and stays on the CPU. To see how much you gain on your machine, run a script from the [repository](https://github.com/Erik-BM/hboost),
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

- `ImportError` if `hboost-cuda` is missing or has another version than `hboost`. The command above, with `--upgrade`, installs
  the right one.
- `RuntimeError` if there is no driver or GPU, or if the GPU fails or runs out of memory during training. It holds the series, one
  byte per value, and the gradients of all windows, 4 bytes for each of `sketch_dim + 2` numbers.

`examples/gpu.py` shows how to use the CPU instead [if there is no GPU](examples.md#training-on-a-gpu).
