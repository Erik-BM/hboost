# Training on a GPU

hBoost has a build for NVIDIA GPUs, the package `hboost-cuda`. This installs it next to `hboost`:

```bash
pip install "hboost[cuda]"
```

With many windows, training is faster on an NVIDIA GPU:

```python
model = HBoost(device="cuda").fit(X, y, X_future=X_future)
```

It needs 64-bit Linux on x86, a GPU of the Turing generation (2018) or newer and driver 525 or newer. The CUDA toolkit is not
needed. With several GPUs, `device="cuda"` is the first one; [others can be chosen](#several-gpus).

`HBoostClassifier`, `HBoostExceedance`, `Thief`, `Ensembler` and `tune` train on the GPU too if their model says so, and every
loss, strategy and parameter works.

## The first fit of a process

The package has compiled code for the GPUs of the Turing, Ampere, Ada and Hopper generations. For newer ones the driver
compiles it when it is first used, which takes a while, and caches the result on disk. In a container without a lasting
home folder, set `CUDA_CACHE_PATH` to a folder that persists, or every new container compiles again.

The loaded code and the connection to the GPU stay there until the process ends, so that later fits need not load them
again. They take some of its memory.

## Several GPUs

`device` says which GPUs train:

| `device` | Trains on |
|---|---|
| `"cpu"` | no GPU (the default) |
| `"cuda"` | the first GPU |
| `"cuda:1"` | the second one |
| `"cuda:0,1"` | the first two, together |
| `"cuda:all"` | every GPU, together |

The numbers go up to 63 and are those of CUDA, which leaves out what `CUDA_VISIBLE_DEVICES` hides and numbers the fastest GPU
first. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` to number them as `nvidia-smi` does. `fit` raises `RuntimeError` for a GPU that is not
there, and never trains on fewer GPUs than asked for.

```python
model = HBoost(device="cuda:0,1").fit(X, y, X_future=X_future)
```

With several GPUs, one `fit` splits the windows between them in equal shares, and each GPU holds the inputs, targets and forecasts
of its own windows. So data that is too large for one GPU can fit on several. The GPUs add up their histograms for every split, on
the first of them, which then chooses it. Preparing the data still happens on the CPU and needs as much memory as with one GPU.
As the shares are equal, the slowest GPU sets the pace and the smallest one the limit. `Thief`, `Ensembler` and `tune` train their
models one after another, each on all the GPUs of `device`.

Few windows do not gain from more GPUs, and can train slower: the GPUs wait for each other, and copy histograms between them for
every split.

On two NVIDIA Tesla T4, in the Kaggle notebook [described below](#when-it-pays-off), two GPUs were up to twice as fast as one:

| Model | Windows | One GPU | Two GPUs | |
|---|---|---|---|---|
| `trajectory` | 100 000 | 1.0 s | 1.2 s | slower |
| `trajectory` | 500 000 | 4.4 s | 2.6 s | 1.7 times as fast |
| `step` | 100 000 | 2.1 s | 1.6 s | 1.3 times |
| `step` | 500 000 | 10.4 s | 5.3 s | 2.0 times |

The times are the best of two runs, for 50 rounds without the first one and without preparing the data, with 576 inputs and a
horizon of 24 steps. With `step` and 500 000 windows, each of the two GPUs used 491 MiB at most, and one GPU alone 843 MiB.
`benchmarks/device.py` in the [repository](https://github.com/Erik-BM/hboost) measures this on your machine.

The same data, `seed` and GPUs give the same model every time. Another number of GPUs adds up the values of the leaves in another
order, so they can differ in the last bits, and later trees can then differ too.

## When it pays off

Every boosting round runs on the GPU, whatever the loss, strategy and parameters are. The binned inputs, targets and forecasts are
copied there once. The CPU only chooses among the best splits of each input and puts the trees together.
With [`tune(..., reuse=True)`](tuning.md#tuning-the-parameters), the binned inputs and the values behind them, also those of the
evaluation data, stay on the GPU from one run of a split to the next, as long as at least half of its memory is free and without
`neighbors`.

The data that early stopping watches is judged on the GPU too, on the first one with several: its loss or
[`eval_metric`](tuning.md#stopping-on-a-metric) is computed there after every round. With `neighbors` it stays on the CPU, as
the forecasts change its inputs every round.

Preparing the data stays on the CPU. On the first machine below,
`trajectory` was faster on the GPU from 1000 windows on. Next to a faster CPU, small data may train faster without it.

Training on 100 000 windows of 576 inputs with a horizon of 24 steps, in a Kaggle notebook:

- **GPU:** NVIDIA Tesla T4 with 16 GB, driver 580.178.04
- **CPU:** Intel Xeon at 2.0 GHz, 4 threads

| Model | CPU | GPU | |
|---|---|---|---|
| `trajectory` | 16.2 s | 1.2 s | 14 times as fast |
| `trajectory`, `objective="huber"` | 15.8 s | 1.2 s | 13 times |
| `trajectory`, `objective="l1"` | 26.9 s | 2.5 s | 11 times |
| `trajectory`, `objective="mape"` | 27.3 s | 4.5 s | 6 times |
| `trajectory`, 3 quantiles | 56.7 s | 8.0 s | 7 times |
| `trajectory`, `grow_policy="symmetric"` | 13.5 s | 1.2 s | 12 times |
| `trajectory`, 3 classes | 27.9 s | 2.6 s | 11 times |
| `trajectory`, a chain of 2 targets | 31.0 s | 2.4 s | 13 times |
| `step` | 51.8 s | 2.7 s | 19 times |
| `step`, `neighbors=1` | 283.8 s | 16.2 s | 17 times |
| `causal`, only 5 rounds | 17.9 s | 1.1 s | 16 times |

The times are for 50 rounds, without preparing the data. `"mape"` and quantiles gain least because their leaves need medians, which
take the GPU several passes over the data.

The CPU of that notebook is slow, and a better one narrows the gap. This is the same T4 next to 4 virtual cores of a newer server without a
GPU, an Intel Xeon of the fifth generation (Emerald Rapids) at 2.1 GHz:

| Model | CPU | GPU | |
|---|---|---|---|
| `trajectory` | 5.9 s | 1.2 s | 5 times as fast |
| `step` | 24.2 s | 2.7 s | 9 times |

To see how much you gain on your machine, run a script from the [repository](https://github.com/Erik-BM/hboost),
which also compares the forecasts:

```bash
python benchmarks/compare_devices.py --windows 100000
```

## Same forecasts, almost

The GPU rounds gradients to 18 bits, relative to the largest one. This can change the choice between two splits that are almost
equally good, so forecasts can differ a little from those of the CPU, without being better or worse on average.
Two trainings on the same GPUs with the same data and `seed` give the same model.
The loss or metric of the evaluation data is added up in another order than on the CPU, so it can differ in the last bits, and
where two rounds are almost equally good, early stopping can keep another one.

A model does not remember where its trees come from: `predict`, `explain`, `save` and `load` run on the CPU, and work on machines
without a GPU or `hboost-cuda`.

## If it does not work

hBoost never changes to the CPU by itself. `fit` raises an error and leaves the model as it was:

- `ImportError` if `hboost-cuda` is missing or has another version than `hboost`.
  `pip install --upgrade hboost hboost-cuda` installs the newest version of both.
- `RuntimeError` if there is no driver or GPU, if `device` names one that is not there, or if a GPU fails or runs out of memory
  during training. A GPU holds, for its windows,

    - the series, with 5 bytes per value,
    - the targets, their weights and the forecasts, with 4 bytes each, and with `neighbors` six times the forecasts,
    - 8 bytes for each of `sketch_dim + 2` numbers per window, or with `strategy="step"` per window and step,
      and with `"recursive"` per [window of one step](strategies.md#recursive-forecasts).
      The default `sketch_dim="auto"` counts as 8 for trees of up to 8 outputs and as 4 for others,
    - for the [evaluation data](tuning.md#stopping-on-a-metric), on the first GPU: its series with 5 bytes per value, and 4 bytes
      each for its targets, their weights and the forecasts, and with an `eval_metric` for the forecasts once more, or twice more
      with `early_stopping_per_output`,
    - the sums of every leaf of a tree: with 576 inputs and otherwise default parameters, about 2 MB per leaf. Of
      [several GPUs](#several-gpus), only the first keeps these for every leaf. The others hold those of one leaf at a time.

`examples/gpu.py` shows how to use the CPU instead [if there is no GPU](examples.md#training-on-a-gpu).
