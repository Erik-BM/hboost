"""Time training on the CPU or on NVIDIA GPUs, on synthetic hourly series.

    python benchmarks/device.py --device cpu|cuda|cuda:0,1|... --strategy trajectory|step|causal|recursive
        --objective l2|l1 --windows N --rounds R --eval N --quantiles Q [Q ...]

Prints one line of JSON. ``rounds_s`` are the seconds of all rounds but the first, so without preparing the data
or copying it to the GPU, ``ms_per_round`` is their mean, and ``fit_s`` are the seconds of the whole ``fit``. Run it a
few times on an idle machine and keep the best. RAYON_NUM_THREADS limits the threads.

``--eval N`` also judges N evaluation windows after every round, without early stopping, so every run has the same
rounds. ``--quantiles`` trains those instead of ``--objective``. To tell apart what small data and evaluation cost,
run these before and after a change:

    python benchmarks/device.py --device cuda --windows 2000
    python benchmarks/device.py --device cuda --windows 10000
    python benchmarks/device.py --device cuda --windows 100000
    python benchmarks/device.py --device cuda --windows 2000 --eval 2000
    python benchmarks/device.py --device cuda --windows 10000 --eval 10000
    python benchmarks/device.py --device cuda --windows 100000 --eval 100000
    python benchmarks/device.py --device cuda --windows 10000 --eval 10000 --quantiles 0.1 0.5 0.9
"""

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from hboost import HBoost, make_windows

LOOKBACK, HORIZON = 168, 24


def series(n_windows: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A target with two inputs, and three series that are known ahead, for this many windows."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_windows + LOOKBACK + HORIZON - 1)

    def smooth(hours: int) -> np.ndarray:
        """Noise that takes this long to change, with unit variance."""
        steps = rng.normal(size=len(t) + hours)
        sums = np.cumsum(steps)
        return (sums[hours:] - sums[:-hours]) / np.sqrt(hours)

    day, week = np.sin(2 * np.pi * t / 24), np.sin(2 * np.pi * t / 168)
    load, wind, sun = day + 0.5 * week + 0.3 * smooth(12), smooth(24), np.maximum(-day, 0) + 0.1 * smooth(6)
    price = 2 * load - wind * (1 + 0.5 * day) - sun + 0.3 * load**2 + 0.5 * smooth(48) + 0.3 * rng.normal(size=len(t))
    known = np.column_stack([load, wind, sun]) + 0.1 * rng.normal(size=(len(t), 3))
    return np.column_stack([price, load, wind]).astype(np.float32), known.astype(np.float32)


def cpu() -> str:
    info = Path("/proc/cpuinfo")
    names = info.read_text().splitlines() if info.exists() else []
    name = next((line.split(":")[1].strip() for line in names if line.startswith("model name")), "")
    return name or platform.processor() or platform.machine()


def gpu() -> str | None:
    """Name and driver of the first GPU."""
    query = ["nvidia-smi", "--id=0", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    try:
        return subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--strategy", choices=["trajectory", "step", "causal", "recursive"], default="trajectory")
    parser.add_argument("--objective", choices=["l2", "l1"], default="l2")
    parser.add_argument("--windows", type=int, default=100_000)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--eval", type=int, default=0)
    parser.add_argument("--quantiles", type=float, nargs="+")
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("--rounds must be at least 2")

    params = {"device": args.device, "strategy": args.strategy, "objective": args.objective}
    params["n_estimators"] = args.rounds
    if args.strategy == "step":
        params["seasonal_lags"] = [24, 168]

    if args.quantiles:
        params |= {"objective": "quantile", "quantiles": args.quantiles}
        args.objective = "quantile"

    past, known = series(args.windows)
    w = make_windows(past, LOOKBACK, HORIZON, targets=[0], future=known)
    held_out = None
    if args.eval:
        past, known = series(args.eval, seed=1)
        e = make_windows(past, LOOKBACK, HORIZON, targets=[0], future=known)
        held_out = (e.X, e.y, e.X_future)
        params["early_stopping_rounds"] = 0
    ends: list[float] = []
    model = HBoost(**params)
    start = time.perf_counter()
    on_round = lambda *_: ends.append(time.perf_counter())  # noqa: E731
    model.fit(w.X, w.y, X_future=w.X_future, eval_set=held_out, callback=on_round)
    fit_s = time.perf_counter() - start

    result = {
        **vars(args),
        "rounds_s": round(ends[-1] - ends[0], 3),
        "ms_per_round": round(1000 * (ends[-1] - ends[0]) / (len(ends) - 1), 3),
        "fit_s": round(fit_s, 3),
        "train_loss": model.evals_result_["train"][-1],
        "eval_loss": model.evals_result_["eval"][-1] if args.eval else None,
        "cpu": cpu(),
        "threads": int(os.environ.get("RAYON_NUM_THREADS") or os.cpu_count()),
        "gpu": gpu(),
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
