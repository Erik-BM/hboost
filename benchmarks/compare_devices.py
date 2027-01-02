"""Train the same models on the CPU and on an NVIDIA GPU, and check that they come out the same.

    python benchmarks/compare_devices.py [--device cuda|cuda:0,1|...] [--windows N] [--rounds R] [--only CASE ...]

Every case trains on synthetic hourly series, as in device.py, and forecasts the latest windows, which training
did not see. The columns are

    cpu s, gpu s   seconds of all rounds but the first, so without preparing the data
    faster         how many times as fast the GPU was
    loss           training loss of the GPU next to that of the CPU, in percent
    error          the same for the mean absolute error of the forecasts
    forecasts      mean difference between the two forecasts, in percent of the spread of the target

The two add up gradients with different precision. Now and then that changes a choice between two almost equal
splits, and then forecasts differ a little while the error stays the same. The script ends with exit code 1 if a
difference is above its limit, or if the GPU does not give the same model twice. It says nothing about speed there.
"""

import argparse
import sys
import time
from collections.abc import Iterator, Sequence

import numpy as np
from device import HORIZON, LOOKBACK, cpu, gpu, series
from hboost import HBoost, HBoostClassifier, make_windows

CASES = {
    "trajectory": {},
    "trajectory, huber": {"objective": "huber"},
    "trajectory, l1": {"objective": "l1"},
    "trajectory, mape": {"objective": "mape"},
    "trajectory, quantiles": {"objective": "quantile", "quantiles": [0.1, 0.5, 0.9]},
    "bid": {"objective": "bid"},
    "trimmed lines": {"line_trim": 0.01},
    "symmetric trees": {"grow_policy": "symmetric"},
    "random samples": {"subsample": 0.7, "colsample": 0.5, "bagging_temperature": 1.0},
    "step": {"strategy": "step", "seasonal_lags": [24, 168]},
    "step, neighbors": {"strategy": "step", "neighbors": 1},
    "step, l1": {"strategy": "step", "objective": "l1"},
    "causal": {"strategy": "causal"},
    "recursive": {"strategy": "recursive"},
    "classes": {},  # Whether the target is low, medium or high.
    "chain of targets": {"target_order": "ascending", "nonnegative_gaps": True},  # The lower of two series first.
}

# In percent.
MAX_LOSS, MAX_ERROR, MAX_FORECASTS = 0.1, 0.5, 2.0


def train(kind: type[HBoost], params: dict, train_set: tuple, inputs: tuple) -> tuple[float, float, np.ndarray, str]:
    """Seconds, training loss, forecasts and the trees."""
    X, y, known = train_set
    ends: list[float] = []
    model = kind(**params).fit(X, y, X_future=known, callback=lambda *_: ends.append(time.perf_counter()))
    forecast = getattr(model, "predict_proba" if kind is HBoostClassifier else "predict")(inputs[0], X_future=inputs[1])
    return ends[-1] - ends[0], model.evals_result_["train"][-1], forecast, model.__getstate__()["_model"]


def cases(
    n_windows: int, rounds: int, names: Sequence[str]
) -> Iterator[tuple[str, type[HBoost], dict, tuple, tuple, np.ndarray]]:
    """The model, its parameters, the data to train on, the inputs to forecast and their targets, for every case."""
    n_test = n_windows // 10
    past, known = series(n_windows + HORIZON + n_test)
    w = make_windows(past, LOOKBACK, HORIZON, targets=[0, 1], future=known)
    first, last = slice(n_windows), slice(-n_test, None)  # Without targets in common.
    inputs = w.X[last], w.X_future[last]
    levels = np.quantile(w.y[first][..., 0], [1 / 3, 2 / 3])
    for name in names:
        params = {"n_estimators": rounds, **CASES[name]}
        if params.get("strategy") == "causal":
            params["n_estimators"] //= 10
        kind, targets = HBoost, w.y[..., 0]
        if name == "classes":
            kind, targets = HBoostClassifier, np.digitize(targets, levels)
        elif name == "bid":
            targets = np.exp(targets / targets.std())  # Prices, so positive and with spikes of moderate size.
        elif name == "chain of targets":
            targets = np.sort(w.y, axis=-1)
        # The forecasts of classes are their probabilities.
        y = np.eye(3)[targets[last]] if kind is HBoostClassifier else targets[last]
        yield name, kind, params, (w.X[first], targets[first], w.X_future[first]), inputs, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", help="the GPUs that are compared with the CPU")
    parser.add_argument("--windows", type=int, default=100_000)
    parser.add_argument("--rounds", type=int, default=50, help="a tenth of it for causal, which grows 24 trees in each")
    parser.add_argument("--only", nargs="+", choices=CASES, default=list(CASES), metavar="CASE")
    args = parser.parse_args()
    if args.windows < 1000:
        parser.error("--windows must be at least 1000")
    if args.rounds < 20:
        parser.error("--rounds must be at least 20")

    print(f"{args.windows} windows, {args.rounds} rounds\nCPU: {cpu()}\nGPU: {gpu()}\n")
    print(f"{'':22}{'cpu s':>8}{'gpu s':>8}{'faster':>8}{'loss':>10}{'error':>10}{'forecasts':>11}")
    failed = False
    for name, kind, params, train_set, inputs, y in cases(args.windows, args.rounds, args.only):
        cpu_s, cpu_loss, cpu_forecast, _ = train(kind, params, train_set, inputs)
        gpu_s, gpu_loss, gpu_forecast, trees = train(kind, params | {"device": args.device}, train_set, inputs)
        again = train(kind, params | {"device": args.device}, train_set, inputs)[-1]

        def error(forecast: np.ndarray, quantiles: bool = "quantiles" in params, y: np.ndarray = y) -> float:
            middle = forecast[..., forecast.shape[-1] // 2] if quantiles else forecast
            return float(np.abs(middle.reshape(y.shape) - y).mean())

        loss = 100 * (gpu_loss / cpu_loss - 1)
        errors = 100 * (error(gpu_forecast) / error(cpu_forecast) - 1)
        apart = 100 * float(np.abs(gpu_forecast - cpu_forecast).mean() / y.std())
        wrong = [
            *(["loss"] if not abs(loss) <= MAX_LOSS else []),
            *(["error"] if not abs(errors) <= MAX_ERROR else []),
            *(["forecasts"] if not apart <= MAX_FORECASTS else []),
            *(["the GPU gave two different models"] if trees != again else []),
        ]
        failed |= bool(wrong)
        verdict = f"FAILED: {', '.join(wrong)}" if wrong else "ok"
        times = f"{cpu_s:8.2f}{gpu_s:8.2f}{cpu_s / gpu_s:7.1f}x"
        print(f"{name:22}{times}{loss:+9.3f}%{errors:+9.3f}%{apart:10.3f}%  {verdict}", flush=True)
    print("\nFAILED: the GPU does not do the same as the CPU" if failed else "\nThe GPU does the same as the CPU")
    sys.exit(failed)


if __name__ == "__main__":
    main()
