"""Training within a given time: a trial on the data tells how long a round takes."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from numbers import Real
from typing import Any

MAX_ROUNDS = 20_000  # More make a model large and slow to use, and hardly better.
MAX_RATE = 0.2  # Before learning any faster, trees see fewer windows.
MIN_SUBSAMPLE = 0.1

_TRIAL_ROUNDS = 200
_TRIAL_SHARE = 0.05  # Of the budget.
_CYCLE = 10  # With colsample_gain, every tenth round looks at all inputs and takes longer.
_FIXED_SHARE = 0.2  # Of the time of a round, which does not depend on subsample.


def deadline(budget: float) -> float:
    """When training should end, on the clock of ``time.perf_counter``."""
    if not isinstance(budget, Real) or not 0 < budget < math.inf:
        raise ValueError(f"budget must be a positive number of seconds, got {budget!r}")
    return time.perf_counter() + float(budget)


def share(end: float, n: int) -> float:
    """The budget of the next of ``n`` models that all have to be trained by ``end``."""
    return max((end - time.perf_counter()) / n, 1e-3)


def trial(train: Callable[[dict[str, Any], Callable[..., bool]], Any], end: float) -> tuple[float, float]:
    """Seconds that training needs before its first round, and for every round."""
    start = time.perf_counter()
    until = start + _TRIAL_SHARE * (end - start)
    times: list[float] = []

    def on_round(*_: Any) -> bool:
        times.append(time.perf_counter())
        return len(times) < 2 or times[-1] < until

    train({"n_estimators": _TRIAL_ROUNDS, "early_stopping_rounds": 0}, on_round)
    if len(times) < 2:  # There is nothing to learn, so training ends at once.
        return 0.0, 0.0
    # The first trees are small, or quicker to grow, than those that follow.
    count = len(times) - 1 - (len(times) - 1) // 2
    if len(times) > _CYCLE:
        count = max(count // _CYCLE, 1) * _CYCLE
    each = (times[-1] - times[-1 - count]) / count
    return max(times[0] - start - each, 0.0), each


def choose(model: Any, left: float, each: float) -> dict[str, Any]:
    """Parameters for training that lasts ``left`` seconds, when a round of ``model`` takes ``each``.

    The product of rounds and learning rate stays what the user chose. If that takes too large steps,
    every tree gets fewer windows, which makes rounds cheaper.
    """
    total = max(model.n_estimators, 1) * model.learning_rate
    max_rate = max(MAX_RATE, model.learning_rate)
    rounds = max(left / max(each, 1e-9), 1.0)
    subsample = float(model.subsample)
    needed = total / max_rate
    if rounds < needed:
        share = (rounds / needed - _FIXED_SHARE) / (1 - _FIXED_SHARE)
        fewer = min(max(share * subsample, MIN_SUBSAMPLE), subsample)
        rounds /= _FIXED_SHARE + (1 - _FIXED_SHARE) * fewer / subsample
        subsample = fewer
    rate = min(total / min(rounds, MAX_ROUNDS), max_rate)
    chosen = {"n_estimators": MAX_ROUNDS, "learning_rate": rate, "subsample": subsample}
    if model.early_stopping_rounds:
        # Smaller steps need more rounds to show whether the loss still falls.
        slower = max(model.learning_rate / rate, 1.0)
        chosen["early_stopping_rounds"] = math.ceil(round(model.early_stopping_rounds * slower, 6))
    return chosen


def timer(end: float) -> Callable[[], bool]:
    """A function to call after every round: whether the next one would end closer to ``end``."""
    last = None

    def another() -> bool:
        nonlocal last
        now = time.perf_counter()
        step, last = 0.0 if last is None else now - last, now
        return now + step / 2 < end

    return another
