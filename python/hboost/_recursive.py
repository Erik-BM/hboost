"""``strategy="recursive"``: a model of one step, whose forecasts become the past of the next."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ._prepare import Samples
from ._windows import compact, cut

_FEW = 16  # Rows per target at which windows that share a series still train faster than copies.


def check(model: Any, data: Samples, history: Sequence[int], table: bool) -> None:
    """Refuse what makes no sense if forecasts are fed back."""
    if model._labels:
        raise ValueError("strategy 'recursive' feeds forecasts back as inputs, which must be numbers, not classes")
    if model.objective == "bid":
        raise ValueError(
            "strategy 'recursive' does not work with objective 'bid': bids are no forecasts of the price, so they "
            "cannot take the place of its past"
        )
    if table:
        raise ValueError("strategy 'recursive' needs windows with a past, not a table")
    if model.objective == "quantile":
        raise ValueError(
            "strategy 'recursive' has no quantiles: those of one step do not tell how errors add up over the "
            "next ones; use another strategy"
        )
    n_past = data.X.shape[2]
    if not all(0 <= f < n_past for f in history) or len(set(history)) < len(history):
        raise ValueError(
            f"strategy 'recursive' needs the past of every target in a feature of X of its own, which has {n_past}; "
            f"got target_features={list(history)}"
        )


def check_monotone(past: Sequence[int], future: Sequence[int], history: Sequence[int]) -> None:
    """An input also acts through the forecasts that are fed back. Its direction only survives that if a forecast
    rises with those before it."""
    if (any(past) or any(future)) and not all(past[f] == 1 if past else False for f in history):
        raise ValueError(
            "with strategy 'recursive' a constraint only holds for later steps if forecasts rise with the past of "
            f"the targets; add monotone={dict.fromkeys(history, 1)}"
        )


def one_step(data: Samples, history: Sequence[int], seed: int, *, share: bool) -> Samples:
    """Windows of one step, which move along the horizon of those in ``data``. The targets that a window has passed
    are part of its past. The other features of the past are not known by then, and missing.

    With overlapping windows, the same target belongs to several of them, but counts once. If other features go
    missing, it takes the place that it has in one of its windows at random. Otherwise its place makes no difference.

    ``share`` stores windows that do not overlap as one series too. That takes much less memory, but is of no use if
    each window gets a scale of its own.
    """
    _check_ahead(data, data.y.shape[1])
    X, y = data.X, data.y
    n, length, n_features = X.shape
    horizon = y.shape[1]
    values, _, _, _, stride = compact(X)
    overlapping = stride < length
    if overlapping:
        # Number of the target on the time axis of the series, of which the first window has the first.
        target = np.arange((n - 1) * stride + horizon)
        last = np.minimum(target // stride, n - 1)
        inside = target - last * stride < horizon  # Not between the horizons of two windows.
        same = _continues(X, y, history, stride)
        if same.all() and n_features == len(history):
            tail = np.empty((horizon - 1, n_features), np.float32)
            tail[:, history] = y[-1, :-1]
            series = np.concatenate([values.reshape(-1, n_features), tail])
            window, step = last, np.where(inside, target - last * stride, 0)
            picked = _picked(data, window, step)
            gone = np.where(inside, 1, np.nan).astype(np.float32)[:, None, None]
            return picked._replace(X=cut(series, length, 1), y=picked.y * gone)
        if same.mean() < 0.5:
            raise ValueError(
                "strategy 'recursive' needs the past of the targets in X, but the values of y do not follow those of "
                f"features {list(history)} there; name the right ones with target_features"
            )
        first = np.maximum(-(-(target - horizon + 1) // stride), 0)
        target, first, last = target[inside], first[inside], last[inside]
        window = np.random.default_rng([seed, n]).integers(first, last + 1)
        step = target - window * stride
    else:
        window, step = (a.ravel() for a in np.indices((n, horizon)))
    path = _path(X, horizon)
    path[:, length:, history] = y[:, :-1]
    rows = cut(path.reshape(-1, n_features), length, 1)
    # With a short horizon, most of those rows would be without a target.
    if share and not overlapping and path.shape[1] <= _FEW * horizon:
        # The windows of all paths, as one series: those that reach from one path into the next have no target.
        everywhere = np.arange(len(rows))
        window, step = np.divmod(everywhere, path.shape[1])
        inside = step < horizon
        picked = _picked(data, window, np.where(inside, step, 0))
        return picked._replace(X=rows, y=np.where(inside[:, None, None], picked.y, np.float32(np.nan)))
    return _picked(data, window, step)._replace(X=rows[window * path.shape[1] + step])


def roll(
    data: Samples,
    horizon: int,
    history: Sequence[int],
    run: Callable[[Samples], tuple[np.ndarray, ...]],
    ordered: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, ...]:
    """What ``run`` returns for every step, one after the other along the second axis. The first of its arrays is the
    ``(N, 1, K)`` forecast. Once its targets are ``ordered``, it is part of the past for the steps that follow."""
    _check_ahead(data, horizon)
    length = data.X.shape[1]
    path = _path(data.X, horizon)
    steps = []
    for t in range(horizon):
        now = slice(t, t + 1)
        ahead, init = (None if a is None else a[:, now] for a in (data.X_future, data.init))
        steps.append(run(Samples(path[:, t : t + length], X_future=ahead, init=init)))
        if t < horizon - 1:
            path[:, length + t, history] = ordered(steps[-1][0])[:, 0]
    return tuple(np.concatenate(parts, axis=1) for parts in zip(*steps))


def _check_ahead(data: Samples, horizon: int) -> None:
    if data.X_future is not None and data.X_future.shape[1] != horizon:
        raise ValueError(f"X_future must cover {horizon} steps, got {data.X_future.shape[1]}")


def _path(X: np.ndarray, horizon: int) -> np.ndarray:
    """The past of every window, and room for all steps but the last."""
    n, length, n_features = X.shape
    path = np.full((n, length + horizon - 1, n_features), np.nan, np.float32)
    path[:, :length] = X
    return path


def _continues(X: np.ndarray, y: np.ndarray, history: Sequence[int], stride: int) -> np.ndarray:
    """Which targets have the value that the next window has in its past, as far as both are known."""
    steps = min(stride, y.shape[1])
    from_end = X.shape[1] - stride
    later, own = X[1:, from_end : from_end + steps][:, :, list(history)], y[:-1, :steps]
    known = ~np.isnan(later) & ~np.isnan(own)
    return np.isclose(later[known], own[known], rtol=1e-4, atol=1e-6) if known.any() else np.ones(1, bool)


def _picked(data: Samples, window: np.ndarray, step: np.ndarray) -> Samples:
    """Everything but the past, for one step of a window each."""
    return Samples(data.X, *(None if a is None else a[window, step][:, None] for a in data[1:]))
