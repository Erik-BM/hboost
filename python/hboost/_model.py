"""The estimator: ``(N, T_in, F)`` windows in, ``(N, T_out, K)`` forecasts out."""

from __future__ import annotations

import functools
import inspect
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from . import _budget, _core, _device, _transform
from ._encode import Categorical, Encoders
from ._explain import Explanation, grouped
from ._scale import KINDS, Scaler
from ._windows import compact, overlap, without

_OBJECTIVES = ("l2", "l1", "huber", "mape", "quantile")
_GROW_POLICIES = ("leafwise", "symmetric")
_BASELINES = ("none", "last", "mean")
_STARTS = ("auto", "mean", "median", "mode", "zero")
_ORDERS = {"none": 0, "ascending": 1, "descending": -1}


class HBoost:
    """Gradient boosted trees over lookback windows, or over the rows of a plain table.

    Parameters
    ----------
    objective
        ``"l2"``, ``"l1"``, ``"huber"``, ``"mape"`` or ``"quantile"``. ``"mape"`` divides the absolute error
        by the size of the target, or by 1 for targets smaller than that.
    quantiles
        Increasing levels in (0, 1); required by ``"quantile"``.
    huber_delta
        Residual size at which the Huber loss turns linear.
    strategy
        ``"trajectory"`` grows one tree per round for the whole horizon, each leaf holding a ``(T_out, K)``
        trajectory. ``"step"`` treats every (window, step) pair as a row, which lets splits use the forecast
        step, step-aligned ``X_future`` and ``seasonal_lags``. ``"causal"`` grows one tree per step and
        round. Each step starts from the forecast of the step before and boosts what is left, so no step
        depends on a later one or its inputs.
    grow_policy
        ``"leafwise"`` always splits the leaf that gains the most. ``"symmetric"`` asks one question per level,
        the same for all leaves, except that leaves which it would leave too small stay whole.
    max_leaves, max_depth
        Limits on the size of a tree. A ``max_depth`` of 0 means none and a ``max_leaves`` of 0 leaves the
        size to ``max_depth``. Symmetric trees ignore ``max_leaves`` and are 6 levels deep unless
        ``max_depth`` is set.
    min_samples_leaf, min_leaf_weight
        Fewest rows and least sum of their weights in a leaf.
    lambda_l1, lambda_l2
        Penalties on the absolute and the squared value of a leaf. The first one sets leaves with little to
        say to zero.
    min_split_gain
        Loss that a split has to remove.
    max_bins
        Bins per input, at most 254, not counting the one for missing values.
    lags
        Raw lags available to splits, 0 being the last observed step. Default: all.
    rolling_windows, rolling_stats
        Trailing summaries offered next to raw lags. Statistics are ``"mean"``, ``"std"``, ``"min"``,
        ``"max"`` and ``"diff"`` (last minus first).
    seasonal_lags
        Seasons ``s`` for which a step sees the latest observation at its own phase (``strategy="step"``
        only).
    neighbors
        Steps on either side whose forecast from the previous round a step may look at, as ``n`` or
        ``(before, after)`` (``strategy="step"`` only). ``(n, 0)`` only looks back.
    extrapolate
        Let a leaf that reaches the outermost bin of an input continue as a straight line, up to twice as
        far beyond the bin's edge as the training data.
    linear_leaves
        Give every leaf a slope in the past or future input, among those it was split on, that fits best.
        Without ``extrapolate`` the line ends where the leaf's training data does. ``False`` keeps leaves
        constant.
    line_trim
        Fraction of a leaf's training rows, counted from either end of the input, for which its line stays
        flat, such as 0.01. The number of rows is rounded down. With 0 the line reaches the most extreme row,
        and a slope fitted to ordinary rows may carry a rare spike far beyond every target.
    monotone, monotone_future
        Inputs of ``X`` and ``X_future`` with which forecasts may only rise (1) or only fall (-1), as one
        entry per feature or ``{feature: direction}``. Every step and quantile obeys. In ``X`` this covers
        all lags of the feature and rules out its rolling ``"std"`` and ``"diff"``.
    baseline
        ``"none"``, ``"last"``, ``"mean"`` or ``("seasonal", s)``. Trees learn the deviation from this
        forecast, which lets the model follow levels it was not trained on.
    boost_from
        The constant that training starts from, for each target and, except with ``strategy="step"``, each
        step. ``"auto"`` takes the best one for the loss, such as the mean for ``"l2"`` and the median for
        ``"l1"``. ``"mean"``, ``"median"`` and ``"mode"``, the most frequent value, are those of the training
        targets, ``"zero"`` and any other number are the same everywhere. With a ``baseline`` it is a
        deviation from that. ``normalize`` only goes with the first three. A start far from the level of the
        targets takes more rounds to make up for.
    transform
        ``(function, inverse)``, for instance ``(np.arcsinh, np.sinh)``. The model learns the function of
        the target and of its own past in ``X``, and the inverse turns the forecast back. It comes before
        ``baseline`` and ``normalize``. Both functions take an array and return one of the same shape, and
        the first must rise with its input. The loss is that of the transformed target: with ``"l2"`` the
        forecast is no longer the mean, which matters for skewed targets, while a median or quantile stays
        one.
    normalize
        ``"none"``, or put every window on a common scale: subtract the center of each past feature, divide
        by its spread, and turn the forecast back. ``"mean"`` takes the mean and standard deviation,
        ``"median"`` the median and interquartile range, which a single spike does not move. Both numbers
        become inputs as well. Helps when level and spread drift. The loss keeps its original units. Not for
        ``"huber"``, ``"mape"`` or ``monotone``, and windows that overlap are no longer stored once.
    normalize_future
        ``{feature of X_future: feature of X}``, future inputs to put on the scale of a past feature, such
        as a load forecast on that of the load. Needs ``normalize``.
    categorical, categorical_future
        Features of ``X`` and ``X_future`` that hold category codes, as a list or as ``{feature:
        encoding}``. ``"fourier"``, the default, gives every category ``fourier_dim`` random Fourier
        features, ``"onehot"`` a column of its own, ``"ordinal"`` its rank and ``"count"`` its share of the
        training data. A function gets the sorted codes and returns a row of numbers for each. Categories
        that training did not see count as missing.
    fourier_dim
        Random Fourier features per categorical feature.
    missing
        A number that stands for a missing value in ``X``, ``X_future`` and ``y``, next to NaN; None if
        there is none. Infinite values always count as missing.
    target_features
        Input feature holding the history of each target, needed by ``baseline``, ``normalize`` and
        ``transform``. Defaults to ``0..K``.
    balance_targets
        Divide every target by its typical distance from the forecast that training starts from, so that
        targets in different units count the same, which matters most for ``"l2"``. Forecasts keep their
        units. Losses and ``huber_delta`` are then those of a target of average size. Default: whenever
        there are several targets, except for ``"mape"``, which has no need of it.
    target_order
        ``"ascending"`` if every target is at least as large as the one before it, ``"descending"`` if at
        most as large. Forecasts always come in that order. ``fit`` sorts the targets of a step that are not
        in order, along with their weights, so the first one stands for the smallest or largest. ``"none"``
        treats targets as unrelated.
    chain_targets
        With a ``target_order``, grow a tree per target in every round, each of which starts from the
        forecast of the target before and boosts what is left. ``False`` lets targets share their trees, as
        without an order, and only sorts them.
    nonnegative_gaps
        With a chain of targets, let trees only forecast a gap of zero or more to the target before, or a
        drop of zero or more if descending. Without it forecasts may cross during training and are sorted
        at the end.
    subsample, subsample_block
        Fraction of windows per tree, drawn in blocks of consecutive windows. The default block covers one
        horizon.
    bagging_temperature
        Weigh the blocks for every tree by random numbers ``(-ln u) ** bagging_temperature``. 1 gives the
        Bayesian bootstrap, 0 equal weights.
    colsample, colsample_split
        Fraction of the inputs drawn for every tree, and the fraction of those drawn again for every split
        or every level of a symmetric tree.
    colsample_gain
        Fraction of all inputs that a tree may split on in nine of ten rounds: three quarters of them those
        that gained the most so far, the others picked at random. Every tenth round looks at all inputs. A
        value such as 0.2 speeds up training on hundreds of lags. It chooses among the inputs that
        ``colsample`` drew, so it does nothing unless it is the smaller of the two.
    random_strength
        Noise added when splits are compared, relative to the spread of the gradients. It fades as the model
        grows.
    sketch_dim
        Gradient dimensions used to search splits (1, 2, 4, 8 or 16). Leaf values always use every output.
    early_stopping_rounds
        0 disables it. Without an ``eval_set``, the latest ``validation_fraction`` of the windows is held
        out and training windows whose targets overlap it are dropped.
    n_jobs
        Threads for training and forecasting; 0 or -1 uses all cores. The model does not depend on it.
    device
        ``"cuda"`` trains on an NVIDIA GPU, which pays off with many windows, and needs the package
        ``hboost-cuda``, which is not on PyPI yet. Its models can differ slightly from those of ``"cpu"``. Everything
        else, such as ``predict``, runs on the CPU and does not need the GPU.

    Attributes
    ----------
    feature_importances_
        Share of the total gain of every input feature: those of ``X``, over all lags, then those of
        ``X_future``. ``feature_importances()`` tells the lags apart.
    n_rounds_
        Number of boosting rounds kept.
    n_trees_
        Number of trees, which differs from ``n_rounds_`` for ``strategy="causal"`` and for a chain
        of targets.
    budget_params_
        The parameters that ``budget`` led to, None without one. ``set_params(**model.budget_params_)``
        repeats the training without a budget.
    """

    _kind = "HBoost"  # Whose files ``load`` reads.
    _labels = False  # Whether the targets are classes.
    _n_series: int | None = None  # Of which the targets are parts, one after the other.

    def __init__(
        self,
        *,
        objective: str = "l2",
        quantiles: Sequence[float] | None = None,
        huber_delta: float = 1.0,
        strategy: str = "trajectory",
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        grow_policy: str = "leafwise",
        max_leaves: int = 31,
        max_depth: int = 0,
        min_samples_leaf: int = 20,
        min_leaf_weight: float = 0.0,
        lambda_l1: float = 0.0,
        lambda_l2: float = 1.0,
        min_split_gain: float = 0.0,
        max_bins: int = 64,
        subsample: float = 1.0,
        subsample_block: int = 0,
        bagging_temperature: float = 0.0,
        colsample: float = 1.0,
        colsample_split: float = 1.0,
        colsample_gain: float = 1.0,
        random_strength: float = 0.0,
        sketch_dim: int = 4,
        lags: Sequence[int] | None = None,
        rolling_windows: Sequence[int] = (),
        rolling_stats: Sequence[str] = ("mean", "std"),
        seasonal_lags: Sequence[int] = (),
        neighbors: int | tuple[int, int] = 0,
        extrapolate: bool = False,
        linear_leaves: bool = True,
        line_trim: float = 0.0,
        monotone: Sequence[int] | Mapping[int, int] | None = None,
        monotone_future: Sequence[int] | Mapping[int, int] | None = None,
        baseline: str | tuple[str, int] = "none",
        boost_from: str | float = "auto",
        transform: _transform.Transform | None = None,
        normalize: str = "none",
        normalize_future: Mapping[int, int] | None = None,
        categorical: Categorical | None = None,
        categorical_future: Categorical | None = None,
        fourier_dim: int = 8,
        missing: float | None = -99999.0,
        target_features: Sequence[int] | None = None,
        balance_targets: bool | None = None,
        target_order: str = "none",
        chain_targets: bool = True,
        nonnegative_gaps: bool = False,
        early_stopping_rounds: int = 0,
        validation_fraction: float = 0.1,
        seed: int = 0,
        n_jobs: int = 0,
        device: str = "cpu",
    ) -> None:
        values = locals()
        for name in HBoost._defaults():
            setattr(self, name, values[name])

    @classmethod
    def _defaults(cls) -> dict[str, Any]:
        """Every parameter with its default."""
        signature = inspect.signature(HBoost.__init__).parameters
        return {name: p.default for name, p in signature.items() if name != "self"}

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self._defaults()}

    def set_params(self, **params: Any) -> HBoost:
        unknown = params.keys() - self._defaults().keys()
        if unknown:
            raise ValueError(f"unknown parameters: {', '.join(sorted(unknown))}")
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def __repr__(self) -> str:
        defaults = self._defaults()
        changed = {k: v for k, v in self.get_params().items() if _plain(v) != defaults[k]}
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in changed.items())})"

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        X_future: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, ...] | None = None,
        init_score: np.ndarray | None = None,
        budget: float | None = None,
        verbose: int = 0,
        callback: Callable[[int, float, float | None], Any] | None = None,
    ) -> HBoost:
        """Train on windows in time order.

        ``y`` is ``(N, T_out, K)``, or ``(N, T_out)`` for one target; NaN targets are ignored.
        ``X_future`` is ``(N, T_out, F_future)``. ``X`` may also be a table ``(N, F)`` with ``y`` as
        ``(N,)`` or ``(N, K)``: one row per sample, without a time axis.

        ``init_score`` is a forecast of every target to start from. It is laid out like ``y``, plus a last
        axis for ``quantiles``, and ``predict`` needs one too. The model then learns what it lacks and has
        no constant of its own.

        ``sample_weight`` is laid out like ``y`` and says how much every target counts, 0 being the same as a
        missing one. One number per window, ``(N,)``, counts for all targets of the window.

        ``eval_set`` is ``(X, y)``, optionally followed by ``X_future``, ``sample_weight`` and
        ``init_score``, with None for those left out.

        ``budget`` is how many seconds ``fit`` should take, such as 60. A short trial on the data tells how
        long a round takes. The number of rounds follows from it, and ``learning_rate`` changes so that its
        product with ``n_estimators`` stays the same. If there is time for few rounds only, ``subsample``
        shrinks as well, and the patience of early stopping grows as steps get smaller. Training ends sooner
        through early stopping or after 20 000 rounds, and later if preparing the data and the first few
        rounds already exceed the budget. The model depends on the speed of the machine;
        ``budget_params_`` holds the chosen parameters, which give the same model again.

        ``verbose=n`` prints the loss every ``n`` rounds, and ``callback(round, train_loss, eval_loss)`` may
        raise to abort.
        """
        end = None if budget is None else _budget.deadline(budget)
        core = _device.core(self.device)
        table = np.ndim(X) == 2
        X, y = _samples(X, "X", table, self.missing), np.asarray(y)
        if table and X_future is not None:
            raise ValueError("a table has no X_future; add its columns to X")
        if table and self.normalize != "none":
            raise ValueError("normalize needs windows with a past, not a table")
        code = None if self._labels else self.missing  # Classes come as their numbers.
        layout, squeeze = y.shape[1:], y.ndim == (1 if table else 2)
        y = _targets(y, table, code)
        init = self._starts(init_score, (len(y), *layout), y.shape)
        X_future = None if X_future is None else _windows(X_future, "X_future", self.missing)
        weight = _weights(sample_weight, (len(y), *layout), y.shape)
        _same_length(X=X, y=y, X_future=X_future)
        horizon, n_targets = y.shape[1:]
        params = self._core_params(n_targets)
        y, weight = self._ordered(y, weight)
        n_future = 0 if X_future is None else X_future.shape[2]
        sizes = [X.shape[2], n_future]
        params["monotone"] = _directions(self.monotone, X.shape[2], "monotone")
        params["monotone_future"] = _directions(self.monotone_future, n_future, "monotone_future")
        encoders = Encoders.fit(self, X, X_future)
        if encoders is not None:
            X, X_future = encoders.apply(X, X_future)
            for signs, a in (("monotone", X), ("monotone_future", X_future)):
                if params[signs]:
                    params[signs] += [0] * (a.shape[2] - len(params[signs]))
            n_future = 0 if X_future is None else X_future.shape[2]
        self._check_scaling(params["monotone"])
        if self.transform is not None:
            y = _transform.target(self.transform, y)
            X = _transform.history(self.transform, X, params["target_features"])

        train = slice(None)
        held_out = None
        if eval_set is not None:
            ex, ey, *rest = eval_set
            ex, ey = _samples(ex, "eval X", table, self.missing), np.asarray(ey)
            shape = ey.shape
            ey = _targets(ey, table, code)
            ef = rest[0] if rest else None
            ef = None if ef is None else _windows(ef, "eval X_future", self.missing)
            ew = _weights(rest[1] if len(rest) > 1 else None, shape, ey.shape)
            es = self._starts(rest[2] if len(rest) > 2 else None, shape, ey.shape)
            _same_length(X=ex, y=ey, X_future=ef)
            if ey.shape[1:] != y.shape[1:]:
                raise ValueError(f"eval y has shape {ey.shape}, expected (N, {horizon}, {n_targets})")
            ey, ew = self._ordered(ey, ew)
            if encoders is not None:
                ex, ef = encoders.apply(ex, ef)
            if self.transform is not None:
                ey = _transform.apply(self.transform[0], ey, "transform")
                ex = self._forward(ex, n_targets)
            held_out = (ex, ey, ef, ew, es)
        elif self.early_stopping_rounds:
            train, val = self._ordered_holdout(X, horizon)
            held_out = tuple(None if a is None else a[val] for a in (X, y, X_future, weight, init))
        fitted = tuple(None if a is None else a[train] for a in (X, y, X_future, weight, init))

        scaler, units = None, [1.0, 1.0]
        if self.normalize != "none":
            targets = params["target_features"]
            scaler = Scaler.fit(
                self.normalize,
                fitted[0],
                n_future,
                [] if self._labels else targets,
                self.normalize_future,
                "classes" if self._labels else self.objective,
                [] if encoders is None else encoders.encoded(),
            )
            fitted, units[0] = self._scaled(scaler, *fitted)
            if held_out is not None:
                held_out, units[1] = self._scaled(scaler, *held_out)
            if params["monotone_future"]:
                params["monotone_future"] += [0] * (2 * X.shape[2])

        train_set, eval_data = _pack(*fitted), None if held_out is None else _pack(*held_out)

        def train_core(changed: dict[str, Any], on_round: Callable[..., bool]) -> _core.Model:
            shape = (horizon, n_targets)
            return core.fit(
                json.dumps(params | changed), train_set, eval_data, *shape, self._threads(), on_round
            )

        chosen: dict[str, Any] = {}
        another = lambda: True  # noqa: E731
        if end is not None:
            setup, each = _budget.trial(train_core, end)
            chosen = _budget.choose(self, end - time.perf_counter() - setup, each)
            another = _budget.timer(end)

        history: dict[str, list[float]] = {"train": []}
        if held_out is not None:
            history["eval"] = []

        def on_round(round: int, train_loss: float, eval_loss: float | None) -> bool:
            train_loss *= units[0]
            history["train"].append(train_loss)
            if eval_loss is not None:
                eval_loss *= units[1]
                history["eval"].append(eval_loss)
            if verbose and round % verbose == 0:
                tail = "" if eval_loss is None else f"  eval {eval_loss:.6g}"
                print(f"[{round}] train {train_loss:.6g}{tail}")
            if callback is not None:
                callback(round, train_loss, eval_loss)
            return another()

        model = train_core(chosen, on_round)
        # One from the GPU is of another class. JSON keeps every number exactly.
        self._model = model if core is _core else _core.Model.from_json(model.to_json())
        if chosen:
            chosen["n_estimators"] = max(len(history["train"]), 1)
        self.budget_params_ = chosen or None
        self._encoders = encoders
        self._scaler = scaler
        self._squeeze = squeeze
        self._table = table
        self._sizes = sizes
        self._shape = (horizon, n_targets)
        self.evals_result_ = history
        self.n_trees_ = self._model.n_trees
        self.n_rounds_ = self._model.n_rounds
        self.n_train_ = len(fitted[0])
        self.n_validation_ = 0 if held_out is None else len(held_out[0])
        return self

    def predict(
        self,
        X: np.ndarray,
        *,
        X_future: np.ndarray | None = None,
        init_score: np.ndarray | None = None,
    ) -> np.ndarray:
        """Forecasts laid out like the training ``y``, plus a last axis for ``quantiles``. A model
        that was trained from an ``init_score`` needs one here too."""
        model = self._fitted()
        inputs, levels, full = self._prepared(X, X_future, init_score)
        out = model.predict(*inputs, self._threads()).reshape(*full, *self._last_axis())
        if levels is not None and not self._labels:
            out = self._scaler.restore(out, levels)
        if self.transform is not None:
            out = _transform.restore(self.transform, out)
        out = self._sorted(out)
        return out.reshape(self._outer(full) + out.shape[3:])

    def explain(
        self,
        X: np.ndarray,
        *,
        X_future: np.ndarray | None = None,
        init_score: np.ndarray | None = None,
        by: str = "feature",
    ) -> Explanation:
        """What every input adds to the forecasts that ``predict`` makes from the same arguments.

        The contributions are the Shapley values of the trees. ``base`` plus their sum is the forecast; with
        ``transform`` that holds for the transformed target, and for classes the sum is a score, whose softmax
        is the probability. ``by="feature"`` has one contribution for every feature of ``X`` and then of
        ``X_future``, and ``by="lag"`` one for every entry of ``feature_importances()``, in that order but
        without the forecast step. The latter can take much memory, so pass few windows at a time.

        ``importance()`` of the result averages the size of the contributions over the windows, for every step
        of the horizon.
        """
        model = self._fitted()
        named, groups = grouped(self.feature_importances(), self._sizes, by)
        inputs, levels, full = self._prepared(X, X_future, init_score)
        got = model.explain(*inputs, groups, len(named), self._threads())
        shape = (*full, *self._last_axis())
        base, forecast = (a.reshape(shape) for a in got[::2])
        values = got[1].reshape(*shape, len(named))
        if levels is not None and not self._labels:
            scale = levels[1][:, self._scaler.targets]
            values *= scale.reshape(len(scale), 1, -1, *[1] * (values.ndim - 3)).astype(np.float32)
            base, forecast = (self._scaler.restore(a, levels) for a in (base, forecast))
        if self.nonnegative_gaps:
            gap = forecast - base - values.sum(axis=-1)
            named, values = [*named, {"kind": "gap"}], np.concatenate([values, gap[..., None]], axis=-1)
        sign = _ORDERS[self.target_order]
        # ``predict`` sorts the targets, so what belongs to them moves along. With ``nonnegative_gaps`` they are
        # in order, and only rounding could swap those that are equal.
        if sign and not self.nonnegative_gaps:
            order = np.argsort(sign * forecast, axis=2, kind="stable")
            base = np.take_along_axis(base, order, axis=2)
            values = np.take_along_axis(values, order[..., None], axis=2)
        outer = self._outer(full) + base.shape[3:]
        return Explanation(base.reshape(outer), values.reshape(*outer, len(named)), named)

    def _prepared(self, X: np.ndarray, X_future: np.ndarray | None, init_score: np.ndarray | None) -> tuple:
        """What the core needs for a forecast, the center and scale of every window if the model normalises,
        and the ``(N, T_out, K)`` shape of the forecast."""
        X = _samples(X, "X", self._table, self.missing)
        full = (len(X), *self._shape)
        init = self._starts(init_score, self._outer(full), full)
        X_future = None if X_future is None else _windows(X_future, "X_future", self.missing)
        _same_length(X=X, X_future=X_future)
        if self._encoders is not None:
            X, X_future = self._encoders.apply(X, X_future)
        if self.transform is not None:
            X = self._forward(X, self._shape[1])
        scaler, levels = self._scaler, None
        if scaler is not None:
            levels = scaler.levels(X)
            X, X_future = self._scaled_inputs(scaler, levels, X, X_future, self._shape[0])
            if init is not None and not self._labels:
                init = scaler.shrink(init, levels)
        ahead = None if X_future is None else compact(X_future)
        return (compact(X), ahead, None if init is None else _flat(init)), levels, full

    def _outer(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        """How ``(N, T_out, K)`` targets look to the user."""
        n, horizon, n_targets = shape
        steps = () if self._table else (horizon,)
        return (n, *steps) if self._squeeze else (n, *steps, n_targets)

    def _starts(self, given: Any, outer: tuple[int, ...], inner: tuple[int, ...]) -> np.ndarray | None:
        """``init_score`` with all axes, on the scale of the transformed target."""
        if given is None:
            return None
        given, last = np.asarray(given, float), tuple(self._last_axis())
        if given.shape != outer + last:
            raise ValueError(f"init_score has shape {given.shape}, expected {outer + last}")
        if self.transform is not None:
            given = _transform.apply(self.transform[0], given, "transform")
        return self._sorted(given.reshape(inner + last))

    def _sorted(self, forecast: np.ndarray) -> np.ndarray:
        """``(N, T_out, K, ...)`` forecasts with their targets in order."""
        sign = _ORDERS[self.target_order]
        return sign * np.sort(sign * forecast, axis=2) if sign else forecast

    def _ordered(self, y: np.ndarray, weight: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        """Targets in order, and their weights. Those that are missing or have no weight keep their place."""
        sign = _ORDERS[self.target_order]
        if not sign:
            return y, weight
        gone = np.isnan(y) if weight is None else np.isnan(y) | (weight == 0)
        source = np.argsort(np.where(gone, np.inf, sign * y), axis=2, kind="stable")
        place = np.argsort(gone, axis=2, kind="stable")

        def move(a: np.ndarray) -> np.ndarray:
            out = np.array(a)
            np.put_along_axis(out, place, np.take_along_axis(a, source, axis=2), axis=2)
            return out

        return move(y), None if weight is None else move(weight)

    def _threads(self) -> int:
        if self.n_jobs < -1:
            raise ValueError(
                f"n_jobs must be a number of threads, or 0 or -1 for all cores, got {self.n_jobs}"
            )
        return max(int(self.n_jobs), 0)

    @property
    def feature_importances_(self) -> np.ndarray:
        if not hasattr(self, "_sizes"):  # An AttributeError, as ``hasattr`` expects.
            raise AttributeError("this HBoost is not fitted yet")
        gain = np.zeros(sum(self._sizes))
        for item in self.feature_importances():
            if "feature" in item:
                ahead = item["kind"].startswith("future")
                gain[item["feature"] + (self._sizes[0] if ahead else 0)] += item["gain"]
        return gain / (gain.sum() or 1.0)

    def feature_importances(self) -> list[dict[str, Any]]:
        """Total gain and number of splits per split feature, largest gain first."""
        found = json.loads(self._fitted().importance_json())
        encoders, scaler = self._encoders, self._scaler
        for i, item in enumerate(found if scaler is not None else []):
            level = item["feature"] - scaler.n_future if item["kind"].startswith("future") else -1
            if level >= 0:  # Added by ``normalize``.
                stat, feature = divmod(level, len(scaler.spread))
                own = dict(kind="level", feature=feature, stat=("center", "spread")[stat])
                found[i] = own | {k: item[k] for k in ("gain", "splits")}
        for item in found if encoders is not None else []:
            if "feature" in item:
                ahead = item["kind"].startswith("future")
                item["feature"], number = encoders.source(item["feature"], ahead)
                if number is not None:
                    item["encoding"] = number
        return found

    def save(self, path: str | Path) -> None:
        """Write the parameters and trees to a JSON file. It cannot hold the functions of
        ``transform``, which ``load`` therefore needs again."""
        self._fitted()
        Path(path).write_text(json.dumps(self._state(), default=_plain))

    @classmethod
    def load(cls, path: str | Path, *, transform: _transform.Transform | None = None) -> HBoost:
        """Read a saved model. ``transform`` is needed again if the model had one."""
        state = json.loads(Path(path).read_text())
        kinds = {"thresholds": "HBoostExceedance", "classes_": "HBoostClassifier"}
        kind = next((kind for name, kind in kinds.items() if name in state), "HBoost")
        if kind != cls._kind:
            raise ValueError(f"this file holds another kind of model; read it with {kind}.load")
        return cls._from_state(state, transform)

    def _state(self) -> dict[str, Any]:
        """What a JSON file holds; of functions only that there is one."""
        return self.__getstate__() | {
            "transform": None if self.transform is None else True,
            "categorical": _named(self.categorical),
            "categorical_future": _named(self.categorical_future),
        }

    @classmethod
    def _from_state(cls, state: dict[str, Any], transform: _transform.Transform | None = None) -> HBoost:
        if state["transform"] and transform is None:
            raise ValueError(
                "this model was saved with a transform; pass transform=(function, inverse) again"
            )
        if transform is not None and not state["transform"]:
            raise ValueError("this model was saved without a transform")
        state["transform"] = transform
        for name in cls._defaults().keys() & state.keys():
            value = state[name]
            if isinstance(value, list):  # JSON has no tuples,
                state[name] = tuple(value)
            elif isinstance(value, dict):  # nor integer keys.
                state[name] = {int(k): v for k, v in value.items()}
        model = cls.__new__(cls)
        model.__setstate__(state)
        return model

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if "_model" in state:
            state["_model"] = state["_model"].to_json()
        if state.get("_scaler") is not None:
            state["_scaler"] = asdict(state["_scaler"])
        if state.get("_encoders") is not None:
            state["_encoders"] = asdict(state["_encoders"])
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Models from before these parameters took every number as it is.
        new = {"missing": None, "balance_targets": False, "target_order": "none"}
        new |= {"chain_targets": True, "nonnegative_gaps": False, "line_trim": 0.0, "device": "cpu"}
        state = new | {"boost_from": self._defaults()["boost_from"]} | state
        if "_model" in state:
            state["_model"] = _core.Model.from_json(state["_model"])
        if state.get("_scaler") is not None:
            state["_scaler"] = Scaler(**state["_scaler"])
        if state.get("_encoders") is not None:
            state["_encoders"] = Encoders(**state["_encoders"])
        self.__dict__.update(state)

    def _forward(self, X: np.ndarray, n_targets: int = 1) -> np.ndarray:
        own = range(n_targets) if self.target_features is None else self.target_features
        return _transform.history(self.transform, X, [int(f) for f in own])

    def _check_scaling(self, monotone: list[int]) -> None:
        if self.normalize not in KINDS:
            raise ValueError(f"normalize must be one of {KINDS}, got {self.normalize!r}")
        if self.normalize != "none" and any(monotone):
            raise ValueError("normalize rules out monotone: each past value also moves its window's scale")
        if self.normalize_future and self.normalize == "none":
            raise ValueError("normalize_future needs normalize")

    def _scaled_inputs(self, scaler, levels, X, X_future, horizon):
        ahead = scaler.ahead(X_future, levels, horizon)
        return scaler.past(X, levels), scaler.with_levels(ahead, levels, horizon, self.strategy == "step")

    def _scaled(self, scaler, X, y, X_future, weight, init):
        levels = scaler.levels(X)
        X, X_future = self._scaled_inputs(scaler, levels, X, X_future, y.shape[1])
        if self._labels:
            return (X, y, X_future, weight, init), 1.0
        weight, unit = scaler.weigh(weight, y, levels)
        init = None if init is None else scaler.shrink(init, levels)
        return (X, scaler.shrink(y, levels), X_future, weight, init), unit

    def _fitted(self) -> _core.Model:
        if not hasattr(self, "_model"):
            raise ValueError("this HBoost is not fitted yet")
        return self._model

    def _ordered_holdout(self, X: np.ndarray, horizon: int) -> tuple[slice, slice]:
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")
        n, gap = len(X), overlap(X, horizon)
        start = n - max(1, round(n * self.validation_fraction))
        if start - gap < 1:
            raise ValueError(
                f"{n} windows are too few to hold out {n - start} and drop {gap} overlapping ones; "
                "pass eval_set instead"
            )
        return slice(0, start - gap), slice(start, n)

    def _last_axis(self) -> list[int]:
        """What a forecast has beyond ``(N, T_out, K)``."""
        return [len(self.quantiles)] if self.objective == "quantile" else []

    def _core_objective(self) -> Any:
        if self.objective not in _OBJECTIVES:
            raise ValueError(f"objective must be one of {_OBJECTIVES}, got {self.objective!r}")
        objective: Any = self.objective
        if objective == "quantile":
            if self.quantiles is None or len(self.quantiles) == 0:
                raise ValueError("objective 'quantile' needs quantiles, e.g. [0.1, 0.5, 0.9]")
            objective = {"quantile": [float(q) for q in self.quantiles]}
        elif objective == "huber":
            objective = {"huber": float(self.huber_delta)}
        return objective

    def _core_start(self) -> Any:
        transform = self.transform if self.baseline == "none" else None  # A deviation is on its scale.
        start = constant(self.boost_from, self.normalize, transform)
        return start if isinstance(start, str) else {"value": start}

    def _core_params(self, n_targets: int) -> dict[str, Any]:
        objective = self._core_objective()
        baseline: Any = self.baseline
        if isinstance(baseline, (tuple, list)) and len(baseline) == 2 and baseline[0] == "seasonal":
            baseline = {"seasonal": int(baseline[1])}
        elif baseline not in _BASELINES:
            raise ValueError(f"baseline must be one of {_BASELINES} or ('seasonal', s), got {baseline!r}")
        if self.grow_policy not in _GROW_POLICIES:
            raise ValueError(f"grow_policy must be one of {_GROW_POLICIES}, got {self.grow_policy!r}")
        neighbors = (self.neighbors,) * 2 if np.ndim(self.neighbors) == 0 else tuple(self.neighbors)
        if len(neighbors) != 2 or min(neighbors) < 0:
            raise ValueError(f"neighbors must be n or (before, after), got {self.neighbors!r}")
        targets = range(n_targets) if self.target_features is None else self.target_features
        if self.target_order not in _ORDERS:
            raise ValueError(f"target_order must be one of {tuple(_ORDERS)}, got {self.target_order!r}")
        order = _ORDERS[self.target_order]
        chain = bool(order and self.chain_targets)
        if self.nonnegative_gaps and not chain:
            raise ValueError("nonnegative_gaps needs a target_order and chain_targets=True")
        if self.nonnegative_gaps and self.normalize != "none" and len(set(targets)) > 1:
            raise ValueError(
                "nonnegative_gaps with normalize needs all targets on one scale; "
                f"name the same feature for each, such as target_features={[int(targets[0])] * n_targets}"
            )
        n_series = self._n_series or n_targets
        balance = self.balance_targets
        if balance is None:
            balance = n_series > 1 and not self._labels and self.objective != "mape"

        same = (
            "strategy n_estimators learning_rate grow_policy max_leaves max_depth min_samples_leaf "
            "min_leaf_weight lambda_l1 lambda_l2 min_split_gain max_bins subsample subsample_block "
            "bagging_temperature colsample colsample_split colsample_gain random_strength sketch_dim "
            "early_stopping_rounds seed extrapolate linear_leaves line_trim"
        ).split()
        params = {name: _plain(getattr(self, name)) for name in same}
        return params | {
            "objective": objective,
            "baseline": baseline,
            "boost_from": self._core_start(),
            "target_features": [int(f) for f in targets],
            "balance": n_series if balance else 0,
            "chain": chain,
            "gap_sign": order if self.nonnegative_gaps else 0,
            "lags": None if self.lags is None else sorted({int(v) for v in self.lags}),
            "rolling_windows": [int(v) for v in self.rolling_windows],
            "rolling_stats": list(self.rolling_stats),
            "seasonal_lags": [int(v) for v in self.seasonal_lags],
            "neighbors": [int(v) for v in neighbors],
        }


def constant(boost_from: Any, normalize: str, transform: _transform.Transform | None) -> str | float:
    """``boost_from`` on the scale that the trees learn: the name of a statistic, or a number."""
    number = isinstance(boost_from, Real) and not isinstance(boost_from, bool) and np.isfinite(boost_from)
    if not number and not (isinstance(boost_from, str) and boost_from in _STARTS):
        raise ValueError(f"boost_from must be one of {_STARTS} or a number, got {boost_from!r}")
    if normalize != "none" and (number or boost_from in ("mode", "zero")):
        raise ValueError(
            f"normalize moves every window by another amount, so boost_from={boost_from!r} is no constant "
            "there; use 'auto', 'mean' or 'median', or pass init_score"
        )
    if not number and boost_from != "zero":
        return boost_from
    value = 0.0 if boost_from == "zero" else float(boost_from)
    return value if transform is None else float(_transform.apply(transform[0], np.array([value]), "transform")[0])


def _keeps_state_on_error(fit: Callable) -> Callable:
    """For a ``fit`` that sets attributes before it is done: if it fails, the model stays as it was."""

    @functools.wraps(fit)
    def wrapped(model: Any, *args: Any, **kwargs: Any) -> Any:
        before = model.__dict__.copy()
        try:
            return fit(model, *args, **kwargs)
        except BaseException:  # Ctrl-C too.
            model.__dict__.clear()
            model.__dict__.update(before)
            raise

    return wrapped


def _directions(given: Any, n_features: int, name: str) -> list[int]:
    """One of -1, 0 and 1 per feature; empty without constraints."""
    if given is None:
        return []
    if isinstance(given, Mapping):
        if any(not 0 <= f < n_features for f in given):
            raise ValueError(f"{name} names features {sorted(given)}, but there are {n_features}")
        given = [given.get(f, 0) for f in range(n_features)]
    given = [int(v) for v in given]
    if len(given) != n_features or not set(given) <= {-1, 0, 1}:
        raise ValueError(f"{name} needs -1, 0 or 1 for each of {n_features} features, got {given}")
    return given


def _named(categorical: Categorical | None) -> Any:
    """Without functions, whose results the fitted tables hold."""
    if not isinstance(categorical, Mapping):
        return categorical
    return {f: "custom" if callable(how) else how for f, how in categorical.items()}


def _plain(v: Any) -> Any:
    """NumPy scalars and arrays as JSON-ready values."""
    return v.tolist() if isinstance(v, (np.generic, np.ndarray)) else v


def _windows(a: np.ndarray, name: str, missing: float | None) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim != 3 or 0 in a.shape:
        raise ValueError(f"{name} must be a non-empty (samples, time, features) array, got {a.shape}")
    return without(a, missing)


def _samples(a: np.ndarray, name: str, table: bool, missing: float | None) -> np.ndarray:
    """Windows; the rows of a table become windows of one step."""
    a = np.asarray(a)
    if table != (a.ndim == 2):
        kind = "a (samples, features) table" if table else "(samples, time, features) windows, not a table"
        raise ValueError(f"{name} must be {kind}, got {a.shape}")
    return _windows(a[:, None] if table else a, name, missing)


def _targets(y: np.ndarray, table: bool, missing: float | None) -> np.ndarray:
    shape = y.shape
    if table and y.ndim == 3:
        raise ValueError(f"X must be (samples, time, features) windows for y of shape {shape}, not a table")
    if table:
        y = y[:, None] if y.ndim in (1, 2) else np.empty(0)
    if y.ndim == 2:
        y = y[:, :, None]
    if y.ndim != 3 or 0 in y.shape:
        want = "(samples[, targets])" if table else "(samples, horizon[, targets])"
        raise ValueError(f"y must have shape {want}, got {shape}")
    return without(y, missing)


def _weights(given: Any, outer: tuple[int, ...], inner: tuple[int, ...]) -> np.ndarray | None:
    """One weight per target of shape ``inner``, which the user knows as ``outer``."""
    if given is None:
        return None
    given = np.asarray(given, float)
    if given.shape == outer:
        return given.reshape(inner)
    if given.shape == outer[:1]:
        return np.broadcast_to(given.reshape(-1, 1, 1), inner)
    raise ValueError(
        f"sample_weight has shape {given.shape}, expected {outer} like y, or {outer[:1]} for one per window"
    )


def _same_length(**arrays: np.ndarray | None) -> None:
    sizes = {k: len(v) for k, v in arrays.items() if v is not None}
    if len(set(sizes.values())) > 1:
        raise ValueError(f"arrays differ in number of samples: {sizes}")


def _flat(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32).reshape(-1)


def _pack(X, y, X_future, weight, init):
    return (
        compact(X),
        None if X_future is None else compact(X_future),
        _flat(y),
        None if weight is None else _flat(weight),
        None if init is None else _flat(init),
    )
