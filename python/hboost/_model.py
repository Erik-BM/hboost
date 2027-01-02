"""The estimator: ``(N, T_in, F)`` windows in, ``(N, T_out, K)`` forecasts out."""

from __future__ import annotations

import functools
import inspect
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from ._calibrate import class_factors, quantile_shifts
from . import _budget, _core, _device, _recursive, _transform
from ._bid import SCALE
from ._encode import Categorical, Encoders
from ._explain import Explanation, grouped
from ._prepare import Samples, fit_scaler, flat, read, same_length, samples, scaled, translated, windows
from ._scale import KINDS, Levels, Scaler

_OBJECTIVES = ("l2", "l1", "huber", "mape", "quantile", "bid")
_STRATEGIES = ("trajectory", "step", "causal", "recursive")
_GROW_POLICIES = ("leafwise", "symmetric")
_BASELINES = ("none", "last", "mean")
_STARTS = ("auto", "mean", "median", "mode", "zero")
_ORDERS = {"none": 0, "ascending": 1, "descending": -1}
# Parameters that cannot change what ``fit`` does with the data before the first tree. Any other one, also one added
# later, makes ``tune(..., reuse=True)`` prepare again. ``early_stopping_rounds`` is not one, see ``_key``.
_FREE = frozenset(
    (
        "n_estimators learning_rate grow_policy max_leaves max_depth min_samples_leaf min_leaf_weight lambda_l1 "
        "lambda_l2 min_split_gain subsample bagging_temperature colsample colsample_split colsample_gain "
        "random_strength sketch_dim line_trim drop_rate max_drop early_stopping_per_output tol rounds_per_output n_jobs"
    ).split()
)


@dataclass
class _Ready:
    """The data as the core prepared it, and what ``fit`` found on the way there."""

    core: Any  # What ``core.fit`` trains from.
    encoders: Encoders | None
    scaler: Scaler | None
    units: list[float]  # Between the losses of the training and evaluation data and those in units of the target.
    counts: list[int]  # Windows to train on and to stop on.
    widths: list[int]  # Features of ``X`` and ``X_future`` as the trees see them.


class _Reuse:
    """The latest preparation of one split. Only for fits that get the same data and the same arguments."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.key: tuple | None = None
        self.ready: _Ready | None = None

    def get(self, key: tuple, prepare: Callable[[], _Ready]) -> _Ready:
        if self.ready is None or key != self.key:
            self.clear()  # First, so that two never exist at once.
            self.ready, self.key = prepare(), key
        return self.ready


def _key(model: HBoost) -> tuple:
    """The parameters that preparation may depend on, as they are now."""
    params = model.get_params()
    # Only whether it holds windows out matters, and its size grows with smaller steps in ``tune``.
    params["early_stopping_rounds"] = bool(params["early_stopping_rounds"])
    return tuple((name, _frozen(value)) for name, value in params.items() if name not in _FREE)


def _frozen(value: Any) -> Any:
    """A copy that ``==`` compares as a whole. Functions are equal only to themselves."""
    if hasattr(value, "__array__"):
        value = np.asarray(value).tolist()
    if isinstance(value, Mapping):
        return dict, tuple((k, _frozen(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return type(value), tuple(_frozen(v) for v in value)
    return type(value), value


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


class HBoost:
    """Gradient boosted trees over lookback windows, or over the rows of a plain table.

    Parameters
    ----------
    objective
        ``"l2"``, ``"l1"``, ``"huber"``, ``"mape"``, ``"quantile"`` or ``"bid"``. ``"mape"`` divides the absolute
        error by the size of the target, or by 1 for targets smaller than that. ``"bid"`` is for offers that are
        paid what they ask: a target is the highest price that would have been accepted, and the forecast is the
        bid that earns the most on average, a bid above the threshold earning nothing. Prices below 0.01 count as
        0.01. The loss is minus the revenue, with the acceptance smoothed.
    quantiles
        Increasing levels in (0, 1); required by ``"quantile"``.
    huber_delta
        Residual size at which the Huber loss turns linear.
    bid_smoothing
        For ``"bid"``, the width of the sigmoid that stands for the acceptance of a bid, relative to its price.
        It must be between 0 and 1, both excluded; 0.1 to 0.2 is a good range.
    strategy
        ``"trajectory"`` grows one tree per round for the whole horizon, each leaf holding a ``(T_out, K)``
        trajectory. ``"step"`` treats every (window, step) pair as a row, which lets splits use the forecast
        step, step-aligned ``X_future`` and ``seasonal_lags``. ``"causal"`` grows one tree per step and
        round. Each step starts from the forecast of the step before and boosts what is left, so no step
        depends on a later one or its inputs. ``"recursive"`` trains one model of the next step, whose
        forecasts take the place of the past for the steps that follow. The other features of ``X`` are missing
        there. The losses and early stopping are those of one step, and ``normalize`` scales the past anew for
        every step. Not for ``"quantile"``, classes, tables, ``Thief`` or ``Ensembler``.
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
        targets takes more rounds to make up for. For ``"bid"`` a number is a price, but with a ``baseline`` it
        is added to the logarithm of the multiple of that, and ``"zero"`` bids the price of the ``baseline``, or 1
        without one. With an ``init_score`` only ``"auto"`` is allowed, which for ``"bid"`` takes the multiple of
        it that earns the most.
    transform
        ``(function, inverse)``, for instance ``(np.arcsinh, np.sinh)``. The model learns the function of
        the target and of its own past in ``X``, and the inverse turns the forecast back. It comes before
        ``baseline`` and ``normalize``. Both functions take an array and return one of the same shape, and
        the first must rise with its input. The loss is that of the transformed target: with ``"l2"`` the
        forecast is no longer the mean, which matters for skewed targets, while a median or quantile stays
        one. ``"bid"`` takes the logarithm of the price itself and refuses a ``transform``.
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
        there are several targets, except for ``"mape"``, which has no need of it, and ``"bid"``, which refuses it.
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
        horizon. With ``strategy="recursive"`` these are windows of one step.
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
        Gradient dimensions used to search splits: 1, 2, 4, 8, 16 or ``"auto"``, which is 8 for trees of up
        to 8 outputs, so that their splits are searched exactly, and 4 for trees with more. The outputs of a tree
        are the quantiles or classes of every target, and with ``strategy="trajectory"`` of every step. Leaf
        values always use every output.
    drop_rate
        Dropout of trees (DART), in [0, 1). The trees of every round are fitted without a random share of the
        earlier rounds, each left out with this chance, so that later trees lean less on particular ones. The new
        and the left-out trees are then scaled down to share what they both explain. 0 disables it. Training
        takes longer, and ``neighbors``,
        ``nonnegative_gaps`` and ``early_stopping_per_output`` rule it out.
    max_drop
        The most rounds left out at once; 0 means no limit.
    early_stopping_rounds
        0 disables it. Without an ``eval_set``, the latest ``validation_fraction`` of the windows is held
        out and training windows whose targets overlap it are dropped.
    rounds_per_output
        The rounds of every output, of shape ``(n_targets, n_quantiles)``, with a last axis of 1 without
        ``quantiles``, such as ``best_rounds_`` of another model. Training takes the largest of them, at most
        ``n_estimators``, and after its own rounds the trees add nothing to an output. With the rounds that
        ``early_stopping_per_output`` found, training on the same data gives the same model again. It cannot
        be used with ``early_stopping_rounds``, ``budget``, ``neighbors``, a chain of targets or ``drop_rate``.
    tol
        With ``early_stopping_rounds``, a round only counts as the best one if it lowers the loss or metric on the
        evaluation data by more than this, in the units of ``evals_result_["eval"]``. Training stops, and the model
        is cut, by the last round that did.
    early_stopping_per_output
        With ``early_stopping_rounds``, every target and quantile stops at its own best round, judged by its
        loss over the whole horizon; the classes of a target stop together. Training goes on while any of them
        improves. The trees are those of ordinary training, and after its best round they add nothing to an
        output. It cannot be used with ``neighbors`` or with a chain of targets.
    eval_metric
        What early stopping watches on the evaluation data, instead of the loss; training still minimises
        ``objective``. ``"mae"``, ``"mse"``, ``"rmse"``, ``"mape"``, ``"smape"`` or ``"wape"``; ``"pinball"``
        or ``"crps"`` for quantiles; ``"log_loss"``, ``"brier"`` or ``"error_rate"`` for classes, the first two
        also for thresholds. It is measured as ``tune`` does: on forecasts in the units of the target, as
        ``predict`` gives them before ``calibrate`` shifts them, with ``sample_weight`` as the only weights.
        ``evals_result_["eval"]`` then holds it. Not with ``transform``, ``strategy="recursive"`` or
        ``objective="bid"``. None, the default, watches the loss.
    n_jobs
        Threads for training and forecasting; 0 or -1 uses all cores. The model does not depend on it.
    device
        ``"cpu"``, or NVIDIA GPUs, which pay off with many windows and need ``pip install "hboost[cuda]"``:
        ``"cuda"`` is the first one, ``"cuda:1"`` the second, ``"cuda:0,1"`` both together and ``"cuda:all"``
        every one. Several GPUs split the windows of one ``fit``, each holding its own share. Models from
        GPUs can differ slightly from those of ``"cpu"``, and from those of another number of GPUs.
        Everything else, such as ``predict``, runs on the CPU and does not need a GPU.

    Attributes
    ----------
    feature_importances_
        Share of the total gain of every input feature: those of ``X``, over all lags, then those of
        ``X_future``. ``feature_importances()`` tells the lags apart.
    n_rounds_
        Number of boosting rounds kept.
    best_rounds_
        With ``early_stopping_per_output`` or ``rounds_per_output``, the number of rounds behind every output,
        of shape ``(n_targets, n_quantiles)``, with a last axis of 1 for classes. None without them.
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
    _reuse: _Reuse | None = None  # Set by ``tune(..., reuse=True)`` on the models of its trials.

    def __init__(
        self,
        *,
        objective: str = "l2",
        quantiles: Sequence[float] | None = None,
        huber_delta: float = 1.0,
        bid_smoothing: float = 0.15,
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
        sketch_dim: int | str = "auto",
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
        drop_rate: float = 0.0,
        max_drop: int = 50,
        early_stopping_rounds: int = 0,
        tol: float = 0.0,
        early_stopping_per_output: bool = False,
        rounds_per_output: Any = None,
        eval_metric: str | None = None,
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

    @_keeps_state_on_error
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
        calibrate: int = 0,
    ) -> HBoost:
        """Train on windows in time order.

        ``y`` is ``(N, T_out, K)``, or ``(N, T_out)`` for one target; NaN targets are ignored.
        ``X_future`` is ``(N, T_out, F_future)``. ``X`` may also be a table ``(N, F)`` with ``y`` as
        ``(N,)`` or ``(N, K)``: one row per sample, without a time axis.

        ``init_score`` is a forecast of every target to start from. It is laid out like ``y``, plus a last
        axis for ``quantiles``, and ``predict`` needs one too. The model then learns what it lacks and has
        no constant of its own. For ``"bid"`` it is the reference price, and the model does have a constant: the
        multiple of that price which earns the most.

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
        raise to abort. With ``eval_metric``, ``eval_loss`` is the metric.

        ``calibrate=n`` holds out the latest ``n`` windows, after those of early stopping, and corrects later
        forecasts by what was seen there: every quantile of a target is shifted by that quantile of its errors,
        and the probabilities of classes are rescaled until their mean is the share of each class. The
        correction is that of all steps together and stays fixed until the next ``fit``. It needs
        ``objective="quantile"`` or a model of classes. ``n`` is a number such as 90, not True.
        """
        end = None if budget is None else _budget.deadline(budget)
        core = _device.core(self.device)
        gpus = _device.gpus(self.device)
        table = np.ndim(X) == 2
        if table and X_future is not None:
            raise ValueError("a table has no X_future; add its columns to X")
        if table and self.normalize != "none":
            raise ValueError("normalize needs windows with a past, not a table")
        squeeze = np.ndim(y) == (1 if table else 2)
        if self.rounds_per_output is not None and budget is not None:
            raise ValueError("rounds_per_output fixes the number of rounds, so it takes no budget")
        if isinstance(calibrate, (bool, np.bool_)):  # True would hold out a single window.
            raise ValueError(f"calibrate must be a number of windows, such as 90, not {calibrate}")
        if calibrate < 0 or calibrate != int(calibrate):
            raise ValueError(f"calibrate must be a number of windows, got {calibrate}")
        if calibrate and not (self._labels or self.objective == "quantile"):
            raise ValueError("calibrate needs objective='quantile' or a model of classes")
        data = self._read(table, "", X, y, X_future, sample_weight, init_score)
        horizon, n_targets = data.y.shape[1:]
        latest = None
        if calibrate:
            data, latest = data.hold_out_last(int(calibrate))
        params = self._core_params(n_targets)
        self._check_metric()
        history = params["target_features"]
        recursive = self.strategy == "recursive"
        if recursive:
            _recursive.check(self, data, history, table)
            # To the core, a window of one step is a whole trajectory. A block still covers a horizon.
            params |= {"strategy": "trajectory", "subsample_block": self.subsample_block or horizon}
        sizes = [a.shape[2] if a is not None else 0 for a in (data.X, data.X_future)]
        params["monotone"] = _directions(self.monotone, sizes[0], "monotone")
        params["monotone_future"] = _directions(self.monotone_future, sizes[1], "monotone_future")
        self._check_scaling(params["monotone"])
        if recursive:
            _recursive.check_monotone(params["monotone"], params["monotone_future"], history)
        def prepare() -> _Ready:
            given = (X, y, X_future, sample_weight)
            return self._prepare_inputs(core, params, data, given, eval_set, table, history, horizon, n_targets)

        # Once: a budget trains twice, and what it changes does not shape the bins.
        ready = prepare() if self._reuse is None else self._reuse.get(_key(self), prepare)
        encoders, scaler, units, counts = ready.encoders, ready.scaler, ready.units, ready.counts
        # Encoding and scaling add features, which are free to move the forecast either way.
        for signs, width in zip(("monotone", "monotone_future"), ready.widths):
            if params[signs]:
                params[signs] += [0] * (width - len(params[signs]))

        def train_core(changed: dict[str, Any], on_round: Callable[..., bool]) -> _core.Model:
            # The core compares losses in its own units, and ``tol`` is in those of ``evals_result_``.
            settings = params | {"tol": params["tol"] / units[1]} | changed
            args = (json.dumps(settings), ready.core, self._threads(), on_round)
            return core.fit(*args) if gpus is None else core.fit(*args, gpus)

        chosen: dict[str, Any] = {}
        another = lambda: True  # noqa: E731
        if end is not None:
            setup, each = _budget.trial(train_core, end)
            chosen = _budget.choose(self, end - time.perf_counter() - setup, each)
            another = _budget.timer(end)

        losses: dict[str, list[float]] = {"train": []}
        if counts[1]:
            losses["eval"] = []

        def on_round(round: int, train_loss: float, eval_loss: float | None) -> bool:
            train_loss *= units[0]
            losses["train"].append(train_loss)
            if eval_loss is not None:
                eval_loss *= units[1]
                losses["eval"].append(eval_loss)
            if verbose and round % verbose == 0:
                tail = "" if eval_loss is None else f"  eval {eval_loss:.6g}"
                print(f"[{round}] train {train_loss:.6g}{tail}")
            if callback is not None:
                callback(round, train_loss, eval_loss)
            return another()

        model = train_core(chosen, on_round)
        # One from the GPU is of another class. JSON keeps every number exactly, but not the starting loss.
        self._model = model if core is _core else _core.Model.from_json(model.to_json())
        if chosen:
            chosen["n_estimators"] = max(len(losses["train"]), 1)
        self.budget_params_ = chosen or None
        self._encoders = encoders
        self._scaler = scaler
        self._squeeze = squeeze
        self._table = table
        self._sizes = sizes
        self._shape = (horizon, n_targets)
        self.evals_result_ = losses
        start = model.start_loss
        self._start_loss = None if start is None else start * units[1]
        kept = model.kept_loss
        self._kept_loss = None if kept is None else kept * units[1]
        self.n_trees_ = self._model.n_trees
        self.n_rounds_ = self._model.n_rounds
        self.n_train_, self.n_validation_ = counts
        self._calibration = None
        if latest is not None:
            last = slice(-len(latest.X), None)
            ahead, init = (None if a is None else np.asarray(a)[last] for a in (X_future, init_score))
            forecast = HBoost.predict(self, np.asarray(X)[last], X_future=ahead, init_score=init)
            forecast = forecast.reshape(*latest.y.shape, *self._last_axis())
            if self._labels:
                found = class_factors(forecast, latest.y)
            else:
                found = quantile_shifts(forecast, latest.y, self.quantiles)
            self._calibration = found.tolist()
        return self

    def _prepare_inputs(
        self,
        core: Any,
        params: dict[str, Any],
        data: Samples,
        given: tuple,
        eval_set: tuple[np.ndarray, ...] | None,
        table: bool,
        history: list[int],
        horizon: int,
        n_targets: int,
    ) -> _Ready:
        """Everything that happens to the data from the encoding of categories on, up to the bins of the core. What
        it depends on beyond the data must not be in ``_FREE``."""
        recursive = self.strategy == "recursive"
        encoders = Encoders.fit(self, data.X, data.X_future)
        data = translated(self, encoders, data, history, check=True)

        held_out = None
        if eval_set is not None:
            held_out = self._read(table, "eval ", *eval_set[:5])
            if held_out.y.shape[1:] != (horizon, n_targets):
                raise ValueError(f"eval y has shape {held_out.y.shape}, expected (N, {horizon}, {n_targets})")
            held_out = translated(self, encoders, held_out, history)
        elif self.early_stopping_rounds:
            end = len(data.X)  # ``data`` is the first windows of what is ``given``.
            data, held_out = data.hold_out(self.validation_fraction)
            latest = slice(end - len(held_out.X), end)

        counts = [len(data.X), 0 if held_out is None else len(held_out.X)]
        steps = horizon  # That the core forecasts at once.
        if recursive:
            steps, share = 1, self.normalize == "none"
            data = _recursive.one_step(data, history, self.seed, share=share)
            if held_out is not None:
                held_out = _recursive.one_step(held_out, history, self.seed, share=share)

        scaler, units = None, [1.0, 1.0]
        # What the metric judges by, before ``normalize`` changes it.
        judged, original = self.eval_metric is not None and held_out is not None, held_out
        eval_levels = None
        if self.normalize != "none":
            scaler, levels = fit_scaler(self, encoders, data, history)
            data, units[0] = self._scaled(scaler, levels, data, steps)
            if held_out is not None:
                eval_levels = scaler.levels(held_out.X)
                held_out, units[1] = self._scaled(scaler, eval_levels, held_out, steps)
        measured = None
        if judged:
            units[1] = 1.0  # A metric is in the units of the target.
            if not self._labels:  # As given, not in ``target_order``.
                if eval_set is not None:
                    original = self._read(table, "eval ", *eval_set[:5], ordered=False)
                else:
                    original = self._read(table, "", *given, ordered=False).part(latest)
            measured = self._judged_in(original, scaler, eval_levels)

        widths = [a.shape[2] if a is not None else 0 for a in (data.X, data.X_future)]
        # The core checks the length of the constraints, so they get entries for the new features here too.
        settings = params | {
            signs: params[signs] + [0] * (width - len(params[signs])) if params[signs] else []
            for signs, width in zip(("monotone", "monotone_future"), widths)
        }
        train_set, eval_data = data.packed(), None if held_out is None else held_out.packed()
        inputs = (json.dumps(settings), train_set, eval_data, steps, n_targets, self._threads())
        prepared = core.prepare(*inputs) if measured is None else core.prepare(*inputs, measured)
        return _Ready(prepared, encoders, scaler, units, counts, widths)

    def _judged_in(self, data: Samples, scaler: Scaler | None, levels: Levels | None) -> tuple | None:
        """What the core needs beyond the evaluation data to judge the forecasts of ``data`` as ``predict`` would,
        or None if nothing."""
        events, order = self._events(), 0 if self._labels else _ORDERS[self.target_order]
        if self._labels:
            return None if events is None else (None, None, None, None, 0, events)
        if scaler is None and not order:
            return None
        center = scale = None
        if levels is not None:
            center, scale = (np.ascontiguousarray(a[:, scaler.targets], float).reshape(-1) for a in levels)
        weight = None if data.weight is None else flat(data.weight)
        return flat(data.y), weight, center, scale, order, []

    def _events(self) -> list[list[bool]] | None:
        """Which classes pass each threshold, for models of thresholds."""
        return None

    def _check_metric(self) -> None:
        if self.eval_metric is None:
            return
        from ._metrics import stopping  # Which imports the models.

        if self.objective == "bid":
            raise ValueError("eval_metric does not go with objective='bid', which stops on the revenue it trains on")
        valid = stopping(self)
        if not isinstance(self.eval_metric, str) or self.eval_metric not in valid:
            raise ValueError(f"eval_metric must be one of {valid} for this model, or None, got {self.eval_metric!r}")
        if self.strategy == "recursive":
            raise ValueError("eval_metric does not go with strategy='recursive', which is judged one step at a time")
        if self.transform is not None:
            raise ValueError("eval_metric does not go with transform, whose inverse only Python knows")

    @property
    def best_rounds_(self) -> np.ndarray | None:
        best = self._model.best_rounds
        return np.array(best).reshape(self._shape[1], -1) if best else None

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
        data, full = self._prepared(X, X_future, init_score)

        def forecast(data: Samples) -> tuple[np.ndarray]:
            inputs, levels, shape = self._packed(data)
            out = model.predict(*inputs, self._threads()).reshape(shape)
            return (out if levels is None or self._labels else self._scaler.restore(out, levels),)

        (out,) = self._forecast(data, forecast)
        if self._scale is not None:
            out = _transform.restore(self._scale, out)
        out = self._sorted(self._calibrated(out))
        return out.reshape(self._outer(full) + out.shape[3:])

    def _calibrated(self, forecast: np.ndarray) -> np.ndarray:
        """``(N, T_out, K, Q or classes)`` forecasts, corrected by what ``fit`` saw in its latest windows."""
        if self._calibration is None:
            return forecast
        found = np.asarray(self._calibration)
        if self._labels:
            scaled_up = forecast * found
            return (scaled_up / scaled_up.sum(axis=-1, keepdims=True)).astype(forecast.dtype)
        return np.sort(forecast + found, axis=-1).astype(forecast.dtype)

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
        ``transform`` that holds for the transformed target, with ``"bid"`` the sum is the logarithm of the bid,
        and for classes it is a score, whose softmax is the probability. ``by="feature"`` has one contribution for
        every feature of ``X`` and then of ``X_future``, and ``by="lag"`` one for every entry of
        ``feature_importances()``, in that order but without the forecast step. The latter can take much memory, so pass
        few windows at a time.

        ``importance()`` of the result averages the size of the contributions over the windows, for every step
        of the horizon.
        """
        model = self._fitted()
        named, groups = grouped(self.feature_importances(), self._sizes, by)
        data, full = self._prepared(X, X_future, init_score)

        def explained(data: Samples) -> tuple[np.ndarray, ...]:
            inputs, levels, shape = self._packed(data)
            got = model.explain(*inputs, groups, len(named), self._threads())
            base, forecast = (a.reshape(shape) for a in got[::2])
            values = got[1].reshape(*shape, len(named))
            if levels is not None and not self._labels:
                scale = levels[1][:, self._scaler.targets]
                values *= scale.reshape(len(scale), 1, -1, *[1] * (values.ndim - 3)).astype(np.float32)
                base, forecast = (self._scaler.restore(a, levels) for a in (base, forecast))
            return forecast, base, values

        forecast, base, values = self._forecast(data, explained)
        if self._calibration is not None:
            # Classes are sums of scores, whose softmax is the probability.
            shift = np.asarray(self._calibration)
            base = base + (np.log(shift) if self._labels else shift).astype(base.dtype)
            forecast = self._calibrated(forecast)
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

    def _prepared(
        self, X: np.ndarray, X_future: np.ndarray | None, init_score: np.ndarray | None
    ) -> tuple[Samples, tuple[int, int, int]]:
        """The inputs of a forecast, encoded and transformed, and its ``(N, T_out, K)`` shape."""
        X = samples(X, "X", self._table, self.missing)
        full = (len(X), *self._shape)
        init = self._starts(init_score, self._outer(full), full)
        X_future = None if X_future is None else windows(X_future, "X_future", self.missing)
        same_length(X=X, X_future=X_future)
        data = Samples(X, X_future=X_future, init=init)
        return translated(self, self._encoders, data, self._history(self._shape[1])), full

    def _packed(self, data: Samples) -> tuple[tuple, Levels | None, tuple[int, ...]]:
        """What the core needs for a forecast, the center and scale of every window if the model normalises, and the
        shape of what the core returns."""
        horizon, n_targets = self._shape
        if self.strategy == "recursive":
            horizon = 1
        levels = None
        if self._scaler is not None:
            levels = self._scaler.levels(data.X)
            data, _ = self._scaled(self._scaler, levels, data, horizon)
        X, ahead, _, _, init = data.packed()
        return (X, ahead, init), levels, (len(data.X), horizon, n_targets, *self._last_axis())

    def _forecast(
        self, data: Samples, run: Callable[[Samples], tuple[np.ndarray, ...]]
    ) -> tuple[np.ndarray, ...]:
        """What ``run`` returns for all steps, the forecast first."""
        if self.strategy != "recursive":
            return run(data)
        horizon, n_targets = self._shape
        return _recursive.roll(data, horizon, self._history(n_targets), run, self._sorted)

    def _read(
        self, table: bool, name: str, X, y, X_future=None, weight=None, init=None, *, ordered: bool = True
    ) -> Samples:
        """What ``fit`` gets, with all axes and, unless ``ordered`` is False, the targets in order."""
        code = None if self._labels else self.missing  # Classes come as their numbers.
        data = read(X, y, X_future, weight, missing=self.missing, code=code, table=table, name=name)
        init = self._starts(init, np.shape(y), data.y.shape)
        y, weight = self._ordered(data.y, data.weight) if ordered else (data.y, data.weight)
        return data._replace(y=y, weight=weight, init=init)

    def _history(self, n_targets: int) -> list[int]:
        """The features of ``X`` with the past of the targets."""
        return [int(f) for f in (range(n_targets) if self.target_features is None else self.target_features)]

    def _outer(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        """How ``(N, T_out, K)`` targets look to the user."""
        n, horizon, n_targets = shape
        steps = () if self._table else (horizon,)
        return (n, *steps) if self._squeeze else (n, *steps, n_targets)

    def _starts(self, given: Any, outer: tuple[int, ...], inner: tuple[int, ...]) -> np.ndarray | None:
        """``init_score`` with all axes, on the scale that the trees learn."""
        if given is None:
            return None
        given, last = np.asarray(given, float), tuple(self._last_axis())
        if given.shape != outer + last:
            raise ValueError(f"init_score has shape {given.shape}, expected {outer + last}")
        if self._scale is not None:
            given = _transform.apply(self._scale[0], given, "transform")
        return self._sorted(given.reshape(inner + last))

    def _sorted(self, forecast: np.ndarray) -> np.ndarray:
        """``(N, T_out, K, ...)`` forecasts with their targets in order."""
        sign = _ORDERS[self.target_order]
        return sign * np.sort(sign * forecast, axis=2) if sign else forecast

    def _ordered(self, y: np.ndarray, weight: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        """Targets in order, and their weights. Those that are missing or have no weight keep their place."""
        if self.target_order not in _ORDERS:
            raise ValueError(f"target_order must be one of {tuple(_ORDERS)}, got {self.target_order!r}")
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
        _write(path, self._state())

    @classmethod
    def load(cls, path: str | Path, *, transform: _transform.Transform | None = None) -> HBoost:
        """Read a saved model. ``transform`` is needed again if the model had one."""
        return cls._from_state(_read_state(path, cls._kind), transform)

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
        state.pop("_reuse", None)  # Of a trial of ``tune``, never of a model.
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
        new |= {"drop_rate": 0.0, "max_drop": 50}
        new["early_stopping_per_output"] = False
        new["rounds_per_output"] = None
        new["tol"] = 0.0
        new["eval_metric"] = None
        new["_calibration"] = None
        new["bid_smoothing"] = 0.15
        state = new | {"boost_from": self._defaults()["boost_from"]} | state
        if "_model" in state:
            state["_model"] = _core.Model.from_json(state["_model"])
        if state.get("_scaler") is not None:
            state["_scaler"] = Scaler(**state["_scaler"])
        if state.get("_encoders") is not None:
            state["_encoders"] = Encoders(**state["_encoders"])
        self.__dict__.update(state)

    def _check_scaling(self, monotone: list[int]) -> None:
        if self.normalize not in KINDS:
            raise ValueError(f"normalize must be one of {KINDS}, got {self.normalize!r}")
        if self.normalize != "none" and any(monotone):
            raise ValueError("normalize rules out monotone: each past value also moves its window's scale")
        if self.normalize_future and self.normalize == "none":
            raise ValueError("normalize_future needs normalize")

    def _scaled(self, scaler: Scaler, levels: Levels, data: Samples, horizon: int) -> tuple[Samples, float]:
        data, unit = scaled(scaler, levels, data, horizon, labels=self._labels)
        ahead = scaler.with_levels(data.X_future, levels, horizon, self.strategy == "step")
        return data._replace(X_future=ahead), unit

    def _fitted(self) -> _core.Model:
        if not hasattr(self, "_model"):
            raise ValueError("this HBoost is not fitted yet")
        return self._model

    def _last_axis(self) -> list[int]:
        """What a forecast has beyond ``(N, T_out, K)``."""
        return [len(self.quantiles)] if self.objective == "quantile" else []

    @property
    def _scale(self) -> _transform.Transform | None:
        """What turns targets into what the trees learn, and back."""
        return SCALE if self.objective == "bid" else self.transform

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
        elif objective == "bid":
            if self.transform is not None:
                raise ValueError("objective 'bid' already takes the logarithm of the price; leave out transform")
            objective = {"bid": float(self.bid_smoothing)}
        return objective

    def _core_start(self) -> Any:
        # A deviation is on its scale, and so is the zero of bids, which have no price of 0.
        deviation = self.baseline != "none" or self.objective == "bid" and self.boost_from == "zero"
        transform = None if deviation else self._scale
        start = constant(self.boost_from, self.normalize, transform)
        return start if isinstance(start, str) else {"value": start}

    def _core_rounds(self, n_targets: int) -> list[int]:
        """``rounds_per_output`` as the core takes it: output after output, or nothing."""
        if self.rounds_per_output is None:
            return []
        quantiles = self.objective == "quantile" and not self._labels
        shape = (n_targets, len(self.quantiles) if quantiles else 1)
        try:
            rounds = np.asarray(self.rounds_per_output, float)
        except ValueError:  # Rows of different lengths.
            rounds = None
        if rounds is None or rounds.shape != shape:
            raise ValueError(f"rounds_per_output must have shape {shape}, got {self.rounds_per_output!r}")
        if not ((rounds >= 0) & (rounds == np.floor(rounds)) & np.isfinite(rounds)).all():
            raise ValueError(f"rounds_per_output must hold whole numbers from 0, got {self.rounds_per_output!r}")
        return [int(r) for r in rounds.ravel()]

    def _core_params(self, n_targets: int) -> dict[str, Any]:
        objective = self._core_objective()
        baseline: Any = self.baseline
        if isinstance(baseline, (tuple, list)) and len(baseline) == 2 and baseline[0] == "seasonal":
            baseline = {"seasonal": int(baseline[1])}
        elif baseline not in _BASELINES:
            raise ValueError(f"baseline must be one of {_BASELINES} or ('seasonal', s), got {baseline!r}")
        if self.grow_policy not in _GROW_POLICIES:
            raise ValueError(f"grow_policy must be one of {_GROW_POLICIES}, got {self.grow_policy!r}")
        if self.strategy not in _STRATEGIES:
            raise ValueError(f"strategy must be one of {_STRATEGIES}, got {self.strategy!r}")
        neighbors = (self.neighbors,) * 2 if np.ndim(self.neighbors) == 0 else tuple(self.neighbors)
        if len(neighbors) != 2 or min(neighbors) < 0:
            raise ValueError(f"neighbors must be n or (before, after), got {self.neighbors!r}")
        targets = self._history(n_targets)
        order = _ORDERS[self.target_order]
        chain = bool(order and self.chain_targets)
        if self.nonnegative_gaps and not chain:
            raise ValueError("nonnegative_gaps needs a target_order and chain_targets=True")
        if self.nonnegative_gaps and self.normalize != "none" and len(set(targets)) > 1:
            raise ValueError(
                "nonnegative_gaps with normalize needs all targets on one scale; "
                f"name the same feature for each, such as target_features={[targets[0]] * n_targets}"
            )
        n_series = self._n_series or n_targets
        balance = self.balance_targets
        if balance is None:
            balance = n_series > 1 and not self._labels and self.objective not in ("mape", "bid")

        sketch = self.sketch_dim
        if isinstance(sketch, str) and sketch == "auto":
            sketch = 0  # The core picks.
        elif isinstance(sketch, str) or sketch == 0:
            raise ValueError(f"sketch_dim must be 'auto', 1, 2, 4, 8 or 16, got {sketch!r}")

        same = (
            "strategy n_estimators learning_rate grow_policy max_leaves max_depth min_samples_leaf "
            "min_leaf_weight lambda_l1 lambda_l2 min_split_gain max_bins subsample subsample_block "
            "bagging_temperature colsample colsample_split colsample_gain random_strength "
            "early_stopping_rounds tol early_stopping_per_output seed extrapolate linear_leaves line_trim drop_rate max_drop"
        ).split()
        params = {name: _plain(getattr(self, name)) for name in same}
        return params | {
            "rounds_per_output": self._core_rounds(n_targets),
            "eval_metric": _plain(self.eval_metric),
            "sketch_dim": _plain(sketch),
            "objective": objective,
            "baseline": baseline,
            "boost_from": self._core_start(),
            "target_features": targets,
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


def _write(path: str | Path, state: dict[str, Any]) -> None:
    def plain_keys(v: Any) -> Any:  # ``default`` only sees values.
        if not isinstance(v, Mapping):
            return v
        return {k.item() if isinstance(k, np.generic) else k: plain_keys(own) for k, own in v.items()}

    Path(path).write_text(json.dumps(plain_keys(state), default=_plain))


def _read_state(path: str | Path, wanted: str) -> dict[str, Any]:
    """What ``_write`` wrote for a model of the class ``wanted``."""
    state = json.loads(Path(path).read_text())
    # A name that only the state of this class holds, or also that of a class further up.
    kinds = {
        "combine": "Ensembler",
        "blocks": "Thief",
        "thresholds": "HBoostExceedance",
        "classes_": "HBoostClassifier",
    }
    kind = next((kind for name, kind in kinds.items() if name in state), "HBoost")
    if kind != wanted:
        raise ValueError(f"this file holds another kind of model; read it with {kind}.load")
    return state


def _plain(v: Any) -> Any:
    """NumPy scalars and arrays as JSON-ready values."""
    return v.tolist() if isinstance(v, (np.generic, np.ndarray)) else v
