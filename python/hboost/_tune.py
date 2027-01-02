"""Search for the parameters that forecast best in cross-validation."""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np

from . import _budget, _metrics
from ._classifier import HBoostClassifier
from ._exceedance import HBoostExceedance
from ._model import HBoost, _plain, _Reuse
from ._prepare import same_length
from ._windows import overlap

_METHODS = ("tpe", "random", "grid")
_N_SPLITS = 5
_PATIENCE = 50  # For models without early stopping of their own.
# The loss of a model says nothing about that of another with a different value of these.
_LOSS = (
    "objective quantiles huber_delta bid_smoothing transform balance_targets missing mu gamma classes class_weight "
    "thresholds eval_metric"
).split()
# With balanced targets, nor with these, which change where training starts.
_START = "baseline boost_from normalize target_order target_features".split()
# A metric is in the units of the target, but these change what it measures.
_METRIC = "quantiles missing classes thresholds eval_metric".split()

Score = str | Callable[[np.ndarray, np.ndarray], Any]


@dataclass
class TuneResult:
    """What ``tune`` found.

    Attributes
    ----------
    best_params_
        The parameters with the lowest score, along with the number of rounds that cross-validation led to.
        ``model.set_params(**result.best_params_)`` applies them.
    best_score_
        Their score, averaged over the splits.
    best_model_
        The model trained with them on all windows, or None with ``refit=False``.
    trials_
        One dictionary per finished trial, in order: ``"params"``; ``"score"``, the mean over the splits, and
        ``"fold_scores"``, one per split; ``"scores"``, the mean of every metric in ``scoring``;
        ``"rounds"``, the boosting rounds in every split; and ``"seconds"``. With
        ``early_stopping_per_output``, also ``"rounds_per_output"``, the ``best_rounds_`` of every split.
        ``"share"`` is the share of the windows that the run had, 1.0 unless it was a run of ``screen``.
    """

    best_params_: dict[str, Any]
    best_score_: float
    best_model_: HBoost | None
    trials_: list[dict[str, Any]]


def tune(
    model: HBoost,
    X: np.ndarray,
    y: np.ndarray,
    *,
    X_future: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    method: str = "tpe",
    n_trials: int | None = None,
    budget: float | None = None,
    scoring: Score | Sequence[Score] | Mapping[str, Score] | None = None,
    cv: Any = None,
    space: Mapping[str, Any] | None = None,
    refit: bool = True,
    seed: int = 0,
    verbose: bool = False,
    screen: float | None = None,
    finalists: int = 10,
    reuse: bool = False,
) -> TuneResult:
    """Search for the parameters of ``model`` that give the lowest score in cross-validation.

    The first trial takes the parameters that ``model`` has. The search only changes those in ``space``, and
    ``model`` itself stays as it is. Every split stops early on its test windows, which are also those that
    count for the score, so the best score is somewhat too good. Keep later windows aside to measure how
    good the model is.

    Parameters
    ----------
    model
        An ``HBoost``, ``HBoostClassifier`` or ``HBoostExceedance``. Its ``n_estimators`` is the most rounds a
        trial may take, and more in proportion if a trial has a smaller ``learning_rate``. Its
        ``early_stopping_rounds``, or 50 without one, grows in the same way. With many inputs,
        ``colsample_gain=0.2`` makes trials with a larger ``colsample`` faster. With
        ``early_stopping_per_output``, every output of the best model gets its mean best round over the splits,
        as ``rounds_per_output`` in ``best_params_``. The model itself must not have that parameter.
    X, y, X_future, sample_weight
        Windows in time order, as in ``HBoost.fit``.
    method
        ``"tpe"`` learns from earlier trials which parameters are promising and needs Optuna. ``"random"``
        draws them at random, and ``"grid"`` tries every combination.
    n_trials
        The most trials to run, counting the first one.
    budget
        Seconds after which the search ends. A trial that is still running then does not count, except for the
        first one, which always finishes. Training the best model comes on top. With ``n_trials`` as well,
        whichever ends first; only ``"grid"`` can do without both.
    scoring
        What to minimise: the name of a metric or a function. The function gets the true targets of the test
        windows, as they are in ``y``, and what ``model.predict`` returns for them, and returns a number.
        Default: the ``eval_metric`` of the model, or else the loss that it trains with; with
        ``early_stopping_per_output`` that of every output at its own best round.

        Metrics are ``"mae"``, ``"mse"``, ``"rmse"``, ``"mape"``, ``"smape"`` and ``"wape"``; ``"pinball"`` and
        ``"crps"`` for quantiles; ``"lost_revenue"``, the share of an oracle's revenue that forecasts miss as bids
        (see ``revenue_share``), for numbers, and the only one for ``objective="bid"``; ``"log_loss"``,
        ``"brier"`` and ``"error_rate"`` for classes, the first two also for thresholds. They skip missing targets
        and use ``sample_weight``; a function has to do so itself.

        With a list, or a dictionary of names, the first one is minimised and ``trials_`` reports the others.
    cv
        Number of splits, a splitter of scikit-learn, or pairs of training and test indices. Default:
        ``TimeSeriesSplit`` with 5 splits, without the training windows whose targets overlap the test
        windows. What you pass yourself is used as it is.
    space
        ``{parameter: values}``: a list to choose from, or a range as ``(low, high)`` or
        ``(low, high, "log")``, of whole numbers if both ends are. Default: learning rate, size of trees and
        leaves, ``lambda_l2``, ``subsample`` and ``colsample``. ``"grid"`` only takes lists, and by default
        tries fewer parameters.
    refit
        Whether to train the best parameters on all windows.
    seed
        For the search. The model has its own.
    verbose
        Print every trial.
    screen
        A share of the windows, at most 0.2. All trials first run on this share of the training and test windows
        of every split, then the best ``finalists`` of them on all, and only those can win. Windows are taken
        every ``k`` steps, where ``k`` is at least ``1 / screen`` and shares no factor with 168, so that hours and
        weekdays stay mixed; of a table, random rows. While screening, ``min_samples_leaf``, ``min_leaf_weight``,
        ``lambda_l1``, ``lambda_l2``, ``min_split_gain`` and a ``subsample_block`` of your own shrink with the
        data. ``n_trials`` counts the runs of screening, and screening gets half of ``budget``; its first run and
        the first finalist always finish. Default: every trial runs on all windows.
    finalists
        With ``screen``, how many of the best parameters run on all windows.
    reuse
        Keep what every split prepares before the first tree, and with ``device="cuda"`` what it copies to the GPU,
        for later runs that differ only in parameters which cannot change it, such as the learning rate, the size of
        trees, penalties and sampling. It saves the most where fits are short. Every split holds its latest
        preparation until the search is done, so memory grows with the number of splits. The scores are the same
        with and without, but a ``budget`` may end the search at another point.
    """
    if not isinstance(model, HBoost):
        raise TypeError(
            f"tune takes an HBoost, HBoostClassifier or HBoostExceedance, not {type(model).__name__}; "
            "tune the model that it is made of instead"
        )
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if n_trials is None and budget is None and method != "grid":
        raise ValueError(f"method {method!r} needs n_trials, a budget in seconds, or both")
    if n_trials is not None and (not isinstance(n_trials, Integral) or n_trials < 1):
        raise ValueError(f"n_trials must be a positive number, got {n_trials!r}")
    if screen is not None and not (isinstance(screen, Real) and 0 < screen <= 0.2):
        raise ValueError(f"screen must be a share of the windows above 0 and at most 0.2, got {screen!r}")
    if not isinstance(finalists, Integral) or finalists < 1:
        raise ValueError(f"finalists must be a positive number, got {finalists!r}")
    if not isinstance(reuse, (bool, np.bool_)):
        raise ValueError(f"reuse must be True or False, got {reuse!r}")
    end = math.inf if budget is None else _budget.deadline(budget)
    # When the search method ends: screening leaves half the time to the finalists.
    stop = end if screen is None or budget is None else end - budget / 2
    X, y = np.asarray(X), np.asarray(y)
    data = {"X_future": X_future, "sample_weight": sample_weight}
    data = {k: None if a is None else np.asarray(a) for k, a in data.items()}
    same_length(X=X, y=y, **data)
    ranges = _ranges(model, method, space)
    model._check_metric()
    metrics = _named_metrics(model, scoring)
    if scoring is None:
        _check_loss(model, ranges, y.ndim == X.ndim and y.shape[-1] > 1)
    folds = _folds(cv, X, y)
    base = model.get_params()
    fixed = {}
    if isinstance(model, HBoostClassifier) and not isinstance(model, HBoostExceedance):
        fixed = model._declared(y)  # Early splits may lack classes that come later.

    k, screened = 1, folds
    if screen is not None:
        k = _spacing(screen)
        rng = np.random.default_rng(seed) if X.ndim == 2 else None  # Only a table has random rows.
        screened = [(_thinned(train, k, rng), _thinned(test, k, rng)) for train, test in folds]

    def holders() -> list[_Reuse | None]:
        return [_Reuse() if reuse else None for _ in folds]

    # What each split prepared, in full and for screening.
    full_kept, screened_kept = holders(), holders()

    def forget(kept: list[_Reuse | None]) -> None:
        for holder in kept:
            if holder is not None:
                holder.clear()

    def run(params: dict[str, Any], end: float, k: int = 1) -> dict[str, Any]:
        """Cross-validate one set of parameters, on every ``k``-th window if ``k`` is above 1."""
        start = time.perf_counter()
        trial = type(model)(**base | fixed | params)
        slower = 1.0
        if "n_estimators" not in params:
            slower = max(model.learning_rate / trial.learning_rate, 1.0) if trial.learning_rate > 0 else 1.0
        rounds = min(math.ceil(round(trial.n_estimators * slower, 6)), _budget.MAX_ROUNDS)
        rounds = max(rounds, trial.n_estimators)
        patience = math.ceil(round((trial.early_stopping_rounds or _PATIENCE) * slower, 6))
        trial.set_params(n_estimators=rounds, early_stopping_rounds=patience)
        if k > 1:
            trial.set_params(**_shrunk(trial, 1 / k))

        def in_time(*_: Any) -> None:
            if time.perf_counter() >= end:
                raise _OutOfTime

        scores: list[dict[str, float]] = []
        kept, per_output = [], []
        splits, holding = (folds, full_kept) if k == 1 else (screened, screened_kept)
        for (train, test), holder in zip(splits, holding):
            trial._reuse = holder
            in_time()
            known = {k: None if a is None else a[train] for k, a in data.items()}
            ahead, weight = (None if a is None else a[test] for a in data.values())
            held_out = (X[test], y[test], ahead, weight)
            try:
                trial.fit(X[train], y[train], **known, eval_set=held_out, callback=in_time)
            except ValueError as e:
                if k == 1 or "evaluation" not in str(e):
                    raise
                raise ValueError(
                    f"{e}; screen={screen} keeps one window in {k}, which may have left a target without data "
                    "in the test windows: pass a larger screen, or none"
                ) from e
            kept.append(trial.n_rounds_)
            if trial.early_stopping_per_output:
                per_output.append(trial.best_rounds_.tolist())
            inputs = {"X": X[test], "X_future": ahead}
            values = {}
            for name, metric in metrics.items():
                if metric is None:
                    values[name] = trial._kept_loss
                elif isinstance(metric, str):
                    values[name] = _metrics.score(metric, trial, inputs, y[test], weight)
                else:
                    values[name] = float(metric(y[test], trial.predict(**inputs)))
            scores.append(values)
        first = next(iter(metrics))
        means = {name: float(np.mean([s[name] for s in scores])) for name in metrics}
        return {
            "params": params,
            "score": means[first] if math.isfinite(means[first]) else math.inf,
            "fold_scores": [s[first] for s in scores],
            "scores": means,
            "rounds": kept,
            "share": 1 / k,
            "seconds": time.perf_counter() - start,
        } | ({"rounds_per_output": per_output} if per_output else {})

    own = {name: _plain(base[name]) for name in ranges}
    trials: list[dict[str, Any]] = []

    def record(trial: dict[str, Any]) -> None:
        trials.append(trial)
        if verbose:
            share = "" if trial["share"] == 1 else f"  (share {trial['share']:.3g})"
            print(f"[{len(trials)}] {trial['score']:.6g}  {trial['params']}{share}")

    try:
        search = {"tpe": _tpe, "random": _random, "grid": _grid}[method](ranges, own, seed)
        params = next(search)
        while True:
            try:
                last = run(params, stop if trials else math.inf, k)
            except _OutOfTime:
                break
            if screen is None and not trials and last["score"] == math.inf:
                raise ValueError(
                    f"the score of the model as it is must be a finite number, got {last['fold_scores']}"
                )
            record(last)
            if len(trials) == n_trials or time.perf_counter() >= stop:
                break
            try:
                params = search.send(last["score"])
            except StopIteration:
                break

        full = trials
        if screen is not None:
            # Screened scores only say which parameters go on; the search never sees those of full runs.
            ranked = sorted((t for t in trials if t["score"] < math.inf), key=lambda t: t["score"])
            if not ranked:
                raise ValueError(
                    f"no screened trial has a finite score; the model as it is got {trials[0]['fold_scores']}"
                )
            different = {repr(sorted(t["params"].items())): t["params"] for t in ranked}
            full = []
            forget(screened_kept)
            for params in list(different.values())[:finalists]:
                try:
                    full.append(run(params, end if full else math.inf))
                except _OutOfTime:
                    break
                record(full[-1])
            if all(t["score"] == math.inf for t in full):
                raise ValueError(f"no finalist has a finite score, the first one got {full[0]['fold_scores']}")
    finally:  # Also before the refit, which needs the memory.
        forget(full_kept)
        forget(screened_kept)

    best = min(full, key=lambda t: t["score"])
    chosen = best["params"] | {"early_stopping_rounds": 0}
    if "rounds_per_output" in best:
        rounds = np.rint(np.mean(best["rounds_per_output"], axis=0)).astype(int)
        chosen |= {"n_estimators": max(int(rounds.max()), 1), "rounds_per_output": rounds.tolist()}
    else:
        chosen["n_estimators"] = max(round(float(np.mean(best["rounds"]))), 1)
    fitted = type(model)(**base | chosen).fit(X, y, **data) if refit else None
    return TuneResult(chosen, best["score"], fitted, trials)


class _OutOfTime(Exception):
    """Ends the training of a trial that the budget has no time for."""


def _spacing(screen: float) -> int:
    """The steps between the windows of screening: at least ``1 / screen``, and with no factor in common with
    the hours of a week."""
    k = math.ceil(round(1 / screen, 6))
    while math.gcd(k, 168) > 1:
        k += 1
    return k


def _thinned(index: Any, k: int, rng: np.random.Generator | None) -> Any:
    """One in ``k`` of the windows, evenly spaced so that they stay views of one series, or with ``rng`` as many
    random rows of a table, in order."""
    if rng is None:
        return slice(index.start, index.stop, k) if isinstance(index, slice) else index[::k]
    rows = np.arange(index.start, index.stop) if isinstance(index, slice) else index
    return rows[np.sort(rng.choice(len(rows), math.ceil(len(rows) / k), replace=False))]


def _shrunk(model: HBoost, share: float) -> dict[str, Any]:
    """The parameters that are compared with sums over rows, scaled to a share of the data. Values that the
    model refuses stay as they are."""
    out = {}
    for name in ("min_samples_leaf", "min_leaf_weight", "lambda_l1", "lambda_l2", "min_split_gain"):
        value = getattr(model, name)
        out[name] = value * share if value > 0 else value
    for name in ("min_samples_leaf", "subsample_block"):  # Whole numbers, of which at least 1 is left.
        value = getattr(model, name)
        out[name] = max(round(value * share), 1) if value > 0 else value
    return out


@dataclass(frozen=True)
class _Range:
    low: float
    high: float
    log: bool
    whole: bool

    def __contains__(self, value: Any) -> bool:
        number = isinstance(value, Real) and self.low <= value <= self.high
        return number and (not self.whole or value == int(value))

    def draw(self, rng: np.random.Generator) -> float:
        low, high = self.low, self.high + self.whole  # Whole numbers are rounded down.
        if self.log:
            value = math.exp(rng.uniform(math.log(low), math.log(high)))
        else:
            value = rng.uniform(low, high)
        value = min(max(value, self.low), self.high)  # Rounding may go past the ends.
        return math.floor(value) if self.whole else value


def _ranges(model: HBoost, method: str, space: Mapping[str, Any] | None) -> dict[str, list | _Range]:
    """The values that every parameter may take."""
    if space is None:
        symmetric = model.grow_policy == "symmetric"
        leaves = not symmetric and model.max_leaves
        if method == "grid":
            size = {"max_leaves": [15, 31, 63]} if leaves else {"max_depth": [4, 6, 8]}
            space = {"learning_rate": [0.03, 0.1]} | size | {"min_samples_leaf": [10, 40, 160]}
        else:
            size = {"max_leaves": (7, 127, "log")} if leaves else {"max_depth": (3, 8)}
            space = {
                "learning_rate": (0.02, 0.2, "log"),
                **size,
                "min_samples_leaf": (5, 200, "log"),
                "lambda_l2": (0.01, 100.0, "log"),
                "subsample": (0.5, 1.0),
                "colsample": (0.3, 1.0),
            }
    if not space:
        raise ValueError("space holds no parameter to tune")
    unknown = space.keys() - model.get_params().keys()
    if unknown:
        raise ValueError(f"unknown parameters in space: {', '.join(sorted(unknown))}")
    if model.rounds_per_output is not None or "rounds_per_output" in space:
        raise ValueError(
            "every trial stops early, so tune takes no rounds_per_output, neither on the model nor in space"
        )
    if "early_stopping_rounds" in space:
        raise ValueError("early_stopping_rounds cannot be in space, since every trial stops early")
    out = {name: _values(name, given) for name, given in space.items()}
    if method == "grid" and any(isinstance(v, _Range) for v in out.values()):
        raise ValueError("method 'grid' needs a list of values for every parameter in space, not a range")
    return out


def _values(name: str, given: Any) -> list | _Range:
    if isinstance(given, (list, np.ndarray)) and len(given):
        return [_plain(v) for v in given]
    if isinstance(given, tuple) and (len(given) == 2 or len(given) == 3 and given[2] == "log"):
        low, high = (_plain(v) for v in given[:2])
        numbers = all(
            isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v) for v in (low, high)
        )
        whole = numbers and isinstance(low, Integral) and isinstance(high, Integral)
        if numbers and low < high and (len(given) == 2 or low > 0):
            return _Range(low, high, len(given) == 3, whole)
    raise ValueError(
        f"space[{name!r}] must be a list of values, (low, high) or (low, high, 'log') with a low above 0, "
        f"got {given!r}"
    )


# Each search yields parameters, those of the model first, and gets back their score.
_Search = Iterator[dict[str, Any]]


def _grid(ranges: dict[str, Any], own: dict[str, Any], seed: int) -> _Search:
    yield own
    for values in itertools.product(*ranges.values()):
        params = dict(zip(ranges, values))
        if params != own:
            yield params


def _random(ranges: dict[str, Any], own: dict[str, Any], seed: int) -> _Search:
    rng = np.random.default_rng(seed)
    yield own
    while True:
        yield {
            name: v.draw(rng) if isinstance(v, _Range) else v[rng.integers(len(v))]
            for name, v in ranges.items()
        }


def _tpe(ranges: dict[str, Any], own: dict[str, Any], seed: int) -> _Search:
    try:
        import optuna
    except ImportError as e:
        raise ImportError("method 'tpe' needs Optuna: pip install optuna") from e

    kinds: dict[str, Any] = {}
    for name, v in ranges.items():
        if not isinstance(v, _Range):  # Optuna only knows simple values, so it gets their positions.
            kinds[name] = optuna.distributions.CategoricalDistribution(range(len(v)))
        elif v.whole:
            kinds[name] = optuna.distributions.IntDistribution(v.low, v.high, log=v.log)
        else:
            kinds[name] = optuna.distributions.FloatDistribution(v.low, v.high, log=v.log)
    level = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
    finally:
        optuna.logging.set_verbosity(level)

    score = yield own
    if all(own[name] in v for name, v in ranges.items()):  # Otherwise the search cannot learn from it.
        known = {n: own[n] if isinstance(v, _Range) else v.index(own[n]) for n, v in ranges.items()}
        study.add_trial(optuna.trial.create_trial(params=known, distributions=kinds, value=score))
    while True:
        trial = study.ask(kinds)
        drawn = {
            n: trial.params[n] if isinstance(v, _Range) else v[trial.params[n]] for n, v in ranges.items()
        }
        study.tell(trial, (yield drawn))


def _named_metrics(model: HBoost, scoring: Any) -> dict[str, Any]:
    """Every metric by its name, the one to minimise first; None stands for the loss of the model."""
    if scoring is None:
        return {model.eval_metric or "loss": None}
    if isinstance(scoring, str) or callable(scoring):
        scoring = [scoring]
    if not isinstance(scoring, Mapping):
        given = list(scoring)
        names = [s if isinstance(s, str) else getattr(s, "__name__", type(s).__name__) for s in given]
        if len(set(names)) < len(names):
            raise ValueError(f"several scores have the same name, {names}; pass them as {{name: score}}")
        scoring = dict(zip(names, given))
    if not scoring:
        raise ValueError("scoring holds no metric")
    known = _metrics.names(model)
    for metric in scoring.values():
        if not callable(metric) and metric not in known:
            raise ValueError(f"scoring must be a function or, for this model, one of {known}, got {metric!r}")
    return dict(scoring)


def _check_loss(model: HBoost, ranges: Mapping[str, Any], several: bool) -> None:
    """Refuse to compare losses that measure different things."""
    balanced = several and not model._labels and model.balance_targets is not False
    if model.eval_metric is not None:
        changed = [name for name in ranges if name in _METRIC]
    else:
        changed = [name for name in ranges if name in _LOSS or balanced and name in _START]
    strategies = {model.strategy, *ranges.get("strategy", ())}
    if len(strategies) > 1 and "recursive" in strategies:  # Whose loss is that of one step.
        changed.append("strategy")
    if changed:
        raise ValueError(
            f"the losses of models that differ in {', '.join(changed)} cannot be compared; "
            f"pass scoring, such as {_metrics.names(model)[0]!r}"
        )


def _folds(cv: Any, X: np.ndarray, y: np.ndarray) -> list[tuple[Any, Any]]:
    """Training and test windows of every split."""
    if cv is None or isinstance(cv, Integral):
        try:
            from sklearn.model_selection import TimeSeriesSplit
        except ImportError as e:
            raise ImportError(
                "the default split needs scikit-learn: pip install scikit-learn, or pass pairs of indices as cv"
            ) from e
        gap = 0 if X.ndim == 2 else overlap(X, y.shape[1])
        cv = TimeSeriesSplit(_N_SPLITS if cv is None else int(cv), gap=gap)
    pairs = cv.split(X, y) if hasattr(cv, "split") else cv
    folds = [(_rows(train), _rows(test)) for train, test in pairs]
    if not folds:
        raise ValueError("cv holds no split")
    return folds


def _rows(index: Any) -> Any:
    """Consecutive windows as a slice, which keeps them views of one series."""
    index = np.asarray(index)
    if index.dtype == bool:
        index = np.flatnonzero(index)
    if not len(index):
        raise ValueError("every split in cv needs training and test windows")
    if index[0] >= 0 and (np.diff(index) == 1).all():
        return slice(int(index[0]), int(index[-1]) + 1)
    return index
