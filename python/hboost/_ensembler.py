"""Four forecasts from two scalings, combined by a function of choice."""

from __future__ import annotations

import json
from collections.abc import Callable, Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import _budget
from ._model import HBoost, _keeps_state_on_error, _plain, _same_length, _targets, _weights, _windows
from ._thief import Thief
from ._transform import Transform

_KINDS = ("mean", "median")


class Ensembler:
    """Four forecasts in one: two ``Thief`` models, one normalised by the mean and one by the median,
    give the forecast of their cascade and of their direct model each.

    All of them also see a combination of the known series, such as load minus a share of the wind: the one
    that follows the target best in a linear fit to the training windows. It trains eight models, so
    it takes about ten times as long as a single ``HBoost``.

    Parameters
    ----------
    model
        An unfitted ``HBoost`` whose parameters every model uses. Leave its ``normalize`` alone. Its
        ``normalize_future`` maps future inputs to their own past in ``X``; with two or more of them, they
        are what the combination is made of. The limits of ``Thief`` and of ``normalize`` apply.
    blocks
        As in ``Thief``.
    combine
        Function that turns the four forecasts into one. It gets an array of shape ``(4, N, T_out, K)`` in
        the units of the target, in the order cascade and direct model normalised by the mean, then both
        normalised by the median, and returns ``(N, T_out, K)``, such as ``lambda f: np.median(f, axis=0)``.
        Default: the average. It only acts in ``predict``, so ``model.combine = ...`` changes a fitted model
        without training again.
    period
        As in ``Thief``.
    rounds
        Boosting rounds of every model, as in ``rounds_`` of an earlier fit, to train again on all windows
        without early stopping.

    Attributes
    ----------
    models_
        Both ``Thief`` models.
    rounds_
        Their boosting rounds.
    weights_
        The weights of the combination, one row per target, or None without one.
    """

    def __init__(
        self,
        model: HBoost,
        blocks: Sequence[Hashable],
        *,
        combine: Callable[[np.ndarray], Any] | None = None,
        period: int = 24,
        rounds: Mapping[str, Mapping[str, int]] | None = None,
    ) -> None:
        self.model = model
        self.blocks = blocks
        self.combine = combine
        self.period = period
        self.rounds = rounds

    def __repr__(self) -> str:
        return (
            f"Ensembler({self.model!r}, blocks={list(self.blocks)!r}, combine={self.combine!r}, "
            f"period={self.period}, rounds={self.rounds!r})"
        )

    @_keeps_state_on_error
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        X_future: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, ...] | None = None,
        budget: float | None = None,
    ) -> Ensembler:
        """Train both models. The arguments are those of ``HBoost.fit``. All eight models share the
        ``budget``, which cannot go with ``rounds``: it finds its own, for its own learning rates."""
        end = None if budget is None else _budget.deadline(budget)
        if end is not None and self.rounds is not None:
            raise ValueError("budget finds the number of rounds itself; leave out rounds")
        if self.model._labels:
            raise ValueError("Ensembler averages forecasts, which must be numbers, not classes")
        if self.model.normalize != "none":
            raise ValueError("Ensembler normalises by the mean and by the median; leave normalize at 'none'")
        missing = self.model.missing
        X, y = _windows(X, "X", missing), np.asarray(y)
        X_future = None if X_future is None else _windows(X_future, "X_future", missing)
        full = _targets(y, False, missing)
        weight = _weights(sample_weight, y.shape, full.shape)
        weight = None if weight is None else weight.reshape(y.shape)
        y = full.reshape(y.shape)
        _same_length(X=X, y=y, X_future=X_future)
        # Rather now than after training eight models.
        self._combined(np.random.default_rng(0).normal(size=(4, 2, *full.shape[1:])))
        if self.rounds is None and eval_set is None and self.model.early_stopping_rounds:
            # Here, since the windows no longer reveal their spacing once they are extended.
            train, held = self.model._ordered_holdout(X, y.shape[1])
            cut = lambda rows: [None if a is None else a[rows] for a in (X, y, X_future, weight)]  # noqa: E731
            eval_set, (X, y, X_future, weight) = tuple(cut(held)), cut(train)

        n_future, pairs = 0 if X_future is None else X_future.shape[2], self._pairs()
        if any(not (0 <= f < n_future and 0 <= p < X.shape[2]) for f, p in pairs):
            raise ValueError(
                f"normalize_future must map features of X_future ({n_future}) to features of X "
                f"({X.shape[2]}), got {self.model.normalize_future}"
            )
        self._sizes = [X.shape[2], n_future]
        weights = None
        if len(pairs) > 1:
            weights = _fit_combination(X_future[:, :, [f for f, _ in pairs]], y, weight)
        self.weights_ = weights
        extra = {} if weights is None else {n_future + k: X.shape[2] + k for k in range(len(weights))}
        X, X_future = self._extended(X, X_future)
        if eval_set is not None:
            ex, ey, *rest = eval_set
            ex, ef = self._extended(ex, rest[0] if rest else None)
            eval_set = (ex, ey, ef, *rest[1:])

        models = {}
        for k, kind in enumerate(_KINDS):
            params = self.model.get_params() | {"normalize": kind}
            params["normalize_future"] = dict(pairs) | extra
            levels = None
            if self.rounds is not None:
                params["early_stopping_rounds"] = 0
                levels = {level: {"n_estimators": n} for level, n in self.rounds[kind].items()}
            models[kind] = Thief(HBoost(**params), self.blocks, period=self.period, levels=levels).fit(
                X,
                y,
                X_future=X_future,
                sample_weight=weight,
                eval_set=eval_set,
                budget=None if end is None else _budget.share(end, len(_KINDS) - k),
            )
        self.models_ = models
        self._squeeze = y.ndim == 2
        self.rounds_ = {
            kind: {level: m.n_rounds_ for level, m in thief.models_.items()} for kind, thief in models.items()
        }
        return self

    def predict(self, X: np.ndarray, *, X_future: np.ndarray | None = None) -> np.ndarray:
        """Forecasts laid out like the training ``y``."""
        if not hasattr(self, "models_"):
            raise ValueError("this Ensembler is not fitted yet")
        X, X_future = self._extended(X, X_future)
        forecasts = []
        for thief in self.models_.values():
            both, levels = thief._forecasts(X, X_future)
            forecasts += [thief._restored(f, levels) for f in both]
        out = self._combined(np.stack(forecasts))
        return (out[:, :, 0] if self._squeeze else out).astype(np.float32)

    def save(self, path: str | Path) -> None:
        """Write the parameters and all models to a JSON file. It cannot hold ``combine`` nor the
        functions of ``transform``, which ``load`` therefore needs again."""
        if not hasattr(self, "models_"):
            raise ValueError("this Ensembler is not fitted yet")
        state = self.__dict__ | {
            "blocks": list(self.blocks),
            "combine": None if self.combine is None else True,
            "model": self.model._state(),
            "models_": {kind: m._state() for kind, m in self.models_.items()},
        }
        Path(path).write_text(json.dumps(state, default=_plain))

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        combine: Callable[[np.ndarray], Any] | None = None,
        transform: Transform | None = None,
    ) -> Ensembler:
        """Read a saved model. ``combine`` may also be another function than before."""
        state = json.loads(Path(path).read_text())
        if state["combine"] and combine is None:
            raise ValueError("this model was saved with a function to combine forecasts; pass combine= again")
        state["combine"] = combine
        state["model"] = HBoost._from_state(state["model"], transform)
        state["models_"] = {kind: Thief._from_state(m, transform) for kind, m in state["models_"].items()}
        if state["weights_"] is not None:
            state["weights_"] = np.array(state["weights_"])
        model = cls.__new__(cls)
        model.__dict__.update(state)
        return model

    def _combined(self, forecasts: np.ndarray) -> np.ndarray:
        if self.combine is None:
            return forecasts.mean(axis=0)
        if not callable(self.combine):
            raise ValueError(f"combine must be a function, got {self.combine!r}")
        out = np.asarray(self.combine(forecasts))
        if out.shape != forecasts.shape[1:]:
            raise ValueError(
                f"combine turned forecasts of shape {forecasts.shape} into {out.shape} instead of "
                f"{forecasts.shape[1:]}; combine them along the first axis, as in "
                "lambda f: np.median(f, axis=0)"
            )
        return out

    def _pairs(self) -> list[tuple[int, int]]:
        return sorted((int(f), int(p)) for f, p in (self.model.normalize_future or {}).items())

    def _extended(self, X: np.ndarray, X_future: np.ndarray | None) -> tuple[Any, Any]:
        """Both inputs, followed by the combination of the known series for every target."""
        missing = self.model.missing
        X = _windows(X, "X", missing)
        X_future = None if X_future is None else _windows(X_future, "X_future", missing)
        sizes = [X.shape[2], 0 if X_future is None else X_future.shape[2]]
        if sizes != self._sizes:
            raise ValueError(f"X and X_future have {sizes} features, expected {self._sizes}")
        if self.weights_ is None:
            return X, X_future
        future, past = map(list, zip(*self._pairs()))
        add = lambda a, own: np.concatenate([a, a[:, :, own] @ self.weights_.T], axis=2).astype(np.float32)  # noqa: E731
        return add(X, past), add(X_future, future)


def _fit_combination(known: np.ndarray, y: np.ndarray, weight: np.ndarray | None) -> np.ndarray:
    """Least-squares weights of the known series for each target, skipping missing values."""
    n_known = known.shape[2]
    known = np.asarray(known, float).reshape(-1, n_known)
    y = np.asarray(y, float).reshape(len(known), -1)
    weight = np.ones(y.shape) if weight is None else weight.reshape(y.shape)
    out = np.zeros((y.shape[1], n_known))
    for k, target in enumerate(y.T):
        rows = (weight[:, k] > 0) & ~np.isnan(target) & ~np.isnan(known).any(axis=1)
        if not rows.any():
            continue
        a, b, w = known[rows], target[rows], weight[rows, k]
        a, b = a - np.average(a, axis=0, weights=w), b - np.average(b, weights=w)
        size = a.std(axis=0)
        size[size == 0] = 1
        root = np.sqrt(w)
        out[k] = np.linalg.lstsq(a / size * root[:, None], b * root, rcond=None)[0] / size
    return out
