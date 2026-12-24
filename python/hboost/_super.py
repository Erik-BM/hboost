"""Everything that improved the forecasts in one model."""

from __future__ import annotations

import json
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ._model import HBoost, _plain, _same_length, _targets, _windows
from ._thief import Thief
from ._transform import Transform

_KINDS = ("mean", "median")


class Super:
    """The average of two ``Thief`` models, one normalised by the mean and one by the median.

    Both also see a combination of the known series, such as load minus a share of the wind: the one
    that follows the target best in a linear fit to the training windows. It trains eight models, so
    it takes about eight times as long as a single ``HBoost``.

    Parameters
    ----------
    model : an unfitted ``HBoost`` whose parameters every model uses. Leave its ``normalize`` alone.
        Its ``normalize_future`` maps future inputs to their own past in ``X``; with two or more of
        them, they are what the combination is made of. The limits of ``Thief`` and of ``normalize``
        apply.
    blocks, period, direct : as in ``Thief``.
    rounds : boosting rounds of every model, as in ``rounds_`` of an earlier fit, to train again on
        all windows without early stopping.

    After fitting, ``models_`` holds both ``Thief`` models, ``rounds_`` their boosting rounds and
    ``weights_`` the weights of the combination, one row per target, or None without one.
    """

    def __init__(
        self,
        model: HBoost,
        blocks: Sequence[Hashable],
        *,
        period: int = 24,
        direct: float = 0.5,
        rounds: Mapping[str, Mapping[str, int]] | None = None,
    ) -> None:
        self.model = model
        self.blocks = blocks
        self.period = period
        self.direct = direct
        self.rounds = rounds

    def __repr__(self) -> str:
        return (
            f"Super({self.model!r}, blocks={list(self.blocks)!r}, period={self.period}, "
            f"direct={self.direct}, rounds={self.rounds!r})"
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        X_future: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        eval_set: tuple[np.ndarray, ...] | None = None,
    ) -> Super:
        """Train both models. The arguments are those of ``HBoost.fit``."""
        if self.model.normalize != "none":
            raise ValueError("Super normalises by the mean and by the median; leave normalize at 'none'")
        X, y = _windows(X, "X"), np.asarray(y)
        X_future = None if X_future is None else _windows(X_future, "X_future")
        weight = None if sample_weight is None else np.asarray(sample_weight)
        _same_length(X=X, y=y, X_future=X_future, sample_weight=weight)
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
            weights = _fit_combination(X_future[:, :, [f for f, _ in pairs]], _targets(y), weight)
        self.weights_ = weights
        extra = {} if weights is None else {n_future + k: X.shape[2] + k for k in range(len(weights))}
        X, X_future = self._extended(X, X_future)
        if eval_set is not None:
            ex, ey, *rest = eval_set
            ex, ef = self._extended(ex, rest[0] if rest else None)
            eval_set = (ex, ey, ef, *rest[1:])

        models = {}
        for kind in _KINDS:
            params = self.model.get_params() | {"normalize": kind}
            params["normalize_future"] = dict(pairs) | extra
            levels = None
            if self.rounds is not None:
                params["early_stopping_rounds"] = 0
                levels = {level: {"n_estimators": n} for level, n in self.rounds[kind].items()}
            models[kind] = Thief(
                HBoost(**params), self.blocks, period=self.period, direct=self.direct, levels=levels
            ).fit(X, y, X_future=X_future, sample_weight=weight, eval_set=eval_set)
        self.models_ = models
        self.rounds_ = {
            kind: {level: m.n_rounds_ for level, m in thief.models_.items()} for kind, thief in models.items()
        }
        return self

    def predict(self, X: np.ndarray, *, X_future: np.ndarray | None = None) -> np.ndarray:
        """Forecasts laid out like the training ``y``."""
        if not hasattr(self, "models_"):
            raise ValueError("this Super is not fitted yet")
        X, X_future = self._extended(X, X_future)
        return sum(m.predict(X, X_future=X_future) for m in self.models_.values()) / len(self.models_)

    def save(self, path: str | Path) -> None:
        """Write the parameters and all models to a JSON file, except the functions of ``transform``."""
        if not hasattr(self, "models_"):
            raise ValueError("this Super is not fitted yet")
        state = self.__dict__ | {
            "blocks": list(self.blocks),
            "model": self.model._state(),
            "models_": {kind: m._state() for kind, m in self.models_.items()},
        }
        Path(path).write_text(json.dumps(state, default=_plain))

    @classmethod
    def load(cls, path: str | Path, *, transform: Transform | None = None) -> Super:
        state = json.loads(Path(path).read_text())
        state["model"] = HBoost._from_state(state["model"], transform)
        state["models_"] = {kind: Thief._from_state(m, transform) for kind, m in state["models_"].items()}
        if state["weights_"] is not None:
            state["weights_"] = np.array(state["weights_"])
        model = cls.__new__(cls)
        model.__dict__.update(state)
        return model

    def _pairs(self) -> list[tuple[int, int]]:
        return sorted((int(f), int(p)) for f, p in (self.model.normalize_future or {}).items())

    def _extended(self, X: np.ndarray, X_future: np.ndarray | None) -> tuple[Any, Any]:
        """Both inputs, followed by the combination of the known series for every target."""
        X = _windows(X, "X")
        X_future = None if X_future is None else _windows(X_future, "X_future")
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
    n, horizon, n_known = known.shape
    known = np.asarray(known, float).reshape(-1, n_known)
    y = np.asarray(y, float).reshape(len(known), -1)
    weight = np.repeat(np.ones(n) if weight is None else np.asarray(weight, float), horizon)
    out = np.zeros((y.shape[1], n_known))
    for k, target in enumerate(y.T):
        rows = (weight > 0) & ~np.isnan(target) & ~np.isnan(known).any(axis=1)
        if not rows.any():
            continue
        a, b, w = known[rows], target[rows], weight[rows]
        a, b = a - np.average(a, axis=0, weights=w), b - np.average(b, weights=w)
        size = a.std(axis=0)
        size[size == 0] = 1
        root = np.sqrt(w)
        out[k] = np.linalg.lstsq(a / size * root[:, None], b * root, rcond=None)[0] / size
    return out
