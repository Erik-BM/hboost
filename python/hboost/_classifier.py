"""Boosted trees that forecast classes."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._model import HBoost, _keeps_state_on_error

_LOSSES = ("log_loss", "focal", "opposite_penalty", "wrong_side")
_STARTS = ("prior", "majority", "minority")
_DIRECTED = _LOSSES[2:]  # Between -1, 0 and 1.
# What only makes sense for a target that is a number.
_NUMBERS = (
    "objective quantiles huber_delta bid_smoothing monotone monotone_future baseline boost_from transform "
    "target_features balance_targets target_order chain_targets nonnegative_gaps"
).split()


class HBoostClassifier(HBoost):
    """Gradient boosted trees that forecast a class for every step and target.

    ``y`` holds labels of any type; NaN, None and ``missing`` are ignored. All targets share the same classes.

    Parameters
    ----------
    objective
        ``"log_loss"``; ``"focal"``, which cares less about windows that are already right; or, for the
        labels -1, 0 and 1, one that makes calling a rise a fall cost more than calling it flat. With ``q``
        the probability of the opposite direction, ``"opposite_penalty"`` adds ``mu * q`` to the log loss,
        and ``"wrong_side"`` adds ``-mu * ln(1 - q)``, which has no limit and so is harder on forecasts that
        are sure of the wrong direction.
    mu
        Extra cost of the opposite direction. 0 leaves the plain log loss.
    gamma
        How strongly ``"focal"`` turns away from easy windows. 0 leaves the plain log loss.
    classes
        All labels there are, for when the training data may lack some. Those get a small probability.
        Default: the labels in the training data, of which there may be just one.
    class_weight
        ``{label: weight}``, with 1 for labels it leaves out, or ``"balanced"``, which makes all classes
        count the same.
    boost_from
        What training starts from, for each target and, except with ``strategy="step"``, each step.
        ``"prior"`` takes the shares of the classes in the training data, times their ``class_weight``.
        ``"majority"`` starts out almost certain of the most common class, and ``"minority"`` of the least
        common one that occurs, with 0.001 times its probability for every other class.
    **params
        Those of ``HBoost`` that do not need a numeric target. ``normalize`` scales the inputs.

    Attributes
    ----------
    classes_
        The labels in sorted order, which is that of ``predict_proba``.
    """

    _kind = "HBoostClassifier"
    _labels = True

    def __init__(
        self,
        *,
        objective: str = "log_loss",
        mu: float = 1.0,
        gamma: float = 2.0,
        classes: Sequence[Any] | None = None,
        class_weight: Mapping[Any, float] | str | None = None,
        boost_from: str = "prior",
        **params: Any,
    ) -> None:
        unknown = params.keys() - (HBoost._defaults().keys() - set(_NUMBERS))
        if unknown:
            raise TypeError(f"HBoostClassifier does not take {', '.join(sorted(unknown))}")
        super().__init__(**params)
        self.objective = objective
        self.mu = mu
        self.gamma = gamma
        self.classes = classes
        self.class_weight = class_weight
        self.boost_from = boost_from

    @classmethod
    def _defaults(cls) -> dict[str, Any]:
        signature = inspect.signature(cls.__init__).parameters
        own = {n: p.default for n, p in signature.items() if p.kind is p.KEYWORD_ONLY}
        return own | {n: v for n, v in HBoost._defaults().items() if n not in _NUMBERS}

    @_keeps_state_on_error
    def fit(self, X, y, *, eval_set=None, **kwargs) -> HBoostClassifier:
        """Train on windows in time order. The arguments are those of ``HBoost.fit``, with labels in
        ``y`` and in ``eval_set``. ``init_score`` has a last axis for ``classes_`` and holds scores whose
        softmax is the starting forecast, such as the logarithms of its probabilities."""
        if self.objective not in _LOSSES:
            raise ValueError(f"objective must be one of {_LOSSES}, got {self.objective!r}")
        y = np.asarray(y)
        seen = self._seen(y)
        if self.objective in _DIRECTED:
            if not np.isin(seen, [-1, 0, 1]).all():
                raise ValueError(f"the {self.objective} loss needs the labels -1, 0 and 1, got {seen[:5]}")
            seen = np.array([-1, 0, 1])
        elif not len(seen):
            raise ValueError("y holds no label")
        if self.classes is not None:
            declared = np.unique(np.asarray(self.classes))
            if not np.isin(seen, declared).all():
                raise ValueError(f"classes lacks the labels {list(np.setdiff1d(seen, declared)[:5])}")
            if self.objective not in _DIRECTED:
                seen = declared
            elif len(declared) > len(seen):
                raise ValueError(
                    f"the {self.objective} loss needs the classes -1, 0 and 1, got {declared[:5]}"
                )
        self.classes_ = seen
        codes = self._codes(y)
        self._weights = self._class_weights(codes)
        if eval_set is not None:
            eval_set = (eval_set[0], self._codes(np.asarray(eval_set[1])), *eval_set[2:])
        super().fit(X, codes, eval_set=eval_set, **kwargs)
        return self

    def predict_proba(
        self,
        X: np.ndarray,
        *,
        X_future: np.ndarray | None = None,
        init_score: np.ndarray | None = None,
    ) -> np.ndarray:
        """Probabilities laid out like the training ``y``, plus a last axis for ``classes_``."""
        return super().predict(X, X_future=X_future, init_score=init_score)

    def predict(
        self,
        X: np.ndarray,
        *,
        X_future: np.ndarray | None = None,
        init_score: np.ndarray | None = None,
    ) -> np.ndarray:
        """The most likely label, laid out like the training ``y``."""
        scores = self.predict_proba(X, X_future=X_future, init_score=init_score)
        return self.classes_[scores.argmax(axis=-1)]

    def _seen(self, y: np.ndarray) -> np.ndarray:
        """The labels in ``y``."""
        seen = np.unique(y[~self._absent(y)])
        if seen.dtype.kind == "f" and (seen == np.round(seen)).all():
            seen = seen.astype(int)  # Whole numbers that shared an array with NaN.
        return seen

    def _declared(self, y: np.ndarray) -> dict[str, Any]:
        """The parameter ``classes`` with which training on a part of ``y`` knows all of its labels."""
        if self.classes is not None or self.objective in _DIRECTED:
            return {}
        return {"classes": self._seen(y)}

    def _absent(self, y: np.ndarray) -> np.ndarray:
        """Which labels are missing: NaN, None, infinities and the parameter ``missing``."""
        if y.dtype.kind not in "fiuO":
            return np.zeros(y.shape, bool)
        out = y != y  # Only NaN differs from itself.
        for code in (None, np.inf, -np.inf, self.missing):
            out = out | (y == code)
        return out.astype(bool)

    def _codes(self, y: np.ndarray) -> np.ndarray:
        """Position of every label in ``classes_``; NaN where it is missing."""
        missing = self._absent(y)
        labels = y[~missing]
        if not np.isin(labels, self.classes_).all():
            new = np.setdiff1d(labels, self.classes_)
            raise ValueError(f"labels {list(new[:5])} are not in training")
        out = np.full(y.shape, np.nan, np.float32)
        out[~missing] = np.searchsorted(self.classes_, labels)
        return out

    def _class_weights(self, codes: np.ndarray) -> list[float]:
        given, n = self.class_weight, len(self.classes_)
        if given is None:
            return [1.0] * n
        if isinstance(given, str) and given == "balanced":
            count = np.bincount(codes[~np.isnan(codes)].astype(int), minlength=n)
            return (count.sum() / ((count > 0).sum() * np.maximum(count, 1))).tolist()
        if not isinstance(given, Mapping) or any(k not in self.classes_ for k in given):
            raise ValueError(
                f"class_weight must be 'balanced' or map labels among {list(self.classes_)}, got {given!r}"
            )
        return [float(given.get(c, 1.0)) for c in self.classes_.tolist()]

    def _core_objective(self) -> Any:
        loss = {
            "log_loss": "logloss",
            "focal": {"focal": self.gamma},
            "opposite_penalty": {"opposite_penalty": self.mu},
            "wrong_side": {"wrong_side": self.mu},
        }
        return {"classes": {"loss": loss[self.objective], "weights": self._weights}}

    def _core_start(self) -> str:
        if not isinstance(self.boost_from, str) or self.boost_from not in _STARTS:
            raise ValueError(f"boost_from must be one of {_STARTS} for classes, got {self.boost_from!r}")
        return "auto" if self.boost_from == "prior" else self.boost_from

    def _last_axis(self) -> list[int]:
        return [len(self.classes_)]

    def _state(self) -> dict[str, Any]:
        state = super()._state()
        if isinstance(self.class_weight, Mapping):  # JSON only has text as keys.
            state["class_weight"] = [[k, v] for k, v in self.class_weight.items()]
        return state

    @classmethod
    def _from_state(cls, state: dict[str, Any], transform: Any = None) -> HBoostClassifier:
        if isinstance(state["class_weight"], list):
            state["class_weight"] = {}, state["class_weight"]
        model = super()._from_state(state, transform)
        if isinstance(model.class_weight, tuple):
            model.class_weight = dict(model.class_weight[1])
        if hasattr(model, "classes_"):
            model.classes_ = np.array(model.classes_)
        return model
