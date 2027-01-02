"""Boosted trees that forecast how likely a target is to pass thresholds."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ._classifier import _NUMBERS, HBoostClassifier
from ._model import HBoost, _keeps_state_on_error, _plain


class HBoostExceedance(HBoostClassifier):
    """Gradient boosted trees that forecast the probability of passing each of several thresholds.

    One model learns which interval between the thresholds a target falls into, and adds up the
    probabilities of the intervals beyond a threshold. A threshold further from zero is therefore never
    more likely to be passed than a nearer one on the same side.

    Parameters
    ----------
    thresholds
        Numbers other than 0. A target passes a positive one by being at least as large, and a negative one
        by being at least as low: with ``[-50, 50]``, the forecasts are ``P(y <= -50)`` and ``P(y >= 50)``.
        Their sum is the probability of a size of 50 or more in either direction.
    **params
        Those of ``HBoost`` that do not need a numeric target. ``normalize`` scales the inputs. ``boost_from`` is
        ``"prior"``, ``"majority"`` or ``"minority"``, as for ``HBoostClassifier``. The classes are the intervals
        between the thresholds.
    """

    _kind = "HBoostExceedance"

    def __init__(self, thresholds: Sequence[float], **params: Any) -> None:
        unknown = params.keys() - self._defaults().keys()
        if unknown:
            raise TypeError(f"HBoostExceedance does not take {', '.join(sorted(unknown))}")
        super().__init__(**params)
        self.thresholds = thresholds

    @classmethod
    def _defaults(cls) -> dict[str, Any]:
        own = {n: v for n, v in HBoost._defaults().items() if n not in _NUMBERS}
        return {"thresholds": None, "boost_from": "prior"} | own

    def __repr__(self) -> str:
        defaults = self._defaults()
        changed = {k: v for k, v in self.get_params().items() if k != "thresholds" and _plain(v) != defaults[k]}
        rest = "".join(f", {k}={v!r}" for k, v in changed.items())
        return f"HBoostExceedance({list(self.thresholds)!r}{rest})"

    @_keeps_state_on_error
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        eval_set: tuple[np.ndarray, ...] | None = None,
        **kwargs: Any,
    ) -> HBoostExceedance:
        """Train on windows in time order. The arguments are those of ``HBoost.fit``, except that there is
        no ``init_score``. ``y`` holds numbers, not classes."""
        if kwargs.get("init_score") is not None:
            raise ValueError("HBoostExceedance does not take an init_score")
        down, up = self._sides()
        y = self._intervals(y)
        labels = [y]
        if eval_set is not None:
            eval_set = (eval_set[0], self._intervals(eval_set[1]), *eval_set[2:])
            labels.append(eval_set[1])
        # Only targets that are exactly 0 have no direction, and most data has none of them.
        zero = any((a == 0).any() for a in labels)
        self.classes = [c for c in range(-len(down) - 1, len(up) + 2) if c or zero]
        super().fit(X, y, eval_set=eval_set, **kwargs)
        return self

    def predict(
        self, X: np.ndarray, *, X_future: np.ndarray | None = None, conditional: bool = False
    ) -> np.ndarray:
        """Probabilities laid out like the training ``y``, plus a last axis for ``thresholds``.

        With ``conditional`` they are those for a target with the sign of the threshold, such as
        ``P(y >= 50 | y > 0)``."""
        p = self.predict_proba(X, X_future=X_future).astype(float)
        down, up = self._sides()
        out = np.empty((*p.shape[:-1], len(self.thresholds)), np.float32)
        thresholds = np.asarray(self.thresholds, float)
        # Added up from the outside, so that rounding cannot disturb the order.
        for sign, cuts, p in ((-1, down, p), (1, up, p[..., ::-1])):
            beyond = np.minimum(np.cumsum(p[..., : len(cuts) + 1], axis=-1), 1)
            whole = beyond[..., -1:]
            if conditional:
                beyond = np.divide(beyond, whole, out=np.zeros_like(beyond), where=whole > 0)
            own = np.flatnonzero(sign * thresholds > 0)
            out[..., own] = beyond[..., len(cuts) - 1 - np.searchsorted(cuts, sign * thresholds[own])]
        return out

    def _sides(self) -> tuple[np.ndarray, np.ndarray]:
        """The sizes of the negative and of the positive thresholds, in rising order."""
        cuts = np.asarray(self.thresholds, float)
        if cuts.ndim != 1 or not len(cuts) or not np.isfinite(cuts).all() or not cuts.all():
            raise ValueError(f"thresholds must be a list of numbers other than 0, got {self.thresholds!r}")
        if len(np.unique(cuts)) < len(cuts):
            raise ValueError(f"thresholds must differ from each other, got {self.thresholds!r}")
        return np.sort(-cuts[cuts < 0]), np.sort(cuts[cuts > 0])

    def _events(self) -> list[list[bool]]:
        down, up = self._sides()
        out = []
        for threshold in np.asarray(self.thresholds, float):
            sign, cuts = (1, up) if threshold > 0 else (-1, down)
            # Interval ``n`` on a side passes its ``n - 1`` nearest thresholds.
            out.append((sign * self.classes_ >= np.searchsorted(cuts, sign * threshold) + 2).tolist())
        return out

    def _absent(self, y: np.ndarray) -> np.ndarray:
        return np.isnan(y)  # The number of an interval may equal ``missing``.

    def _intervals(self, y: np.ndarray) -> np.ndarray:
        """Number of the interval of every target, counted from zero: 1 up to the first positive
        threshold, 2 from there to the next, and the same with a minus sign on the other side."""
        y = np.asarray(y)
        if y.dtype.kind != "f":
            y = y.astype(float)
        known = np.isfinite(y) & (True if self.missing is None else y != y.dtype.type(self.missing))
        out = np.zeros(y.shape)
        for sign, cuts in zip((-1, 1), self._sides()):
            own = sign * y > 0
            # In the precision of the targets, or some equal to a threshold would miss it.
            out[own] = sign * (1 + np.searchsorted(cuts.astype(y.dtype), sign * y[own], side="right"))
        return np.where(known, out, np.nan)
