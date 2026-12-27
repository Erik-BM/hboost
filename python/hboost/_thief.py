"""Temporal hierarchy (THieF): forecast the mean of a day, then its blocks, then its hours."""

from __future__ import annotations

import json
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from . import _budget, _transform
from ._encode import Encoders
from ._model import HBoost, _keeps_state_on_error, _plain, _same_length, _targets, _weights, _windows, constant
from ._scale import Scaler

_LEVELS = ("period", "blocks", "steps", "direct")


class Thief:
    """A cascade of models over a temporal hierarchy, averaged with a direct model.

    One model forecasts the mean of every period, the next how the mean of each block of steps
    (such as peak and off-peak hours) differs from it, and the last how every step differs from its
    block. All of them also see the inputs split up in the same way. The sum makes other mistakes
    than a model that forecasts the steps directly, so the average of the two beats either.

    Parameters
    ----------
    model
        An unfitted ``HBoost`` whose parameters every level uses. The levels above the steps use
        ``strategy="trajectory"`` unless ``levels`` changes it. Baselines, quantiles, monotonic constraints
        and a ``target_order`` do not survive the split and are refused. ``transform``, ``normalize``, ``missing`` and
        encodings apply once, before the split.
    blocks
        One label per step of a period; steps with the same label form a block.
    period
        Steps per period. The horizon must be a multiple of it, and every window's forecast should start at
        the beginning of a period.
    direct
        Weight in [0, 1) of the direct model; 0 leaves it out.
    levels
        Parameters that differ for some levels, e.g. ``{"period": {"max_leaves": 8}}``. The levels are
        ``"period"``, ``"blocks"``, ``"steps"`` and ``"direct"``.

    Attributes
    ----------
    models_
        The model of each level.
    """

    def __init__(
        self,
        model: HBoost,
        blocks: Sequence[Hashable],
        *,
        period: int = 24,
        direct: float = 0.5,
        levels: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.model = model
        self.blocks = blocks
        self.period = period
        self.direct = direct
        self.levels = levels

    def __repr__(self) -> str:
        return (
            f"Thief({self.model!r}, blocks={list(self.blocks)!r}, period={self.period}, "
            f"direct={self.direct}, levels={self.levels!r})"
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
    ) -> Thief:
        """Train every level. The arguments are those of ``HBoost.fit``. The levels share the ``budget``
        equally, and what one leaves goes to those after it.

        A period with missing targets only trains the direct model.
        """
        end = None if budget is None else _budget.deadline(budget)
        models, missing = self._new_models(), self.model.missing
        X, y = _windows(X, "X", missing), np.asarray(y)
        X_future = None if X_future is None else _windows(X_future, "X_future", missing)
        self._encoders = Encoders.fit(self.model, X, X_future)
        if self._encoders is not None:
            X, X_future = self._encoders.apply(X, X_future)
        layout, squeeze, y = y.shape, y.ndim == 2, _targets(y, False, missing)
        weight = _weights(sample_weight, layout, y.shape)
        self._check_shapes(X, y.shape[1])
        history = models["steps"].target_features
        self._history = list(range(y.shape[2]) if history is None else map(int, history))
        horizon, transform = y.shape[1], self.model.transform
        if transform is not None:
            y = _transform.target(transform, y)
            X = _transform.history(transform, X, self._history)
        self._scaler = None
        if self.model.normalize != "none":
            n_future = 0 if X_future is None else X_future.shape[2]
            self._scaler = Scaler.fit(
                self.model.normalize,
                X,
                n_future,
                self._history,
                self.model.normalize_future,
                self.model.objective,
                [] if self._encoders is None else self._encoders.encoded(),
            )

        def prepare(X, y, X_future=None, weight=None):
            """The past, and every level's weights, future inputs and targets."""
            _same_length(X=X, y=y, X_future=X_future)
            X, X_future, levels = self._scaled_inputs(X, X_future, horizon)
            if levels is not None:
                weight = self._scaler.weigh(weight, y, levels)[0]
                y = self._scaler.shrink(y, levels)
            weight = dict.fromkeys(_LEVELS) if weight is None else self._split_weights(weight)
            return (X, weight, self._inputs(X, X_future, horizon, levels), self._split_targets(y))

        X, weight, inputs, targets = prepare(X, y, X_future, weight)
        held_out = None
        if eval_set is not None:
            ex, ey, *rest = eval_set
            if any(a is not None for a in rest[2:]):
                raise ValueError("Thief does not take an init_score; leave it out of eval_set")
            rest = rest[:2]
            ex, layout = _windows(ex, "eval X", missing), np.shape(ey)
            ey = _targets(np.asarray(ey), False, missing)
            if ey.shape[1:] != y.shape[1:]:
                raise ValueError(f"eval y has shape {ey.shape}, expected (N, {y.shape[1]}, {y.shape[2]})")
            if rest and rest[0] is not None:
                rest[0] = _windows(rest[0], "eval X_future", missing)
            if len(rest) > 1:
                rest[1] = _weights(rest[1], layout, ey.shape)
            if self._encoders is not None:
                ex, ahead = self._encoders.apply(ex, rest[0] if rest else None)
                rest = [ahead, *rest[1:]]
            if transform is not None:
                ey = _transform.apply(transform[0], ey, "transform")
                ex = _transform.history(transform, ex, self._history)
            held_out = prepare(ex, ey, *rest)
        for k, (level, model) in enumerate(models.items()):
            model._n_series = y.shape[2]
            on = None
            if held_out is not None:
                ex, ew, e_inputs, e_targets = held_out
                on = (ex, e_targets[level], e_inputs[level], ew[level])
            model.fit(
                X,
                targets[level],
                X_future=inputs[level],
                sample_weight=weight[level],
                eval_set=on,
                budget=None if end is None else _budget.share(end, len(models) - k),
            )
        self.models_ = models
        self._squeeze = squeeze
        self._shape = y.shape[1:]
        return self

    def predict(self, X: np.ndarray, *, X_future: np.ndarray | None = None) -> np.ndarray:
        """Forecasts laid out like the training ``y``."""
        both, levels = self._forecasts(X, X_future)
        out = both[0]
        if len(both) > 1:
            out = (1 - self.direct) * both[0] + self.direct * both[1]
        out = self._restored(out, levels)
        return (out[:, :, 0] if self._squeeze else out).astype(np.float32)

    def _forecasts(self, X: np.ndarray, X_future: np.ndarray | None) -> tuple[list[np.ndarray], Any]:
        """The forecast of the cascade and, if there is one, of the direct model, both on the scale of
        training, and what ``_restored`` needs to turn them back."""
        if not hasattr(self, "models_"):
            raise ValueError("this Thief is not fitted yet")
        missing = self.model.missing
        X = _windows(X, "X", missing)
        horizon, n_targets = self._shape
        self._check_shapes(X, horizon)
        X_future = None if X_future is None else _windows(X_future, "X_future", missing)
        _same_length(X=X, X_future=X_future)
        if self._encoders is not None:
            X, X_future = self._encoders.apply(X, X_future)
        if self.model.transform is not None:
            X = _transform.history(self.model.transform, X, self._history)
        X, X_future, levels = self._scaled_inputs(X, X_future, horizon)
        inputs = self._inputs(X, X_future, horizon, levels)
        part = {k: np.asarray(m.predict(X, X_future=inputs[k]), float) for k, m in self.models_.items()}
        share, member = self._members()
        steps = part["steps"].reshape(len(X), -1, self.period, n_targets)
        blocks = part["blocks"].reshape(len(X), -1, len(share), n_targets)
        # What a level says about the mean of the level above belongs to that level's model.
        steps = steps - (member.T @ steps)[:, :, self._codes()]
        blocks = blocks - (share[:, None] * blocks).sum(axis=2, keepdims=True)
        out = part["period"][:, :, None] + blocks[:, :, self._codes()] + steps
        both = [out.reshape(len(X), horizon, n_targets)]
        if "direct" in part:
            both.append(part["direct"])
        return both, levels

    def _restored(self, out: np.ndarray, levels: Any) -> np.ndarray:
        """A forecast in the units of the target."""
        if levels is not None:
            out = self._scaler.restore(out, levels)
        if self.model.transform is not None:
            out = _transform.restore(self.model.transform, out)
        return out

    def save(self, path: str | Path) -> None:
        """Write the parameters and all models to a JSON file, except the functions of ``transform``."""
        if not hasattr(self, "models_"):
            raise ValueError("this Thief is not fitted yet")
        Path(path).write_text(json.dumps(self._state(), default=_plain))

    @classmethod
    def load(cls, path: str | Path, *, transform: _transform.Transform | None = None) -> Thief:
        """Read a saved model. ``transform`` is needed again if the model had one."""
        return cls._from_state(json.loads(Path(path).read_text()), transform)

    def _state(self) -> dict[str, Any]:
        return self.__dict__ | {
            "blocks": list(self.blocks),
            "_encoders": None if self._encoders is None else asdict(self._encoders),
            "_scaler": None if self._scaler is None else asdict(self._scaler),
            "model": self.model._state(),
            "models_": {level: m._state() for level, m in self.models_.items()},
        }

    @classmethod
    def _from_state(cls, state: dict[str, Any], transform: _transform.Transform | None = None) -> Thief:
        state["model"] = HBoost._from_state(state["model"], transform)
        state["models_"] = {k: HBoost._from_state(m) for k, m in state["models_"].items()}
        for name, kind in (("_scaler", Scaler), ("_encoders", Encoders)):
            state[name] = None if state[name] is None else kind(**state[name])
        thief = cls.__new__(cls)
        thief.__dict__.update(state)
        return thief

    def _new_models(self) -> dict[str, HBoost]:
        if self.model._labels:
            raise ValueError("Thief adds up forecasts, which must be numbers, not classes")
        if len(self.blocks) != self.period or len(set(self.blocks)) < 2:
            raise ValueError(f"blocks needs a label for each of {self.period} steps, and at least two labels")
        if not 0 <= self.direct < 1:
            raise ValueError(f"direct must be in [0, 1), got {self.direct}")
        levels = self.levels or {}
        if not set(levels) <= set(_LEVELS):
            raise ValueError(f"levels may only name {_LEVELS}, got {sorted(levels)}")
        if levels.get("direct") and not self.direct:
            raise ValueError("levels sets parameters of the direct model, but direct=0 leaves it out")
        self.model._check_scaling([])
        models = {}
        for level in _LEVELS if self.direct else _LEVELS[:-1]:
            params = self.model.get_params()
            if level in ("period", "blocks"):
                params |= {"strategy": "trajectory", "seasonal_lags": (), "neighbors": 0}
            if level in ("blocks", "steps") and not isinstance(params["boost_from"], str):
                params["boost_from"] = "zero"  # Differences do not share the level of the target.
            params |= levels.get(level, {})
            if params["objective"] == "quantile":
                raise ValueError("quantiles of the levels do not add up; use another objective")
            if params["objective"] == "mape":
                raise ValueError("mape needs the size of the target, which its parts lack; use l1")
            if params["baseline"] != "none":
                raise ValueError("Thief does not support a baseline")
            if params["target_order"] != "none":
                raise ValueError("a target_order on the levels does not carry over to their sum")
            if params["monotone"] is not None or params["monotone_future"] is not None:
                raise ValueError("monotone constraints on the levels do not carry over to their sum")
            whole = {"normalize": "none"} | dict.fromkeys(
                ("transform", "normalize_future", "categorical", "categorical_future", "missing")
            )
            for k in whole:
                own = getattr(self.model, k)
                if params[k] is not own and params[k] != own:
                    raise ValueError(f"{k} applies to all levels; set it on the model")
            if level in ("period", "direct"):
                params["boost_from"] = constant(params["boost_from"], self.model.normalize, self.model.transform)
            params |= whole
            models[level] = HBoost(**params)
        return models

    def _check_shapes(self, X: np.ndarray, horizon: int) -> None:
        if horizon % self.period or X.shape[1] < self.period:
            raise ValueError(
                f"the horizon ({horizon}) must be a multiple of the period ({self.period}) and the "
                f"input length ({X.shape[1]}) at least one period"
            )

    def _codes(self) -> np.ndarray:
        """Block number of every step in a period, in order of appearance."""
        labels = list(dict.fromkeys(self.blocks))
        return np.array([labels.index(b) for b in self.blocks])

    def _members(self) -> tuple[np.ndarray, np.ndarray]:
        """Each block's share of the period, and the weights that average the steps of a block."""
        member = np.eye(self._codes().max() + 1)[self._codes()]
        return member.mean(axis=0), member / member.sum(axis=0)

    def _split(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(N, days * period, C)`` as period means ``(N, days, C)``, blocks minus their period
        ``(N, days, blocks, C)`` and steps minus their block, shaped like ``a``. A missing value
        makes everything above it missing."""
        steps = np.asarray(a, float).reshape(len(a), -1, self.period, a.shape[2])
        blocks = self._members()[1].T @ steps
        period = steps.mean(axis=2)
        return (period, blocks - period[:, :, None], (steps - blocks[:, :, self._codes()]).reshape(a.shape))

    def _split_targets(self, y: np.ndarray) -> dict[str, np.ndarray]:
        period, blocks, steps = self._split(y)
        steps = np.where(np.isnan(np.repeat(period, self.period, axis=1)), np.nan, steps)
        return {
            "period": period,
            "blocks": blocks.reshape(*period.shape[:2], -1),
            "steps": steps,
            "direct": y,
        }

    def _split_weights(self, weight: np.ndarray) -> dict[str, np.ndarray]:
        """The weights of ``_split_targets``. A weight stands for the inverse of a variance, so that of
        a mean is the harmonic mean of its parts. Like a missing target, one without weight leaves
        its period to the direct model."""
        steps = np.asarray(weight, float).reshape(len(weight), -1, self.period, weight.shape[2])
        none = (steps == 0).any(axis=2, keepdims=True)
        noise = 1 / np.where(none, 1, steps)
        period, blocks = noise.mean(axis=2, keepdims=True), self._members()[1].T @ noise
        period, blocks, steps = (np.where(none, 0, 1 / a) for a in (period, blocks, noise))
        return {
            "period": period[:, :, 0],
            "blocks": blocks.reshape(*period.shape[:2], -1),
            "steps": steps.reshape(weight.shape),
            "direct": weight,
        }

    def _scaled_inputs(self, X: np.ndarray, X_future: np.ndarray | None, horizon: int) -> tuple:
        """Both inputs, and the center and scale of every window if the model normalises."""
        if self._scaler is None:
            return X, X_future, None
        levels = self._scaler.levels(X)
        return (self._scaler.past(X, levels), self._scaler.ahead(X_future, levels, horizon), levels)

    def _inputs(
        self, X: np.ndarray, X_future: np.ndarray | None, horizon: int, levels: Any
    ) -> dict[str, Any]:
        """The future inputs of every level. The levels of the past travel with them, repeated."""
        n, days = len(X), horizon // self.period
        whole = X.shape[1] // self.period * self.period
        period, blocks, steps = self._split(X[:, X.shape[1] - whole :])
        # The last block follows from the others.
        above = [period.reshape(n, -1), blocks[:, :, :-1].reshape(n, -1)]
        own = steps[:, :, self._history].reshape(n, -1, self.period, len(self._history))
        within = [np.tile(own.transpose(0, 2, 1, 3).reshape(n, self.period, -1), (1, days, 1))]
        future = []
        if X_future is not None:
            if X_future.shape[1] != horizon:
                raise ValueError(f"X_future must cover {horizon} steps, got {X_future.shape[1]}")
            f_period, f_blocks, f_steps = self._split(X_future)
            future = [X_future]
            above += [f_period.reshape(n, -1), f_blocks[:, :, :-1].reshape(n, -1)]
            within.append(f_steps)
        above = np.hstack(above)
        flat = np.hstack([f.reshape(n, -1) for f in future] + [above])
        upper = np.repeat(flat[:, None], days, axis=1).astype(np.float32)
        lower = np.concatenate([*future, np.repeat(above[:, None], horizon, axis=1), *within], axis=2)
        lower = lower.astype(np.float32)
        direct = X_future
        if levels is not None:
            changes = {k: (self.levels or {}).get(k, {}) for k in ("steps", "direct")}
            own = {k: p.get("strategy", self.model.strategy) == "step" for k, p in changes.items()}
            upper = self._scaler.with_levels(upper, levels, days, False)
            lower = self._scaler.with_levels(lower, levels, horizon, own["steps"])
            direct = self._scaler.with_levels(direct, levels, horizon, own["direct"])
        return {"period": upper, "blocks": upper, "steps": lower, "direct": direct}
