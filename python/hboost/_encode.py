"""Categorical inputs as numbers that trees can split on."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._windows import compact, cut

Encoding = str | Callable[[np.ndarray], Any]
Categorical = Sequence[int] | Mapping[int, Encoding]

NAMES = ("fourier", "onehot", "ordinal", "count")
_LARGEST = 2**24  # Below it, single precision holds every whole number.


@dataclass
class Encoders:
    """A table per categorical feature, with a row of numbers for each category.

    The first number takes the place of the category, so that other features keep their positions,
    and the others follow behind the last feature.
    """

    past: list[dict[str, Any]]
    future: list[dict[str, Any]]
    sizes: list[int]  # Features of both inputs before encoding.

    @classmethod
    def fit(cls, model: Any, X: np.ndarray, X_future: np.ndarray | None) -> Encoders | None:
        """Tables for the categorical features that ``model`` names; None if there are none."""
        n_future = 0 if X_future is None else X_future.shape[2]
        past = _named(model.categorical, X.shape[2], "categorical")
        future = _named(model.categorical_future, n_future, "categorical_future")
        if not past and not future:
            return None
        _check(model, past, future)
        return cls(
            [_table(X, f, how, model, 0) for f, how in past.items()],
            [_table(X_future, f, how, model, 1) for f, how in future.items()],
            [X.shape[2], n_future],
        )

    def apply(self, X: np.ndarray, X_future: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        got = [X.shape[2], 0 if X_future is None else X_future.shape[2]]
        for name, n, want in zip(("X", "X_future"), got, self.sizes):
            if n != want:
                raise ValueError(f"{name} has {n} features, expected {want}")
        return _encoded(X, self.past), None if X_future is None else _encoded(X_future, self.future)

    def encoded(self) -> list[int]:
        """Positions of the encoded columns of the past."""
        n = self.sizes[0]
        return [t["feature"] for t in self.past] + list(range(n, n + _extra(self.past)))

    def source(self, column: int, ahead: bool) -> tuple[int, int | None]:
        """The feature that a column came from, and the number of the encoding that it holds."""
        at = self.sizes[ahead]
        for t in self.future if ahead else self.past:
            more = len(t["table"][0]) - 1
            if column == t["feature"]:
                return column, 0
            if at <= column < at + more:
                return t["feature"], column - at + 1
            at += more
        return column, None


def _named(given: Categorical | None, n_features: int, name: str) -> dict[int, Encoding]:
    if given is None:
        return {}
    if not isinstance(given, Mapping):
        given = dict.fromkeys(given, "fourier")
    given = {int(f): how for f, how in sorted(given.items())}
    if any(not 0 <= f < n_features for f in given):
        raise ValueError(f"{name} names features {list(given)}, but there are {n_features}")
    for how in given.values():
        if not callable(how) and how not in NAMES:
            raise ValueError(f"unknown encoding {how!r}; use one of {NAMES} or a function")
    return given


def _check(model: Any, past: Mapping[int, Any], future: Mapping[int, Any]) -> None:
    """Settings that read a feature as a quantity cannot take a categorical one."""
    if model.fourier_dim < 1:
        raise ValueError(f"fourier_dim must be positive, got {model.fourier_dim}")
    pairs = (model.normalize_future or {}).items()
    if any(int(f) in future or int(p) in past for f, p in pairs):
        raise ValueError("normalize_future names a categorical feature")
    for name, own in (("monotone", past), ("monotone_future", future)):
        signs = getattr(model, name)
        signs = signs if isinstance(signs, Mapping) else dict(enumerate(() if signs is None else signs))
        if any(sign and int(f) in own for f, sign in signs.items()):
            raise ValueError(f"{name} names a categorical feature")
    needs = model.baseline != "none" or model.transform is not None or model.normalize != "none"
    # Without names, at least the first feature holds the history of a target.
    history = [0] if model.target_features is None else model.target_features
    if needs and not model._labels and any(int(f) in past for f in history):
        raise ValueError("a feature with the history of a target cannot be categorical")


def _table(X: np.ndarray, feature: int, how: Encoding, model: Any, side: int) -> dict[str, Any]:
    codes = compact(X[:, :, feature : feature + 1])[0]
    values, counts = np.unique(codes[~np.isnan(codes)], return_counts=True)
    n = len(values)
    if not n:
        raise ValueError(f"categorical feature {feature} has no values")
    if np.abs(values).max() >= _LARGEST:
        name = ("categorical", "categorical_future")[side]
        raise ValueError(
            f"{name} feature {feature} holds the code {values[np.abs(values).argmax()]:.0f}, but from {_LARGEST} on "
            "different codes can become the same 32-bit number; give the categories smaller numbers"
        )
    if callable(how):
        table = np.asarray(how(values.astype(float)), float)
        if table.ndim not in (1, 2) or len(table) != n or table.size == 0:
            raise ValueError(
                f"an encoding must return one row for each of the {n} categories, got shape {table.shape}"
            )
        if not np.isfinite(table).all():
            raise ValueError("an encoding must return finite numbers")
    elif how == "onehot":
        table = np.eye(n)
    elif how == "ordinal":
        table = np.arange(n)
    elif how == "count":
        table = counts / counts.sum()
    else:
        # Random Fourier features of the one-hot vector: products of two rows approximate a
        # Gaussian kernel, for which all categories are equally far apart.
        rng = np.random.default_rng([model.seed, side, feature])
        phase = rng.uniform(0, 2 * np.pi, model.fourier_dim)
        waves = rng.normal(size=(n, model.fourier_dim))
        table = np.sqrt(2 / model.fourier_dim) * np.cos(waves + phase)
    return dict(feature=feature, values=values.tolist(), table=table.reshape(n, -1).tolist())


def _extra(tables: Sequence[Mapping[str, Any]]) -> int:
    return sum(len(t["table"][0]) - 1 for t in tables)


def _encoded(X: np.ndarray, tables: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """``X`` with its categories replaced. Overlapping windows stay views of one series."""
    if not tables:
        return X
    values, n_features, _, length, stride = compact(X)
    series = values.reshape(-1, n_features)
    out = np.empty((len(series), n_features + _extra(tables)), np.float32)
    out[:, :n_features] = series
    at = n_features
    for t in tables:
        known, table = np.array(t["values"], np.float32), np.array(t["table"], np.float32)
        codes = series[:, t["feature"]]
        row = np.minimum(np.searchsorted(known, codes), len(known) - 1)
        numbers = np.where((known[row] == codes)[:, None], table[row], np.nan)
        out[:, t["feature"]] = numbers[:, 0]
        out[:, at : at + table.shape[1] - 1] = numbers[:, 1:]
        at += table.shape[1] - 1
    return cut(out, length, stride)
