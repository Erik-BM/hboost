"""What every input contributes to a forecast."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

_BY = ("feature", "lag")


@dataclass(frozen=True)
class Explanation:
    """Why forecasts came out as they did: ``base`` plus the sum of ``values`` over the last axis is the
    forecast. The page on explaining forecasts tells on which scale that holds.

    Attributes
    ----------
    base
        The forecast before the model knows any input, laid out like the forecast itself. It differs between
        the steps of the horizon.
    values
        What each input adds to that, on an axis after those of ``base``.
    inputs
        One dictionary per entry of that axis. ``kind`` tells whether it belongs to the ``"past"``, the
        ``"future"`` or something else, and ``feature`` is the number of the feature.
    """

    base: np.ndarray
    values: np.ndarray
    inputs: list[dict[str, Any]]

    def importance(self) -> np.ndarray:
        """The mean size of the contributions over all windows. The other axes stay, so there is a number for
        every step of the horizon and every input."""
        return np.abs(self.values).mean(axis=0, dtype=float)


def grouped(
    found: Sequence[dict[str, Any]], sizes: Sequence[int], by: str
) -> tuple[list[dict[str, Any]], list[int | None]]:
    """The inputs to tell apart, and to which of them each entry of ``feature_importances()`` belongs. The
    forecast step is none: every explanation is for a given one. ``sizes`` are the numbers of past and of
    future features."""
    if by not in _BY:
        raise ValueError(f"by must be one of {_BY}, got {by!r}")
    inputs = []
    if by == "feature":
        inputs = [dict(kind=kind, feature=f) for kind, n in zip(("past", "future"), sizes) for f in range(n)]
    groups: list[int | None] = []
    for item in found:
        if item["kind"] == "step":
            groups.append(None)
            continue
        if by == "lag":
            own = {k: v for k, v in item.items() if k not in ("gain", "splits")}
        elif "feature" in item:
            ahead = item["kind"].startswith("future")
            own = dict(kind="future" if ahead else "past", feature=item["feature"])
        else:
            own = dict(kind=item["kind"])  # Forecasts of nearby steps.
        if own not in inputs:
            inputs.append(own)
        groups.append(inputs.index(own))
    return inputs, groups
