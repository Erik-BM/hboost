"""Where to train: the core that comes with hBoost, or the one of the package hboost-cuda."""

from __future__ import annotations

import re
from importlib.metadata import version
from types import ModuleType

from . import _core

# Not --upgrade "hboost[cuda]": pip then keeps an older hboost-cuda.
_UPGRADE = "pip install --upgrade hboost hboost-cuda"


def _parse(device: str) -> tuple[str, list[int] | None]:
    """The kind of ``device``, and the GPUs it names: None for the first one alone, and ``[]`` for all."""
    if isinstance(device, str):
        if device in ("cpu", "cuda"):
            return device, None
        if device == "cuda:all":
            return "cuda", []
        named = re.fullmatch(r"cuda:(\d+(,\d+)*)", device, re.ASCII)
        if named:
            numbers = sorted(int(n) for n in named[1].split(","))
            # The core keeps them as the bits of one number.
            if len(set(numbers)) == len(numbers) and numbers[-1] <= 63:
                return "cuda", numbers
    raise ValueError(f'device must be "cpu", "cuda", "cuda:all" or GPUs such as "cuda:0,1", got {device!r}')


def gpus(device: str) -> list[int] | None:
    """The GPUs that ``device`` chooses, as ``fit`` of hboost-cuda takes them."""
    return _parse(device)[1]


def core(device: str) -> ModuleType:
    """The module whose ``fit`` trains on ``device``. It never falls back to another one."""
    if _parse(device)[0] == "cpu":
        return _core
    try:
        import hboost_cuda
    except ModuleNotFoundError as e:
        if e.name != "hboost_cuda":
            raise
        raise ImportError('device="cuda" needs another package: pip install "hboost[cuda]"') from None
    own, other = version("hboost"), hboost_cuda.__version__
    if own != other:
        raise ImportError(f"hboost {own} cannot use hboost-cuda {other}; they need the same version: {_UPGRADE}")
    return hboost_cuda._core
