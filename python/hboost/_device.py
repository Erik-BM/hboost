"""Where to train: the core that comes with hBoost, or the one of the package hboost-cuda."""

from __future__ import annotations

from importlib.metadata import version
from types import ModuleType

from . import _core

# Not --upgrade "hboost[cuda]": pip then keeps an older hboost-cuda.
_UPGRADE = "pip install --upgrade hboost hboost-cuda"


def core(device: str) -> ModuleType:
    """The module whose ``fit`` trains on ``device``. It never falls back to another one."""
    if device == "cpu":
        return _core
    if device != "cuda":
        raise ValueError(f'device must be "cpu" or "cuda", got {device!r}')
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
