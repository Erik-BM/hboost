"""The core of hBoost that trains on an NVIDIA GPU. ``HBoost(device="cuda")`` uses it."""

from importlib.metadata import version

from . import _core

__version__ = version("hboost-cuda")

__all__ = ["_core"]
