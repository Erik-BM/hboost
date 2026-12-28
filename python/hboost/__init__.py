from importlib.metadata import version

from ._classifier import HBoostClassifier
from ._ensembler import Ensembler
from ._exceedance import HBoostExceedance
from ._explain import Explanation
from ._model import HBoost
from ._thief import Thief
from ._tune import TuneResult, tune
from ._windows import WindowSet, make_windows, rolling_origin_splits

__version__ = version("hboost")

__all__ = [
    "Ensembler",
    "Explanation",
    "HBoost",
    "HBoostClassifier",
    "HBoostExceedance",
    "Thief",
    "TuneResult",
    "WindowSet",
    "make_windows",
    "rolling_origin_splits",
    "tune",
]
