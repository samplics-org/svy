# src/svy/glm/__init__.py

from svy.core.result_list import ResultList
from svy.glm.base import GLM
from svy.glm.glm import GLMCoef, GLMFit, GLMStats
from svy.glm.margins import GLMMargins
from svy.glm.multinomial import MultinomialFit, MultinomialStats
from svy.glm.ordinal import OrdinalFit, OrdinalStats
from svy.glm.parallel import ParallelTest, ParallelTestRow
from svy.glm.prediction import GLMPred


__all__ = [
    "GLM",
    "GLMFit",
    "GLMPred",
    "GLMCoef",
    "GLMStats",
    "GLMMargins",
    "MultinomialFit",
    "MultinomialStats",
    "OrdinalFit",
    "OrdinalStats",
    "ParallelTest",
    "ParallelTestRow",
    "ResultList",
]


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from svy.errors._api import UnknownNameError

    raise UnknownNameError.unknown(owner="svy.glm", label="svy.glm", name=name, available=__all__)
