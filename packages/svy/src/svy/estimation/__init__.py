from svy.core.result_list import ResultList

from .base import Estimation
from .contrast import Contrast, ContrastEst, ContrastExpr, estd
from .estimate import Estimate, ParamEst


__all__ = [
    "Estimation",
    "Estimate",
    "ResultList",
    "ParamEst",
    "Contrast",
    "ContrastEst",
    "ContrastExpr",
    "estd",
]


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from svy.errors._api import UnknownNameError

    raise UnknownNameError.unknown(
        owner="svy.estimation", label="svy.estimation", name=name, available=__all__
    )
