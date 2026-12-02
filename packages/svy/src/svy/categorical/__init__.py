from .base import Categorical
from .ranktest import RankTest, RankTestRow
from .table import CellEst, Table, TableStats
from .ttest import GroupLevels, TTest, TTestEst, TTestRow


__all__ = [
    "Categorical",
    "Table",
    "CellEst",
    "TableStats",
    "TTest",
    "TTestEst",
    "TTestRow",
    "GroupLevels",
    "RankTest",
    "RankTestRow",
]


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from svy.errors._api import UnknownNameError

    raise UnknownNameError.unknown(
        owner="svy.categorical", label="svy.categorical", name=name, available=__all__
    )
