# src/svy/core/__init__.py
"""Core types that live only here: test distributions, describe and singleton reports,
the weight-adjustment record, and the expression type ``col()`` returns."""

from svy.core.containers import ChiSquare, FDist
from svy.core.describe import DescribeResult
from svy.core.design import WgtAdjustment
from svy.core.expr import Expr
from svy.core.singleton import SingletonInfo, StratumInfo


__all__ = [
    "ChiSquare",
    "FDist",
    "DescribeResult",
    "WgtAdjustment",
    "Expr",
    "SingletonInfo",
    "StratumInfo",
]


# Names svy.core re-exported before 2026.0, by their one home.
_HOMES = {
    **dict.fromkeys(
        [
            "Sample",
            "Design",
            "PopSize",
            "Singleton",
            "RepWeights",
            "BootstrapWgts",
            "BrrWgts",
            "JackknifeWgts",
            "SdrWgts",
            "combine_samples",
            "Cat",
            "Cross",
            "RE",
            "Threshold",
            "col",
            "cols",
            "lit",
            "when",
            "coalesce",
            "concat_str",
            "date",
            "all_horizontal",
            "any_horizontal",
            "sum_horizontal",
            "min_horizontal",
            "max_horizontal",
        ],
        "svy",
    ),
    **dict.fromkeys(
        [
            "CaseStyle",
            "DistFamily",
            "LetterCase",
            "LinkFunction",
            "MeasurementType",
            "OnePropSizeMethod",
            "PopParam",
            "PPSMethod",
            "QuantileMethod",
            "SingletonMethod",
            "RankScoreMethod",
            "TableUnits",
        ],
        "svy.enums",
    ),
    **dict.fromkeys(["Category", "DF", "DT", "Number", "RepWgts", "Feature"], "svy.typing"),
}


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from svy.errors._api import UnknownNameError

    if name in _HOMES:
        raise UnknownNameError.renamed(
            label="svy.core", name=name, new=f"{_HOMES[name]}.{name}", since="2026.0"
        )
    raise UnknownNameError.unknown(
        owner="svy.core", label="svy.core", name=name, available=__all__
    )
