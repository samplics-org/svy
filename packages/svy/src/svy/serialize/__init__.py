# src/svy/serialize/__init__.py
"""
svy.serialize — stable, versioned serialization for svy result objects.

Public API::

    from svy.serialize import serialize, to_json, to_dict, from_json, from_dict, to_design, to_polars

    data = serialize(result)       # -> ResultData (kind-tagged struct)
    js   = to_json(result)         # -> bytes
    d    = to_dict(result)         # -> dict[str, Any]
    data = from_json(js)           # -> ResultData
    data = from_dict(d)            # -> ResultData
    df   = to_polars(data)         # -> pl.DataFrame, as result.to_polars()

    js     = to_json(sample.design)        # a design, too
    design = to_design(from_json(js))      # -> the live Design back
    store  = to_meta(from_json(to_json(sample.meta)))  # and a sample's metadata

A payload records ``schema_version``; reading refuses one from another major version.
"""

from svy.serialize.serializers import (
    from_dict,
    from_json,
    serialize,
    to_design,
    to_dict,
    to_json,
    to_meta,
)
from svy.serialize.structs import (
    DESIGN_SCHEMA_VERSION,
    META_SCHEMA_VERSION,
    SCHEMA_VERSION,
    BootstrapWgtsData,
    BrrWgtsData,
    CellEstData,
    ChiSquareData,
    CoefPartData,
    ContrastData,
    ContrastEstData,
    DescribeResultData,
    DesignData,
    EstimateData,
    FDistData,
    FindingData,
    GLMCoefData,
    GLMFitData,
    GLMMarginsData,
    GLMPredData,
    GLMStatsData,
    GroupLevelsData,
    JackknifeWgtsData,
    LevelLabelData,
    MetaData,
    MultinomialEquationData,
    MultinomialFitData,
    MultinomialStatsData,
    OrdinalFitData,
    OrdinalStatsData,
    ParallelTestData,
    ParallelTestRowData,
    ParamEstData,
    PopSizeData,
    PowerData,
    RankTestData,
    RankTestRowData,
    RepWgtsData,
    ResultData,
    ResultListData,
    SampleSizeData,
    SdrWgtsData,
    SingletonData,
    TableData,
    TableStatsData,
    TDistData,
    TermData,
    TTestData,
    TTestEstData,
    TTestRowData,
    VarLabelsData,
    WgtAdjustmentData,
)
from svy.serialize.tables import to_polars


__all__ = [
    "DESIGN_SCHEMA_VERSION",
    "SdrWgtsData",
    "BrrWgtsData",
    "JackknifeWgtsData",
    "BootstrapWgtsData",
    "RepWgtsData",
    "WgtAdjustmentData",
    "SingletonData",
    "PopSizeData",
    "DesignData",
    "MetaData",
    # Public API
    "serialize",
    "to_json",
    "to_dict",
    "from_json",
    "from_dict",
    "to_polars",
    "to_design",
    "to_meta",
    # Constants
    "SCHEMA_VERSION",
    "META_SCHEMA_VERSION",
    # Top-level structs (kind-tagged)
    "ResultData",
    "EstimateData",
    "ResultListData",
    "GLMMarginsData",
    "SampleSizeData",
    "PowerData",
    "TTestData",
    "RankTestData",
    "ChiSquareData",
    "TableData",
    "FindingData",
    "GLMFitData",
    "OrdinalFitData",
    "MultinomialFitData",
    "ParallelTestData",
    "GLMPredData",
    "ContrastData",
    "ContrastEstData",
    "DescribeResultData",
    # Sub-structs
    "ParamEstData",
    "TTestEstData",
    "TTestRowData",
    "RankTestRowData",
    "GroupLevelsData",
    "CellEstData",
    "TableStatsData",
    "FDistData",
    "TDistData",
    "GLMCoefData",
    "CoefPartData",
    "TermData",
    "GLMStatsData",
    "OrdinalStatsData",
    "MultinomialStatsData",
    "MultinomialEquationData",
    "ParallelTestRowData",
    "VarLabelsData",
    "LevelLabelData",
]
