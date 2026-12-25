# src/svy/serialize/serializers.py
"""
Serializer functions that translate svy result objects into the stable
``Data`` structs defined in ``structs.py``.

No existing svy classes are modified — these functions read public
attributes and convert types (numpy → list, StrEnum → str, etc.).
"""

from __future__ import annotations

import copy
import datetime as dt
import math

from enum import Enum
from typing import Any, Callable, Mapping, cast

import msgspec
import msgspec.inspect as mi
import numpy as np

from svy.categorical.ranktest import RankTest
from svy.categorical.table import Table
from svy.categorical.ttest import TTest
from svy.core import design_parts as _design_parts
from svy.core.containers import ChiSquare
from svy.core.describe import DescribeResult
from svy.core.design import Design, PopSize
from svy.core.result_list import ResultList
from svy.errors._label import LabelError
from svy.errors._serialization import SerializationError
from svy.estimation.contrast import Contrast
from svy.estimation.estimate import Estimate, as_df
from svy.glm.glm import GLMFit
from svy.glm.margins import GLMMargins
from svy.glm.multinomial import MultinomialFit
from svy.glm.ordinal import OrdinalFit
from svy.glm.parallel import ParallelTest
from svy.glm.prediction import GLMPred
from svy.metadata import CategoryScheme, LabellingCatalog, MetadataStore
from svy.serialize.structs import (
    _KIND_TO_STRUCT,
    DESIGN_SCHEMA_VERSION,
    META_SCHEMA_VERSION,
    SCHEMA_VERSION,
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
    ResultData,
    ResultListData,
    SampleSizeData,
    TableData,
    TableStatsData,
    TDistData,
    TermData,
    TTestData,
    TTestEstData,
    TTestRowData,
    VarLabelsData,
)
from svy.size.base import SampleSize
from svy.size.power import Power


# ---------------------------------------------------------------------------
# Type-conversion helpers
# ---------------------------------------------------------------------------


def _f(v: Any) -> float:
    """Coerce a Number (int, float, np.floating) to Python float."""
    return float(v)


def _i(v: Any) -> int:
    """Coerce to Python int."""
    return int(v)


def _enum(v: Any) -> str:
    """Convert a StrEnum (or any Enum) to its string value."""
    return v.value if isinstance(v, Enum) else str(v)


def _list_or_none(v: Any) -> list | None:
    """Convert a tuple/sequence/ndarray to list, preserving None."""
    if v is None:
        return None
    if isinstance(v, np.ndarray):
        return v.tolist()
    return list(v)


def _level_labels(labels: Mapping[Any, str] | None) -> list[LevelLabelData] | None:
    """Codes paired with their labels; None when there are none."""
    return [LevelLabelData(code=k, label=str(v)) for k, v in (labels or {}).items()] or None


def _arr(v: Any) -> list[float]:
    """Convert a numpy array (or sequence) to list[float]."""
    if v is None:
        return None  # type: ignore[return-value]
    if isinstance(v, np.ndarray):
        return [float(x) for x in v.tolist()]
    return [float(x) for x in v]


def _enc_hook(obj: Any) -> Any:
    """msgspec enc_hook for types it doesn't handle natively (numpy)."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Enum):
        return obj.value
    raise NotImplementedError(f"Cannot serialize {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Sub-struct converters
# ---------------------------------------------------------------------------


def _param_est_to_data(p: Any) -> ParamEstData:
    return ParamEstData(
        y=p.y,
        est=_f(p.est),
        se=_f(p.se),
        cv=_f(p.cv),
        lci=_f(p.lci),
        uci=_f(p.uci),
        by=list(p.by) if p.by else None,
        by_level=list(p.by_level) if p.by_level else None,
        y_level=p.y_level,
        x=p.x,
        x_level=p.x_level,
        deff=_f(p.deff) if p.deff is not None else None,
        df=as_df(p.df) if p.df is not None else None,
        p=_f(p.p) if p.p is not None else None,
        n=p.n,
        fmi=msgspec.UNSET if p.fmi is None else _f(p.fmi),
    )


def _opt_f(v: Any) -> float | None:
    return None if v is None else _f(v)


def _levels(level: Any) -> list | None:
    return None if level is None else list(level)


def _ttest_est_to_data(e: Any) -> TTestEstData:
    return TTestEstData(
        by_level=_levels(e.by_level),
        group_level=e.group_level,
        est=_f(e.est),
        se=_f(e.se),
        cv=_f(e.cv),
        lci=_f(e.lci),
        uci=_f(e.uci),
        n=e.n,
        fmi=msgspec.UNSET if e.fmi is None else _f(e.fmi),
    )


def _ttest_row_to_data(r: Any) -> TTestRowData:
    return TTestRowData(
        by_level=_levels(r.by_level),
        diff=_f(r.diff),
        se=_f(r.se),
        lci=_f(r.lci),
        uci=_f(r.uci),
        t=_f(r.t),
        df=_f(r.df),
        p_value=_f(r.p_value),
        fmi=msgspec.UNSET if r.fmi is None else _f(r.fmi),
    )


def _rank_row_to_data(r: Any) -> RankTestRowData:
    numbers = ("diff", "se", "lci", "uci", "t", "df", "f", "df_num", "df_den")
    return RankTestRowData(
        by_level=_levels(r.by_level),
        levels=list(r.levels),
        p_value=_f(r.p_value),
        fmi=msgspec.UNSET if r.fmi is None else _f(r.fmi),
        **{k: _opt_f(getattr(r, k)) for k in numbers},
    )


def _group_levels_to_data(g: Any) -> GroupLevelsData:
    return GroupLevelsData(
        var=g.var,
        levels=list(g.levels),
        labels=list(g.labels) if g.labels is not None else None,
    )


def _cell_est_to_data(c: Any) -> CellEstData:
    return CellEstData(
        row=c.row,
        col=c.col,
        est=_f(c.est),
        se=_f(c.se),
        cv=_f(c.cv),
        lci=_f(c.lci),
        uci=_f(c.uci),
        n=c.n,
        fmi=msgspec.UNSET if c.fmi is None else _f(c.fmi),
    )


def _chi_square_to_data(c: Any) -> ChiSquareData:
    return ChiSquareData(
        df=_f(c.df),
        value=_f(c.value),
        p_value=_f(c.p_value),
    )


def _fdist_to_data(f: Any) -> FDistData:
    return FDistData(
        df_num=_f(f.df_num),
        df_den=_f(f.df_den),
        value=_f(f.value),
        p_value=_f(f.p_value),
    )


def _tdist_to_data(t: Any) -> TDistData:
    return TDistData(
        df=int(t.df) if isinstance(t.df, (int, np.integer)) else _f(t.df),
        value=_f(t.value),
        p_value=_f(t.p_value),
    )


def _table_stats_to_data(s: Any) -> TableStatsData:
    return TableStatsData(
        chisq=_chi_square_to_data(s.chisq),
        f=_fdist_to_data(s.f) if s.f is not None else None,
    )


def _glm_coef_to_data(c: Any, dummies: dict[str, tuple[str, Any]] | None = None) -> GLMCoefData:
    return GLMCoefData(
        term=c.term,
        est=_f(c.est),
        se=_f(c.se),
        lci=_f(c.lci),
        uci=_f(c.uci),
        wald=_tdist_to_data(c.wald) if c.wald is not None else None,
        label=c.label,
        parts=_coef_parts(c.term, dummies) if dummies is not None else None,
        fmi=msgspec.UNSET if c.fmi is None else _f(c.fmi),
    )


def _row_dfs(result: GLMPred | GLMMargins) -> dict[str, Any]:
    if result.fmi is None:
        return {"df": _f(result.df)}
    return {"df": _arr(result.df), "fmi": _arr(result.fmi)}


def _coef_parts(term: str, dummies: dict[str, tuple[str, Any]]) -> list[CoefPartData] | None:
    """The (variable, level) factors of a term, from the fit's dummy map, not its name."""
    if term == "_intercept_":
        return None
    parts = []
    for name in term.split(":"):
        var, level = dummies.get(name, (name, None))
        parts.append(CoefPartData(variable=var, level=level))
    return parts


def _terms_to_data(term_info: dict) -> list[TermData]:
    terms = []
    for name, info in term_info.items():
        if info.get("type") == "categorical":
            labels = info.get("labels")
            terms.append(
                TermData(
                    name=name,
                    type="categorical",
                    levels=list(info.get("levels") or []),
                    reference=info.get("ref"),
                    level_labels=(
                        [LevelLabelData(code=k, label=str(v)) for k, v in labels.items()]
                        if labels
                        else None
                    ),
                )
            )
        else:
            terms.append(TermData(name=name, type="continuous"))
    return terms


def _glm_stats_to_data(s: Any) -> GLMStatsData:
    return GLMStatsData(
        n=_i(s.n),
        wald=_fdist_to_data(s.wald),
        wald_adj=_fdist_to_data(s.wald_adj),
        scale=_f(s.scale) if s.scale is not None else None,
        deviance=_f(s.deviance) if s.deviance is not None else None,
        aic=_f(s.aic) if s.aic is not None else None,
        bic=_f(s.bic) if s.bic is not None else None,
        r_squared=_f(s.r_squared) if s.r_squared is not None else None,
        r_squared_adj=_f(s.r_squared_adj) if s.r_squared_adj is not None else None,
        iterations=_i(s.iterations) if s.iterations is not None else None,
        theta=_f(s.theta) if s.theta is not None else None,
        theta_se=_f(s.theta_se) if s.theta_se is not None else None,
    )


# ---------------------------------------------------------------------------
# Dispatch registry
# ---------------------------------------------------------------------------

_SERIALIZERS: dict[type, Callable[[Any], ResultData]] = {}


def _findings_to_data(findings: Any) -> list[FindingData] | None:
    """The WARNING-level findings of a result, JSON-ready; None when there are none."""
    keep = ("code", "level", "title", "detail", "hint", "var", "got")
    out = [
        FindingData(**{k: d[k] for k in keep})
        for d in (f.to_dict() for f in findings or ())
        if d["level"] == "WARNING"
    ]
    return out or None


def _labels_to_data(labels: Mapping[str, Any]) -> list[VarLabelsData] | None:
    return [
        VarLabelsData(
            var=var,
            var_label=lab.var_label,
            values=[LevelLabelData(code=c, label=v) for c, v in lab.values.items()],
        )
        for var, lab in labels.items()
        if lab.var_label or lab.values
    ] or None


def _covariance_to_data(result: Estimate) -> dict[str, Any]:
    cov = np.asarray(result.covariance, dtype=float)
    if cov.size == 0:
        return {}
    return {"covariance": cov.tolist(), "covariance_filled": bool(result._cov_filled)}


def _register(cls: type) -> Callable[[Callable[[Any], ResultData]], Callable[[Any], ResultData]]:
    """Decorator: register a serializer function for a result class."""

    def decorator(fn: Callable[[Any], ResultData]) -> Callable[[Any], ResultData]:
        _SERIALIZERS[cls] = fn
        return fn

    return decorator


# ---------------------------------------------------------------------------
# Serializer functions
# ---------------------------------------------------------------------------


@_register(Estimate)
def _serialize_estimate(result: Estimate) -> EstimateData:
    """Serialize ``svy.estimation.estimate.Estimate``."""
    return EstimateData(
        param=_enum(result.param),
        variance=_enum(result.variance),
        alpha=_f(result.alpha),
        estimates=[_param_est_to_data(p) for p in result.estimates],
        n_strata=_i(result.n_strata),
        n_psus=_i(result.n_psus),
        where=result.where,
        quantile_rule=_enum(result.quantile_rule) if result.quantile_rule is not None else None,
        ci_method=result.ci_method,
        deff_ref=result.deff_ref,
        as_factor=bool(result.as_factor),
        labels=_labels_to_data(result._labels()),
        level_orders=dict(result.level_orders) or None,
        findings=_findings_to_data(result.findings),
        **_covariance_to_data(result),
    )


@_register(ResultList)
def _serialize_result_list(result: ResultList) -> ResultListData:
    """Serialize a ``ResultList``: each member as its kind saves."""
    return ResultListData(members=[serialize(m) for m in result])


@_register(GLMMargins)
def _serialize_glm_margins(result: GLMMargins) -> GLMMarginsData:
    """Serialize ``svy.glm.GLMMargins``."""
    return GLMMarginsData(
        y=result.y,
        term=result.term,
        at=None if result.at is None else {k: _list_or_none(v) for k, v in result.at.items()},
        contrast=None if result.contrast is None else _list_or_none(result.contrast),
        est=_list_or_none(result.est),
        se=_list_or_none(result.se),
        lci=_list_or_none(result.lci),
        uci=_list_or_none(result.uci),
        **_row_dfs(result),
        alpha=_f(result.alpha),
        margin_type=result.margin_type,
        variance=result.variance,
        outcome=_list_or_none(result.outcome),
        at_labels=[
            VarLabelsData(var=var, values=_level_labels(labels))
            for var, labels in (result._at_labels or {}).items()
            if labels
        ]
        or None,
        outcome_labels=_level_labels(result._outcome_labels),
    )


@_register(SampleSize)
def _serialize_sample_size(result: SampleSize) -> SampleSizeData:
    """Serialize ``svy.size.SampleSize`` as the rows of its frames."""
    allocation = None
    if result.allocation is not None:
        allocation = result._allocation_rows(with_settings=True)
    return SampleSizeData(sizes=result._size_rows(with_settings=True), allocation=allocation)


@_register(Power)
def _serialize_power(result: Power) -> PowerData:
    """Serialize ``svy.size.Power`` as the rows of its frame."""
    return PowerData(rows=result._row_dicts(with_settings=True))


@_register(TTest)
def _serialize_ttest(result: TTest) -> TTestData:
    """Serialize ``svy.categorical.TTest``."""
    return TTestData(
        y=result.y,
        groups=_group_levels_to_data(result.groups) if result.groups is not None else None,
        paired=result.paired,
        pair=_list_or_none(result.pair),
        mean_h0=_f(result.mean_h0),
        alternative=result.alternative,
        alpha=_f(result.alpha),
        variance=result.variance,
        where=result.where,
        by=_list_or_none(result.by),
        estimates=[_ttest_est_to_data(e) for e in result.estimates],
        tests=[_ttest_row_to_data(r) for r in result.tests],
        findings=_findings_to_data(result.findings),
        labels=_labels_to_data(result._by_labels),
    )


@_register(RankTest)
def _serialize_ranktest(result: RankTest) -> RankTestData:
    """Serialize ``svy.categorical.RankTest``."""
    return RankTestData(
        y=result.y,
        group=result.group,
        levels=list(result.levels),
        level_labels=_list_or_none(result.level_labels),
        score=result.score,
        alternative=result.alternative,
        alpha=_f(result.alpha),
        variance=result.variance,
        where=result.where,
        by=_list_or_none(result.by),
        tests=[_rank_row_to_data(r) for r in result.tests],
        findings=_findings_to_data(result.findings),
        labels=_labels_to_data(result._by_labels),
    )


@_register(ChiSquare)
def _serialize_chi_square(result: ChiSquare) -> ChiSquareData:
    """Serialize ``svy.core.containers.ChiSquare``."""
    return _chi_square_to_data(result)


@_register(Table)
def _serialize_table(result: Table) -> TableData:
    """Serialize ``svy.categorical.table.Table``."""
    return TableData(
        row=result.row,
        col=result.col,
        alpha=_f(result.alpha),
        estimates=[_cell_est_to_data(c) for c in (result.estimates or [])],
        stats=_table_stats_to_data(result.stats) if result.stats is not None else None,
        row_levels=_list_or_none(result.row_levels),
        col_levels=_list_or_none(result.col_levels),
        share_of=result.share_of,
        units=result.units,
        variance=result.variance,
        findings=_findings_to_data(result.findings),
        labels=_labels_to_data(result._labels()),
    )


@_register(GLMFit)
def _serialize_glm_fit(result: GLMFit) -> GLMFitData:
    """Serialize ``svy.glm.glm.GLMFit``."""
    term_info = result._term_info or {}
    dummies = {
        dummy: (var, level)
        for var, info in term_info.items()
        for dummy, level in (info.get("dummies") or [])
    }
    return GLMFitData(
        y=result.y,
        family=result.family,
        link=result.link,
        stats=_glm_stats_to_data(result.stats),
        coefs=[_glm_coef_to_data(c, dummies) for c in result.coefs],
        feature_names=result.keys(),
        alpha=_f(result.alpha),
        variance=result.variance,
        where=result.where,
        offset=result.offset,
        terms=_terms_to_data(term_info),
        findings=_findings_to_data(result.findings),
    )


@_register(OrdinalFit)
def _serialize_ordinal_fit(result: OrdinalFit) -> OrdinalFitData:
    """Serialize ``svy.glm.OrdinalFit``."""
    term_info = result._term_info or {}
    dummies = {
        dummy: (var, level)
        for var, info in term_info.items()
        for dummy, level in (info.get("dummies") or [])
    }
    st = result.stats
    labels = result._level_labels
    return OrdinalFitData(
        y=result.y,
        link=result.link,
        levels=list(result.levels),
        level_labels=(
            [LevelLabelData(code=k, label=str(v)) for k, v in labels.items()] if labels else None
        ),
        stats=OrdinalStatsData(
            n=_i(st.n),
            wald=_fdist_to_data(st.wald),
            wald_adj=_fdist_to_data(st.wald_adj),
            deviance=_f(st.deviance) if st.deviance is not None else None,
            iterations=_i(st.iterations) if st.iterations is not None else None,
            converged=bool(st.converged),
        ),
        coefs=[_glm_coef_to_data(c, dummies) for c in result.coefs],
        cuts=[_glm_coef_to_data(c) for c in result.cuts],
        alpha=_f(result.alpha),
        variance=result.variance,
        where=result.where,
        offset=result.offset,
        terms=_terms_to_data(term_info),
        findings=_findings_to_data(result.findings),
    )


@_register(ParallelTest)
def _serialize_parallel_test(result: ParallelTest) -> ParallelTestData:
    """Serialize ``svy.glm.ParallelTest``."""
    return ParallelTestData(
        y=result.y,
        link=result.link,
        tests=[
            ParallelTestRowData(
                term=t.term, wald=_fdist_to_data(t.wald), wald_adj=_fdist_to_data(t.wald_adj)
            )
            for t in result.tests
        ],
        variance=result.variance,
        where=result.where,
        findings=_findings_to_data(result.findings),
    )


@_register(MultinomialFit)
def _serialize_multinomial_fit(result: MultinomialFit) -> MultinomialFitData:
    """Serialize ``svy.glm.MultinomialFit``."""
    term_info = result._term_info or {}
    dummies = {
        dummy: (var, level)
        for var, info in term_info.items()
        for dummy, level in (info.get("dummies") or [])
    }
    st = result.stats
    labels = result._level_labels
    return MultinomialFitData(
        y=result.y,
        base=result.base,
        levels=list(result.levels),
        level_labels=(
            [LevelLabelData(code=k, label=str(v)) for k, v in labels.items()] if labels else None
        ),
        stats=MultinomialStatsData(
            n=_i(st.n),
            wald=_fdist_to_data(st.wald),
            wald_adj=_fdist_to_data(st.wald_adj),
            deviance=_f(st.deviance) if st.deviance is not None else None,
            iterations=_i(st.iterations) if st.iterations is not None else None,
            converged=bool(st.converged),
        ),
        coefs=[
            MultinomialEquationData(
                outcome=outcome, coefs=[_glm_coef_to_data(c, dummies) for c in rows]
            )
            for outcome, rows in result.coefs.items()
        ],
        alpha=_f(result.alpha),
        variance=result.variance,
        where=result.where,
        terms=_terms_to_data(term_info),
        findings=_findings_to_data(result.findings),
    )


@_register(GLMPred)
def _serialize_glm_pred(result: GLMPred) -> GLMPredData:
    """Serialize ``svy.glm.prediction.GLMPred``."""
    return GLMPredData(
        **_row_dfs(result),
        alpha=_f(result.alpha),
        variance=result.variance,
        y=result.y,
        est=_arr(result.est),
        se=_arr(result.se),
        lci=_arr(result.lci),
        uci=_arr(result.uci),
        residuals=_arr(result.residuals) if result.residuals is not None else None,
        level=_list_or_none(result.level),
        level_labels=_level_labels(result._level_labels),
    )


@_register(Contrast)
def _serialize_contrast(result: Contrast) -> ContrastData:
    """Serialize ``svy.estimation.contrast.Contrast``."""
    return ContrastData(
        variance=result.variance,
        alpha=_f(result.alpha),
        df=_f(result.df),
        param=result.param,
        y=result.y,
        estimates=[
            ContrastEstData(
                contrast=str(c.contrast),
                est=_f(c.est),
                se=_f(c.se),
                cv=_f(c.cv),
                lci=_f(c.lci),
                uci=_f(c.uci),
                t=_f(c.t),
                p_value=_f(c.p_value),
                df=_f(c.df),
            )
            for c in result.estimates
        ],
    )


@_register(DescribeResult)
def _serialize_describe_result(result: DescribeResult) -> DescribeResultData:
    """Serialize ``svy.core.describe.DescribeResult``."""
    return DescribeResultData(
        weighted=result.weighted,
        weight_col=result.weight_col,
        drop_nulls=result.drop_nulls,
        top_k=None if result.top_k is None else _i(result.top_k),
        percentiles=list(result.percentiles),
        generated_at=result.generated_at.isoformat(),
        notes=result.notes,
        items=[msgspec.to_builtins(item, enc_hook=_enc_hook) for item in result.items],
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def serialize(result: Any) -> ResultData | DesignData | MetaData:
    """
    Serialize a svy result object, or a ``Design``, to a stable ``Data`` struct.

    Parameters
    ----------
    result
        A ``Design`` (gives a ``DesignData``; see ``to_design``), a sample's
        ``MetadataStore`` (gives a ``MetaData``; see ``to_meta``), or a svy
        result object: ``Estimate``, ``ResultList``, ``TTest``, ``RankTest``,
        ``ChiSquare``, ``Table``, ``GLMFit``, ``OrdinalFit``, ``ParallelTest``,
        ``MultinomialFit``, ``GLMPred``, ``GLMMargins``,
        ``Contrast``, ``DescribeResult``, ``SampleSize`` or ``Power``.

    Returns
    -------
    ResultData
        A kind-tagged struct from the discriminated union.

    Raises
    ------
    SerializationError
        If no serializer is registered for the result's type
        (code ``UNSUPPORTED_RESULT_TYPE``).
    """
    if isinstance(result, Design):
        return _serialize_design(result)
    if isinstance(result, MetadataStore):
        return _serialize_meta(result)

    cls = type(result)
    serializer = _SERIALIZERS.get(cls)

    if serializer is None:
        raise SerializationError.unsupported_type(
            got_type=cls.__name__,
            registered=[c.__name__ for c in _SERIALIZERS],
        )

    return serializer(result)


#: JSON field mapping a JSON Pointer to the non-finite value written as ``null`` there.
NONFINITE_FIELD = "nonfinite"
#: JSON field mapping a JSON Pointer to the temporal type of the ISO string there.
TEMPORAL_FIELD = "temporal"

# datetime before date: a datetime is also a date.
_TEMPORAL: dict[str, type] = {
    "datetime": dt.datetime,
    "date": dt.date,
    "time": dt.time,
    "duration": dt.timedelta,
}


# ---------------------------------------------------------------------------
# Design: both ways
# ---------------------------------------------------------------------------

# Not in _SERIALIZERS: a design is an input, not a result, and has no table.


def _as_list(v: Any) -> Any:
    return list(v) if isinstance(v, tuple) else v


def _as_tuple(v: Any) -> Any:
    return tuple(v) if isinstance(v, list) else v


def _serialize_design(design: Design) -> DesignData:
    """Serialize ``svy.core.design.Design``: every field, lossless.

    Each design part saves itself (``DesignPart.to_data``) into its own field,
    or into ``parts`` when ``DesignData`` has none for it.
    """
    pop = design.pop_size
    saved: dict[str, Any] = {}
    others: dict[str, Any] = {}
    for part, value in design._part_items():
        data = part.to_data(value)
        if part.name in DesignData.__struct_fields__:
            saved[part.name] = data
        else:
            others[part.name] = msgspec.to_builtins(data)
    return DesignData(
        case_id=_as_list(design.case_id),
        wave=design.wave,
        stratum=_as_list(design.stratum),
        wgt=design.wgt,
        prob=design.prob,
        hit=design.hit,
        mos=design.mos,
        psu=_as_list(design.psu),
        ssu=_as_list(design.ssu),
        pop_size=PopSizeData(psu=pop.psu, ssu=pop.ssu) if isinstance(pop, PopSize) else pop,
        wr=bool(design.wr),
        parts=others or None,
        **saved,
    )


def to_design(data: DesignData) -> Design:
    """
    Rebuild the live ``Design`` a ``DesignData`` was serialized from.

    ``to_design(from_json(to_json(design))) == design``. Pair it with the data
    version it was saved with: ``Sample(data, design)`` checks that the frame
    holds ``design.columns()``.

    Raises
    ------
    SerializationError
        If ``data`` is not a ``DesignData`` (code ``PAYLOAD_NOT_A_DESIGN``).
    """
    if not isinstance(data, DesignData):
        raise SerializationError.not_a_design(got_type=type(data).__name__)
    pop = data.pop_size
    others = data.parts or {}
    parts: dict[str, Any] = {}
    for part in _design_parts.registered():
        if part.name in DesignData.__struct_fields__:
            raw = getattr(data, part.name)
        else:
            raw = others.get(part.name)
            if raw is not None and part.data_type is not None:
                raw = msgspec.convert(raw, type=part.data_type)
        parts[part.name] = None if raw is None else part.from_data(raw)
    return Design(
        case_id=_as_tuple(data.case_id),
        wave=data.wave,
        stratum=_as_tuple(data.stratum),
        wgt=data.wgt,
        prob=data.prob,
        hit=data.hit,
        mos=data.mos,
        psu=_as_tuple(data.psu),
        ssu=_as_tuple(data.ssu),
        pop_size=PopSize(psu=pop.psu, ssu=pop.ssu) if isinstance(pop, PopSizeData) else pop,
        wr=data.wr,
        **parts,
    )


# ---------------------------------------------------------------------------
# Sample metadata: both ways
# ---------------------------------------------------------------------------


def _serialize_meta(store: MetadataStore) -> MetaData:
    variables = [meta for var in store.variables if (meta := store.get(var)) is not None]
    schemes: dict[str, CategoryScheme] = {}
    for meta in variables:
        if meta.scheme_ref is None or store.catalog is None:
            continue
        try:
            scheme = store.catalog.get(meta.scheme_ref.concept)
        except LabelError:
            continue  # an unresolved reference is saved as the live store holds it
        schemes[scheme.concept] = scheme
    return MetaData(variables=variables, schemes=list(schemes.values()))


def to_meta(data: MetaData) -> MetadataStore:
    """
    Rebuild the ``MetadataStore`` a ``MetaData`` was serialized from.

    Apply it to a sample with ``sample.meta.update(store, overwrite=True)``.

    Raises
    ------
    SerializationError
        If ``data`` is not a ``MetaData`` (code ``PAYLOAD_NOT_A_META``).
    """
    if not isinstance(data, MetaData):
        raise SerializationError.not_a_meta(got_type=type(data).__name__)
    store = MetadataStore(catalog=LabellingCatalog(data.schemes) if data.schemes else None)
    for meta in data.variables:
        store.set(meta.name, meta)
    return store


def to_json(result: Any) -> bytes:
    """Serialize a svy result object to JSON bytes.

    JSON has no NaN or infinity, so each one is written as ``null`` and its
    value recorded under ``"nonfinite"``, keyed by JSON Pointer (RFC 6901),
    e.g. ``{"/estimates/3/cv": "inf"}``. Consumers that ignore the field see
    ``null``; ``from_json`` restores the exact value.

    A date, datetime, time or duration (a level of a temporal column) is
    written as its ISO 8601 string and its type recorded under
    ``"temporal"``, e.g. ``{"/estimates/0/by_level/0": "date"}``.
    """
    return msgspec.json.encode(_json_ready(result))


def _json_ready(result: Any) -> dict[str, Any]:
    nonfinite: dict[str, str] = {}
    temporal: dict[str, str] = {}
    builtins = msgspec.to_builtins(
        serialize(result), builtin_types=tuple(_TEMPORAL.values()), enc_hook=_enc_hook
    )
    raw = _pull_special(builtins, "", nonfinite, temporal)
    if nonfinite:
        raw[NONFINITE_FIELD] = nonfinite
    if temporal:
        raw[TEMPORAL_FIELD] = temporal
    return raw


def _pull_special(obj: Any, path: str, nonfinite: dict[str, str], temporal: dict[str, str]) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        nonfinite[path] = "nan" if math.isnan(obj) else ("inf" if obj > 0 else "-inf")
        return None
    for kind, cls in _TEMPORAL.items():
        if isinstance(obj, cls):
            temporal[path] = kind
            return msgspec.to_builtins(obj)
    if isinstance(obj, dict):
        return {
            k: _pull_special(v, f"{path}/{_escape(k)}", nonfinite, temporal)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_pull_special(v, f"{path}/{i}", nonfinite, temporal) for i, v in enumerate(obj)]
    return obj


def _escape(key: str) -> str:
    return str(key).replace("~", "~0").replace("/", "~1")


def _put_special(root: Any, found: dict[str, str], restore: Callable[[str, Any], Any]) -> None:
    """Replace the value at each pointer in ``found`` by ``restore`` (in place)."""
    for pointer, tag in found.items():
        parts = [p.replace("~1", "/").replace("~0", "~") for p in pointer.split("/")[1:]]
        try:
            _set_at(root, parts, lambda old, tag=tag: restore(tag, old))
        except (LookupError, ValueError, TypeError, AttributeError) as e:
            raise ValueError(f"cannot restore {tag!r} at {pointer!r}") from e


def _set_at(node: Any, parts: list[str], fn: Callable[[Any], Any]) -> Any:
    """``node`` with the value at ``parts`` replaced by ``fn(value)``.

    Lists, dicts and structs are updated in place; a tuple on the path (a
    decoded pair) is rebuilt, so the caller stores what this returns.
    """
    if not parts:
        return fn(node)
    key, rest = parts[0], parts[1:]
    if isinstance(node, (list, tuple)):
        i = int(key)
        new = _set_at(node[i], rest, fn)
        if isinstance(node, tuple):
            return node[:i] + (new,) + node[i + 1 :]
        node[i] = new
    elif isinstance(node, dict):
        node[key] = _set_at(node[key], rest, fn)
    else:
        msgspec.structs.force_setattr(node, key, _set_at(getattr(node, key), rest, fn))
    return node


def to_dict(result: Any) -> dict[str, Any]:
    """Serialize a svy result object to the dict ``to_json`` writes as JSON.

    NaN, infinities and dates are written as ``to_json`` writes them, so
    ``from_dict`` reads them back exactly.
    """
    return _json_ready(result)


def from_json(data: bytes) -> ResultData | DesignData | MetaData:
    """
    Decode JSON bytes produced by ``to_json`` back into a ``Data`` struct.

    The ``kind`` field in the JSON determines which struct type is returned.
    Discrimination is manual (not via msgspec's ``tag_field``) so that
    ``kind`` remains a real, accessible attribute on the decoded struct.

    Raises
    ------
    SerializationError
        If the payload has no ``kind`` field (code ``PAYLOAD_MISSING_KIND``)
        or an unrecognized one (code ``PAYLOAD_UNKNOWN_KIND``), was written under
        another schema or major version (code ``PAYLOAD_SCHEMA_MISMATCH``), or
        does not decode (code ``PAYLOAD_INVALID``).
    """
    try:
        raw = msgspec.json.decode(data)
    except msgspec.DecodeError as e:
        raise SerializationError.invalid_payload(problem=str(e), where="from_json") from e
    return _decode(raw, where="from_json")


def from_dict(data: Mapping[str, Any]) -> ResultData | DesignData | MetaData:
    """
    Decode a dict back into a ``Data`` struct: the output of ``to_dict``, or
    ``to_json`` read by any JSON parser.

    ``data`` is not modified.

    Raises
    ------
    SerializationError
        If the payload has no ``kind`` field (code ``PAYLOAD_MISSING_KIND``)
        or an unrecognized one (code ``PAYLOAD_UNKNOWN_KIND``), was written under
        another schema or major version (code ``PAYLOAD_SCHEMA_MISMATCH``), or
        does not decode (code ``PAYLOAD_INVALID``).
    """
    raw = dict(data) if isinstance(data, Mapping) else data
    return _decode(copy.deepcopy(raw), where="from_dict")


def _decode(raw: Any, *, where: str) -> ResultData | DesignData | MetaData:
    if not isinstance(raw, dict):
        raise SerializationError.invalid_payload(
            problem=f"expected an object, got {type(raw).__name__}", where=where
        )
    kind = raw.get("kind")
    if kind is None:
        raise SerializationError.missing_kind(where=where)
    cls = _KIND_TO_STRUCT.get(kind) if isinstance(kind, str) else None
    if cls is None:
        raise SerializationError.unknown_kind(
            kind=kind, known=sorted(_KIND_TO_STRUCT), where=where
        )
    _check_schema(raw.get("schema_version"), cls, where=where)
    try:
        return _convert(raw, cls, where=where)
    except SerializationError:
        raise
    except (ValueError, TypeError, AttributeError) as e:
        raise SerializationError.invalid_payload(problem=str(e), where=where) from e


def _convert(raw: dict[str, Any], cls: type, *, where: str) -> ResultData | DesignData | MetaData:
    _put_special(raw, raw.pop(NONFINITE_FIELD, None) or {}, lambda tag, _: float(tag))
    temporal = raw.pop(TEMPORAL_FIELD, None) or {}
    data = msgspec.convert(_null_to_nan(raw, mi.type_info(cls)), type=cls)
    if isinstance(data, ResultListData):
        members = [_decode(m, where=where) for m in data.members]
        msgspec.structs.force_setattr(data, "members", members)
    # After decoding: level fields are typed str | int | float | bool, and
    # msgspec allows no date beside str in a union, so the ISO strings decode
    # as str and are converted here.
    _put_special(data, temporal, lambda tag, s: msgspec.convert(s, type=_TEMPORAL[tag]))
    return cast(ResultData | DesignData | MetaData, data)


def _major(version: str) -> tuple[str, str]:
    """("svy-result", "0") from "svy-result/0.13"."""
    name, _, number = version.partition("/")
    return name, number.split(".")[0]


def _check_schema(version: Any, cls: type, *, where: str) -> None:
    """A payload written under another schema or major version is refused; minors add only."""
    if version is None:  # nothing to compare
        return
    expected = (
        DESIGN_SCHEMA_VERSION
        if cls is DesignData
        else META_SCHEMA_VERSION
        if cls is MetaData
        else SCHEMA_VERSION
    )
    if not isinstance(version, str) or _major(version) != _major(expected):
        raise SerializationError.schema_mismatch(got=str(version), expected=expected, where=where)


def _is_float(t: mi.Type) -> bool:
    """A ``float``, or a union of numbers only: a level (``str | int | float | bool``) is not."""
    if isinstance(t, mi.UnionType):
        members = t.types
        return any(isinstance(u, mi.FloatType) for u in members) and all(
            isinstance(u, (mi.FloatType, mi.IntType)) for u in members
        )
    return isinstance(t, mi.FloatType)


def _null_to_nan(obj: Any, t: mi.Type) -> Any:
    """Read a ``null`` in a plain ``float`` field as NaN.

    For payloads written before ``"nonfinite"`` existed, whose NaNs and
    infinities are bare ``null``s that would otherwise not decode. Optional
    fields keep ``None``.
    """
    if obj is None:
        return math.nan if _is_float(t) else None
    if isinstance(t, mi.UnionType):
        match = [u for u in t.types if isinstance(u, (mi.StructType, mi.ListType))]
        return _null_to_nan(obj, match[0]) if len(match) == 1 else obj
    if isinstance(t, mi.StructType) and isinstance(obj, dict):
        for f in t.fields:
            if f.encode_name in obj:
                obj[f.encode_name] = _null_to_nan(obj[f.encode_name], f.type)
    elif isinstance(t, mi.ListType) and isinstance(obj, list):
        return [_null_to_nan(v, t.item_type) for v in obj]
    return obj
