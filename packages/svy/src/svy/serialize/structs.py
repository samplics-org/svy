# src/svy/serialize/structs.py
"""
Versioned, JSON-safe structs: the saved form of svy results, designs and sample metadata.

- The contract consumers read; svy's result classes can change behind it, the serializers adapt.
- ``SCHEMA_VERSION`` minors only add fields; a new major is refused on read.
"""

from __future__ import annotations

from typing import Any, Literal

import msgspec

from svy.metadata import CategoryScheme, VariableMeta


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "svy-result/1.0"

#: A design is an input, read back into a live ``Design``: its own schema.
DESIGN_SCHEMA_VERSION = "svy-design/1.0"

#: A sample's metadata is read back into a live ``MetadataStore``: its own schema too.
META_SCHEMA_VERSION = "svy-meta/1.0"

# JSON-safe alias for svy's Category type (str | int | float | bool).
CatValue = str | int | float | bool

# Mapping from kind tag to struct class, populated below.
_KIND_TO_STRUCT: dict[str, type] = {}


def _kinded(tag: str):
    """
    Class decorator: registers the struct in ``_KIND_TO_STRUCT`` and adds a
    ``kind`` default field.

    We use a regular ``kind: str`` field (not msgspec's ``tag_field``) so the
    value is accessible as an instance attribute.  Discriminated-union decoding
    is handled manually in ``serializers.from_json``.
    """

    def decorator(cls: type) -> type:
        _KIND_TO_STRUCT[tag] = cls
        return cls

    return decorator


# ---------------------------------------------------------------------------
# Basic sub-structs (untagged, no kind/schema_version)
# ---------------------------------------------------------------------------


class FDistData(msgspec.Struct, kw_only=True, frozen=True):
    """F-distribution test result (mirrors ``svy.core.containers.FDist``)."""

    df_num: float
    df_den: float
    value: float
    p_value: float


class TDistData(msgspec.Struct, kw_only=True, frozen=True):
    """T-distribution test result (mirrors ``svy.core.containers.TDist``)."""

    #: An int when the source holds one (a GLM's design df), so tables keep its dtype.
    df: int | float
    value: float
    p_value: float


# ---------------------------------------------------------------------------
# ChiSquareData — top-level (kind-tagged) but also reused as a sub-struct
# inside TableStatsData, where its kind/schema_version fields are harmless.
# ---------------------------------------------------------------------------


@_kinded("chi_square")
class ChiSquareData(msgspec.Struct, kw_only=True, frozen=True):
    """Chi-square test result (mirrors ``svy.core.containers.ChiSquare``)."""

    kind: Literal["chi_square"] = "chi_square"
    schema_version: str = SCHEMA_VERSION
    df: float
    value: float
    p_value: float


# ---------------------------------------------------------------------------
# Estimation sub-structs
# ---------------------------------------------------------------------------


class ParamEstData(msgspec.Struct, kw_only=True, frozen=True):
    """A single parameter estimate (mirrors ``svy.estimation.estimate.ParamEst``)."""

    y: str
    est: float
    se: float
    cv: float
    lci: float
    uci: float
    by: list[str] | None = None
    by_level: list[CatValue] | None = None
    y_level: CatValue | None = None
    x: str | None = None
    x_level: CatValue | None = None
    deff: float | None = None
    df: int | float | None = None
    p: float | None = None
    n: int | None = None
    #: Fraction of missing information; left out unless the row combines imputations.
    fmi: float | msgspec.UnsetType = msgspec.UNSET


class LevelLabelData(msgspec.Struct, kw_only=True, frozen=True):
    """A level's code and its value label. A pair, not a dict key: JSON keys are strings."""

    code: CatValue
    label: str


class VarLabelsData(msgspec.Struct, kw_only=True, frozen=True):
    """A variable's label and the labels of its levels present in the result."""

    var: str
    var_label: str = ""
    values: list[LevelLabelData] = []


# ---------------------------------------------------------------------------
# T-test sub-structs
# ---------------------------------------------------------------------------


class TTestEstData(msgspec.Struct, kw_only=True, frozen=True):
    """A mean of a t-test (mirrors ``svy.categorical.TTestEst``)."""

    by_level: list[CatValue] | None = None
    group_level: CatValue | None = None
    est: float
    se: float
    cv: float
    lci: float
    uci: float
    n: int | None = None
    #: Fraction of missing information, when imputations are combined.
    fmi: float | msgspec.UnsetType = msgspec.UNSET


class TTestRowData(msgspec.Struct, kw_only=True, frozen=True):
    """A domain's t-test (mirrors ``svy.categorical.TTestRow``)."""

    by_level: list[CatValue] | None = None
    diff: float
    se: float
    lci: float
    uci: float
    t: float
    df: float
    p_value: float
    #: Fraction of missing information, when imputations are combined.
    fmi: float | msgspec.UnsetType = msgspec.UNSET


class RankTestRowData(msgspec.Struct, kw_only=True, frozen=True):
    """A domain's rank test (mirrors ``svy.categorical.RankTestRow``): two groups or more."""

    by_level: list[CatValue] | None = None
    levels: list[CatValue]
    diff: float | None = None
    se: float | None = None
    lci: float | None = None
    uci: float | None = None
    t: float | None = None
    df: float | None = None
    f: float | None = None
    df_num: float | None = None
    df_den: float | None = None
    p_value: float
    #: Fraction of missing information, when imputations are combined.
    fmi: float | msgspec.UnsetType = msgspec.UNSET


class GroupLevelsData(msgspec.Struct, kw_only=True, frozen=True):
    """Two-group comparison specification (mirrors ``svy.categorical.ttest.GroupLevels``)."""

    var: str
    levels: list[CatValue]
    #: Value labels of ``levels``, aligned with them; None prints codes.
    labels: list[str] | None = None

    def label_of(self, level: CatValue | None) -> str | None:
        if self.labels is None:
            return None
        return next((lab for lv, lab in zip(self.levels, self.labels) if lv == level), None)


# ---------------------------------------------------------------------------
# Table sub-structs
# ---------------------------------------------------------------------------


class CellEstData(msgspec.Struct, kw_only=True, frozen=True):
    """A single cell estimate in a table (mirrors ``svy.categorical.table.CellEst``)."""

    row: str
    col: str
    est: float
    se: float
    cv: float
    lci: float
    uci: float
    n: int | None = None
    #: Fraction of missing information, when imputations are combined.
    fmi: float | msgspec.UnsetType = msgspec.UNSET


class TableStatsData(msgspec.Struct, kw_only=True, frozen=True):
    """Rao-Scott test statistics for a two-way table (mirrors ``svy.categorical.table.TableStats``)."""

    chisq: ChiSquareData
    f: FDistData | None = None


# ---------------------------------------------------------------------------
# GLM sub-structs
# ---------------------------------------------------------------------------


class CoefPartData(msgspec.Struct, kw_only=True, frozen=True):
    """One factor of a coefficient's term: a variable, and its level for a categorical."""

    variable: str
    level: CatValue | None = None


class TermData(msgspec.Struct, kw_only=True, frozen=True):
    """A predictor of a fit: a continuous variable, or a categorical with its levels."""

    name: str
    type: Literal["continuous", "categorical"]
    #: Fitted levels, the reference first; None for a continuous predictor.
    levels: list[CatValue] | None = None
    reference: CatValue | None = None
    #: Value labels of the levels, when the fit printed them.
    level_labels: list[LevelLabelData] | None = None


class GLMCoefData(msgspec.Struct, kw_only=True, frozen=True):
    """A single coefficient in a regression table (mirrors ``svy.glm.glm.GLMCoef``)."""

    term: str
    est: float
    se: float
    lci: float
    uci: float
    wald: TDistData | None = None
    #: Printed name from value labels; ``term`` stays the column name.
    label: str | None = None
    #: The term's factors, two or more for an interaction; None for the
    #: intercept, or decoded from an older payload.
    parts: list[CoefPartData] | None = None
    #: Fraction of missing information, when imputations are combined.
    fmi: float | msgspec.UnsetType = msgspec.UNSET


class GLMStatsData(msgspec.Struct, kw_only=True, frozen=True):
    """Model-level goodness-of-fit statistics (mirrors ``svy.glm.glm.GLMStats``)."""

    n: int
    wald: FDistData
    wald_adj: FDistData
    #: None, as the deviance, when imputations are combined.
    scale: float | None
    deviance: float | None
    aic: float | None = None
    bic: float | None = None
    r_squared: float | None = None
    r_squared_adj: float | None = None
    iterations: int | None = None
    #: Negative binomial dispersion and its design-based SE; None for other
    #: families, or decoded from an older payload.
    theta: float | None = None
    theta_se: float | None = None


class OrdinalStatsData(msgspec.Struct, kw_only=True, frozen=True):
    """Model-level statistics of an ordinal fit (mirrors ``svy.glm.OrdinalStats``)."""

    n: int
    wald: FDistData
    wald_adj: FDistData
    #: None, as the iterations, when imputations are combined.
    deviance: float | None
    iterations: int | None
    converged: bool


class MultinomialStatsData(msgspec.Struct, kw_only=True, frozen=True):
    """Model-level statistics of a multinomial fit (mirrors ``svy.glm.MultinomialStats``)."""

    n: int
    wald: FDistData
    wald_adj: FDistData
    #: None, as the iterations, when imputations are combined.
    deviance: float | None
    iterations: int | None
    converged: bool


class MultinomialEquationData(msgspec.Struct, kw_only=True, frozen=True):
    """One non-base outcome level's equation of a multinomial fit."""

    outcome: CatValue
    coefs: list[GLMCoefData] = []


# ---------------------------------------------------------------------------
# Top-level structs (kind-tagged, versioned)
# ---------------------------------------------------------------------------


class FindingData(msgspec.Struct, kw_only=True, frozen=True):
    """A warning the call that made a result raised (``svy.SvyWarning``)."""

    code: str
    level: str
    title: str
    detail: str
    hint: str | None = None
    var: str | None = None
    got: Any = None


@_kinded("estimate")
class EstimateData(msgspec.Struct, kw_only=True, frozen=True):
    """
    Serialization struct for ``svy.estimation.estimate.Estimate``.

    Excludes: strata, singletons, domains.
    """

    kind: Literal["estimate"] = "estimate"
    schema_version: str = SCHEMA_VERSION
    param: str
    variance: str
    alpha: float
    estimates: list[ParamEstData]
    n_strata: int
    n_psus: int
    where: str | None = None
    #: Quantile rule of a median or quantile; None for every other parameter.
    #: Payloads written before this carry "Linear" there, and still decode.
    quantile_rule: str | None = None
    #: How the intervals were built ("logit", "korn-graubard",
    #: "wilson", "fisher", "woodruff" or "wald"); None when decoded from an
    #: older payload.
    ci_method: str | None = None
    #: Which SRS reference the design effect was measured against, or None when
    #: none was requested. Optional so payloads written before it existed still
    #: decode; a deff is ambiguous without it, since the two references differ
    #: by 1 - n/N.
    deff_ref: str | None = None
    #: A mean or total over a categorical variable's levels, which puts each
    #: row's level in its own column, as a proportion does.
    as_factor: bool = False
    #: Labels of the variables whose levels the rows carry, from the sample's
    #: metadata, so a table can show them without it.
    labels: list[VarLabelsData] | None = None
    #: The categories of each Enum variable whose levels the rows carry, in the
    #: Enum's order, which is the order the table lists those levels in.
    level_orders: dict[str, list[str]] | None = None
    #: The warnings the call raised, at WARNING level; None when there were none,
    #: or decoded from an older payload.
    findings: list[FindingData] | None = None
    #: Covariance of the estimates, rows and columns in ``estimates`` order; None
    #: when there is none or decoded from an older payload.
    covariance: list[list[float]] | None = None
    #: False when each row was estimated alone: the off-diagonals are then
    #: zeros, not a covariance of 0, and no difference may use them.
    covariance_filled: bool | None = None


@_kinded("result_list")
class ResultListData(msgspec.Struct, kw_only=True, frozen=True):
    """
    Serialization struct for a ``ResultList``: one call's results of one kind.

    Each member is the saved form of that kind (``EstimateData``, ``GLMMarginsData``, ...),
    with its own ``kind``.
    """

    kind: Literal["result_list"] = "result_list"
    schema_version: str = SCHEMA_VERSION
    members: list[Any] = []


@_kinded("ttest")
class TTestData(msgspec.Struct, kw_only=True, frozen=True):
    """Serialization struct for ``svy.categorical.TTest``."""

    kind: Literal["ttest"] = "ttest"
    schema_version: str = SCHEMA_VERSION
    y: str
    #: None for a one-sample test of ``mean_h0``.
    groups: GroupLevelsData | None = None
    paired: bool = False
    #: The two variables of a paired test, y first; ``y`` is their difference.
    pair: list[str] | None = None
    mean_h0: float = 0.0
    alternative: str = "two-sided"
    alpha: float = 0.05
    variance: str = "Taylor"
    where: str | None = None
    by: list[str] | None = None
    estimates: list[TTestEstData] = []
    tests: list[TTestRowData] = []
    #: The warnings the call raised, at WARNING level; None when there were none.
    findings: list[FindingData] | None = None
    #: Labels of the ``by`` variables and of their levels present; None without labels.
    labels: list[VarLabelsData] | None = None


@_kinded("ranktest")
class RankTestData(msgspec.Struct, kw_only=True, frozen=True):
    """Serialization struct for ``svy.categorical.RankTest``."""

    kind: Literal["ranktest"] = "ranktest"
    schema_version: str = SCHEMA_VERSION
    y: str
    group: str
    levels: list[CatValue]
    #: Value labels of ``levels``, aligned with them; None prints codes.
    level_labels: list[str] | None = None
    score: str
    alternative: str = "two-sided"
    alpha: float = 0.05
    variance: str = "Taylor"
    where: str | None = None
    by: list[str] | None = None
    tests: list[RankTestRowData] = []
    #: The warnings the call raised, at WARNING level; None when there were none.
    findings: list[FindingData] | None = None
    #: Labels of the ``by`` variables and of their levels present; None without labels.
    labels: list[VarLabelsData] | None = None


@_kinded("table")
class TableData(msgspec.Struct, kw_only=True, frozen=True):
    """Serialization struct for ``svy.categorical.table.Table``."""

    kind: Literal["table"] = "table"
    schema_version: str = SCHEMA_VERSION
    row: str
    col: str | None = None
    alpha: float = 0.05
    variance: str | None = None  # "Taylor" or the replicate method; None from older payloads
    estimates: list[CellEstData] = []
    stats: TableStatsData | None = None
    row_levels: list[CatValue] | None = None
    col_levels: list[CatValue] | None = None
    #: What each cell is a share of: "total", "row" or "col".
    share_of: str = "total"
    #: "proportion", "percent" or "count"; None when decoded from an older
    #: payload, whose units were not recorded.
    units: str | None = None
    #: The warnings the call raised, at WARNING level; None when there were none,
    #: or decoded from an older payload.
    findings: list[FindingData] | None = None
    #: Labels of the row and column variables and of their levels present, from
    #: the sample's metadata; None without labels or decoded from an older payload.
    labels: list[VarLabelsData] | None = None


@_kinded("glm_fit")
class GLMFitData(msgspec.Struct, kw_only=True, frozen=True):
    """
    Serialization struct for ``svy.glm.glm.GLMFit``.

    Excludes: covariance. ``term_info`` travels as ``terms``.
    """

    kind: Literal["glm_fit"] = "glm_fit"
    schema_version: str = SCHEMA_VERSION
    y: str
    family: str
    link: str
    stats: GLMStatsData
    coefs: list[GLMCoefData] = []
    feature_names: list[str] = []
    #: Significance level of the coefficient intervals. Optional so payloads
    #: written before it existed still decode, as the 0.05 they were fitted at.
    alpha: float = 0.05
    variance: str | None = None  # "Taylor" or the replicate method; None from older payloads
    #: The fit's ``where=`` domain, formatted for display; None without one.
    where: str | None = None
    #: The offset column the model was fitted with; None without one.
    offset: str | None = None
    #: The predictors, in fit order; None when decoded from an older payload.
    terms: list[TermData] | None = None
    #: The warnings the call raised, at WARNING level; None when there were none,
    #: or decoded from an older payload.
    findings: list[FindingData] | None = None


@_kinded("ordinal_fit")
class OrdinalFitData(msgspec.Struct, kw_only=True, frozen=True):
    """
    Serialization struct for ``svy.glm.OrdinalFit``.

    Excludes: covariance. ``term_info`` travels as ``terms``.
    """

    kind: Literal["ordinal_fit"] = "ordinal_fit"
    schema_version: str = SCHEMA_VERSION
    y: str
    link: str
    #: The outcome's levels, lowest first.
    levels: list[CatValue]
    #: Value labels of the outcome's levels, when the fit printed them.
    level_labels: list[LevelLabelData] | None = None
    stats: OrdinalStatsData
    coefs: list[GLMCoefData] = []
    cuts: list[GLMCoefData] = []
    alpha: float = 0.05
    variance: str = "Taylor"
    where: str | None = None
    offset: str | None = None
    terms: list[TermData] | None = None
    findings: list[FindingData] | None = None


class ParallelTestRowData(msgspec.Struct, kw_only=True, frozen=True):
    """One row of a parallel-lines test (mirrors ``svy.glm.ParallelTestRow``)."""

    term: str
    wald: FDistData
    wald_adj: FDistData


@_kinded("parallel_test")
class ParallelTestData(msgspec.Struct, kw_only=True, frozen=True):
    """Serialization struct for ``svy.glm.ParallelTest``."""

    kind: Literal["parallel_test"] = "parallel_test"
    schema_version: str = SCHEMA_VERSION
    y: str
    link: str
    tests: list[ParallelTestRowData] = []
    variance: str = "Taylor"
    where: str | None = None
    findings: list[FindingData] | None = None


@_kinded("multinomial_fit")
class MultinomialFitData(msgspec.Struct, kw_only=True, frozen=True):
    """
    Serialization struct for ``svy.glm.MultinomialFit``.

    Excludes: covariance. ``term_info`` travels as ``terms``.
    """

    kind: Literal["multinomial_fit"] = "multinomial_fit"
    schema_version: str = SCHEMA_VERSION
    y: str
    base: CatValue
    #: The outcome's levels, the base among them.
    levels: list[CatValue]
    #: Value labels of the outcome's levels, when the fit printed them.
    level_labels: list[LevelLabelData] | None = None
    stats: MultinomialStatsData
    #: One equation per non-base level, in the fit's order.
    coefs: list[MultinomialEquationData] = []
    alpha: float = 0.05
    variance: str = "Taylor"
    where: str | None = None
    terms: list[TermData] | None = None
    findings: list[FindingData] | None = None


@_kinded("glm_pred")
class GLMPredData(msgspec.Struct, kw_only=True, frozen=True):
    """Serialization struct for ``svy.glm.prediction.GLMPred``."""

    kind: Literal["glm_pred"] = "glm_pred"
    schema_version: str = SCHEMA_VERSION
    #: One per row, with the FMI, when imputations are combined.
    df: float | list[float]
    fmi: list[float] | msgspec.UnsetType = msgspec.UNSET
    alpha: float
    variance: str | None = None  # "Taylor" or the replicate method; None from older payloads
    #: The fit's response; None from older payloads.
    y: str | None = None
    est: list[float]
    se: list[float]
    lci: list[float]
    uci: list[float]
    residuals: list[float] | None = None
    #: The outcome level of each row on a multi-level fit; None on a GLM.
    level: list[CatValue] | None = None
    #: Value labels of the outcome's levels, when it has them.
    level_labels: list[LevelLabelData] | None = None


@_kinded("describe")
class DescribeResultData(msgspec.Struct, kw_only=True, frozen=True):
    """
    Serialization struct for ``svy.core.describe.DescribeResult``.

    ``items`` stays as ``list[dict[str, Any]]`` — the DescribeItem union has
    7 variants; full typed sub-structs are deferred.  Each dict carries
    ``mtype`` (a StrEnum value) as an implicit discriminator.
    """

    kind: Literal["describe"] = "describe"
    schema_version: str = SCHEMA_VERSION
    weighted: bool
    weight_col: str | None = None
    drop_nulls: bool
    #: None when every level was listed (``describe(top_k=None)``).
    top_k: int | None
    percentiles: list[float]
    generated_at: str
    notes: str | None = None
    items: list[dict[str, Any]] = []


@_kinded("glm_margins")
class GLMMarginsData(msgspec.Struct, kw_only=True, frozen=True):
    """Serialization struct for ``svy.glm.GLMMargins``."""

    kind: Literal["glm_margins"] = "glm_margins"
    schema_version: str = SCHEMA_VERSION
    y: str
    term: str
    #: The value each variable was set to, aligned with ``est``; None over the observed values.
    at: dict[str, list[CatValue]] | None = None
    contrast: list[str] | None = None
    est: list[float]
    se: list[float]
    lci: list[float]
    uci: list[float]
    #: One per row, with the FMI, when imputations are combined.
    df: float | list[float]
    fmi: list[float] | msgspec.UnsetType = msgspec.UNSET
    alpha: float
    margin_type: str
    variance: str = "Taylor"
    #: The outcome level of each row on a multi-level fit; None on a GLM.
    outcome: list[CatValue] | None = None
    #: Value labels of the ``at`` variables that have them.
    at_labels: list[VarLabelsData] | None = None
    #: Value labels of the outcome's levels, when it has them.
    outcome_labels: list[LevelLabelData] | None = None


@_kinded("sample_size")
class SampleSizeData(msgspec.Struct, kw_only=True, frozen=True):
    """
    Serialization struct for ``svy.size.SampleSize``: the rows of its frames.

    ``sizes`` holds ``to_polars("sizes")`` and ``allocation`` ``to_polars("allocation")``
    (None without ``allocate()``), a dict per row with the goal's inputs as columns.
    """

    kind: Literal["sample_size"] = "sample_size"
    schema_version: str = SCHEMA_VERSION
    sizes: list[dict[str, Any]] = []
    allocation: list[dict[str, Any]] | None = None


@_kinded("power")
class PowerData(msgspec.Struct, kw_only=True, frozen=True):
    """Serialization struct for ``svy.size.Power``: the rows of ``to_polars()``."""

    kind: Literal["power"] = "power"
    schema_version: str = SCHEMA_VERSION
    rows: list[dict[str, Any]] = []


# ---------------------------------------------------------------------------
# Design structs
# ---------------------------------------------------------------------------


class PopSizeData(msgspec.Struct, kw_only=True, frozen=True):
    """Two-stage population sizes (mirrors ``svy.core.design.PopSize``)."""

    psu: str
    ssu: str


class WgtAdjustmentData(msgspec.Struct, kw_only=True, frozen=True):
    """How the design's weight was made (mirrors ``svy.core.design.WgtAdjustment``)."""

    kind: str
    prev_wgt: str
    new_wgt: str
    cells: list[str] | None = None
    aux: list[str] | None = None
    pins_total: bool = True


class _RepWgtsDataBase(msgspec.Struct, kw_only=True, frozen=True):
    prefix: str
    n_reps: int
    df: float | None = None
    padding: int | None = None
    scale: list[float] | None = None
    rep_coefs: list[float] | None = None
    stratum: str | list[str] | None = None
    psu: str | list[str] | None = None
    wgt: str | None = None
    variance_center: str = "rep_mean"


class BootstrapWgtsData(
    _RepWgtsDataBase, kw_only=True, frozen=True, tag="Bootstrap", tag_field="method"
):
    """Mirrors ``svy.core.repwgts.BootstrapWgts``."""

    kind: str = "rao-wu"


class JackknifeWgtsData(
    _RepWgtsDataBase, kw_only=True, frozen=True, tag="Jackknife", tag_field="method"
):
    """Mirrors ``svy.core.repwgts.JackknifeWgts``."""

    kind: str | None = None


class BrrWgtsData(_RepWgtsDataBase, kw_only=True, frozen=True, tag="BRR", tag_field="method"):
    """Mirrors ``svy.core.repwgts.BrrWgts``."""

    fay_coef: float = 0.0


class SdrWgtsData(_RepWgtsDataBase, kw_only=True, frozen=True, tag="SDR", tag_field="method"):
    """Mirrors ``svy.core.repwgts.SdrWgts``."""


RepWgtsData = BootstrapWgtsData | JackknifeWgtsData | BrrWgtsData | SdrWgtsData

#: A stratum as saved: its column's value, a list of them for tuple strata.
StratumValue = CatValue | None | list[CatValue | None]


class SingletonData(msgspec.Struct, kw_only=True, frozen=True):
    """The declared singleton rule (mirrors ``svy.core.design.Singleton``).

    Defaults are left out. ``using`` is a collapse strategy name or the
    (singleton, target) pairs of an explicit mapping, strata as their columns'
    values (dates restored through "temporal"). What the rule did to the data
    is not saved: it is recomputed on load.
    """

    method: str
    domains: str | msgspec.UnsetType = msgspec.UNSET
    on_domain_singletons: str | msgspec.UnsetType = msgspec.UNSET
    using: str | list[tuple[StratumValue, StratumValue]] | msgspec.UnsetType = msgspec.UNSET
    within: list[str] | msgspec.UnsetType = msgspec.UNSET
    order_by: list[str] | msgspec.UnsetType = msgspec.UNSET
    descending: bool | msgspec.UnsetType = msgspec.UNSET
    rng: int | msgspec.UnsetType = msgspec.UNSET
    name: str | msgspec.UnsetType = msgspec.UNSET


@_kinded("design")
class DesignData(msgspec.Struct, kw_only=True, frozen=True):
    """
    Serialization struct for ``svy.core.design.Design``.

    Unlike the result structs it is read back into a live object
    (``svy.serialize.to_design``), and it is only valid with a frame holding
    ``Design.columns()``.
    """

    kind: Literal["design"] = "design"
    schema_version: str = DESIGN_SCHEMA_VERSION
    case_id: str | list[str] | None = None
    wave: str | None = None
    stratum: str | list[str] | None = None
    wgt: str | None = None
    prob: str | None = None
    hit: str | None = None
    mos: str | None = None
    psu: str | list[str] | None = None
    ssu: str | list[str] | None = None
    pop_size: str | PopSizeData | None = None
    wr: bool = False
    rep_wgts: RepWgtsData | None = None
    wgt_adjustment: WgtAdjustmentData | None = None
    singleton: SingletonData | None = None
    #: Saved forms of design parts with no field of their own, by part name.
    parts: dict[str, Any] | None = None


@_kinded("meta")
class MetaData(msgspec.Struct, kw_only=True, frozen=True):
    """
    Serialization struct for a sample's ``MetadataStore`` (``sample.meta``).

    Read back into a live store with ``svy.serialize.to_meta``. ``schemes``
    holds the catalog schemes the variables reference, so the payload stands alone.
    """

    kind: Literal["meta"] = "meta"
    schema_version: str = META_SCHEMA_VERSION
    variables: list[VariableMeta] = []
    schemes: list[CategoryScheme] = []


class ContrastEstData(msgspec.Struct, kw_only=True, frozen=True):
    """One contrast row (mirrors ``svy.estimation.contrast.ContrastEst``)."""

    contrast: str
    est: float
    se: float
    cv: float
    lci: float
    uci: float
    t: float
    p_value: float
    df: float


@_kinded("contrast")
class ContrastData(msgspec.Struct, kw_only=True, frozen=True):
    """
    Serialization struct for ``svy.estimation.contrast.Contrast``.

    Excludes: covariance (the contrasts' joint covariance ``L V Lᵀ``). A saved
    contrast is a result to show, not to combine further: contrasts are taken
    on the live estimate, which has the covariance.
    """

    kind: Literal["contrast"] = "contrast"
    schema_version: str = SCHEMA_VERSION
    variance: str
    alpha: float
    df: float
    #: The parameter and variable of the estimate the contrasts were taken
    #: over; None when unknown.
    param: str | None = None
    y: str | None = None
    estimates: list[ContrastEstData] = []


# ---------------------------------------------------------------------------
# Discriminated union
# ---------------------------------------------------------------------------

ResultData = (
    EstimateData
    | ResultListData
    | TTestData
    | RankTestData
    | ChiSquareData
    | TableData
    | GLMFitData
    | OrdinalFitData
    | MultinomialFitData
    | ParallelTestData
    | GLMPredData
    | DescribeResultData
    | ContrastData
    | GLMMarginsData
    | SampleSizeData
    | PowerData
)
