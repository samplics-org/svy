# src/svy/estimation/estimate.py
from __future__ import annotations

import logging

from collections import Counter
from typing import (
    TYPE_CHECKING,
    Any,
    Collection,
    Iterable,
    Literal,
    Mapping,
    NamedTuple,
    Self,
    Sequence,
)

import msgspec
import numpy as np
import polars as pl

from svy.core.enumerations import PopParam, QuantileMethod
from svy.core.types import Category, Number
from svy.errors import Code, EstimationError
from svy.errors._api import guided_getattr
from svy.errors._findings import merge_findings

# Import central UI helpers
from svy.ui.options import print_option
from svy.ui.printing import (
    finding_notes,
    make_panel,
    ranked_sort_key,
    render_plain_table,
    render_rich_to_str,
    resolve_width,
    sort_display_rows,
)
from svy.utils.experimental import experimental


if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from svy.errors._findings import SvyWarning
    from svy.estimation.contrast import Contrast, ContrastExpr
    from svy.imputation._rubin import Pooled
    from svy.metadata import MetadataStore


log = logging.getLogger(__name__)

_DECIMAL_KEYS = ("est", "se", "lci", "uci", "cv", "deff")


def checked_print_width(width: Any, *, where: str) -> int:
    try:
        w = int(width)
    except Exception as ex:
        raise EstimationError.invalid_type(
            where=where, param="print_width", got=width, expected="int or None"
        ) from ex
    if w <= 20:
        raise EstimationError.invalid_range(
            where=where, param="print_width", got=width, hint="Use more than 20 characters."
        )
    return w


_QUANTILE_PARAMS = (PopParam.QUANTILE, PopParam.MEDIAN)

# Correlation and covariance rows are identified by their (y, x) pair.
_ASSOC_PARAMS = (PopParam.CORR, PopParam.COV)
_PAIR_COLS = ("y", "x")
_IDENTITY_COLS = ("y_var", "x_var")
_EMPTY_SCHEMA = (
    {"y_var": pl.String}
    | dict.fromkeys(("est", "se", "lci", "uci", "cv", "df"), pl.Float64)
    | {"n": pl.Int64}
)
# What follows an estimate's levels, in order; settings come last.
_TAIL_COLS = (*_DECIMAL_KEYS, "df", "fmi", "n", "param", "variance", "alpha")

# Carried by to_polars() but kept out of the printed table: df is a per-row
# value that is constant for most results, so a column would repeat one number
# down the page and widen every table. Reach for it via to_polars().
_HIDDEN_DISPLAY_COLS = ("df", "fmi", "n")


def _display_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in _HIDDEN_DISPLAY_COLS]


_ROW_POS = "__svy_row_pos"


class VarLabels(NamedTuple):
    """A variable's label and the value label of each of its levels in a result."""

    var_label: str
    values: dict[Any, str]


def label_vars(estimates: Sequence[Any], *, param: str, as_factor: bool = False) -> list[str]:
    """Variables whose levels an estimate's rows carry: ``by``, then ``y`` when categorical."""
    first = estimates[0]
    names = list(first.by) if first.by else []
    if param == PopParam.PROP or as_factor:
        names.append(first.y)
    return names


def _row_levels(est: Any, names: Sequence[str], n_by: int) -> list[tuple[str, Any]]:
    levels = est.by_level or (None,) * n_by
    out = [(col, levels[i] if i < len(levels) else None) for i, col in enumerate(names[:n_by])]
    if len(names) > n_by:
        out.append((names[n_by], est.y_level))
    return out


def as_df(df: float) -> Number:
    """Integral df stay int so tables and serialized results keep their dtype."""
    return int(df) if float(df).is_integer() else float(df)


def row_counts(result_df: pl.DataFrame) -> list[int | None]:
    """Per-row record counts from a kernel result frame (its ``n`` column)."""
    if "n" not in result_df.columns:
        return [None] * result_df.height
    return [None if v is None else int(v) for v in result_df["n"].to_list()]


def level_ranks(orders: Mapping[str, Sequence[Any]] | None) -> dict[str, dict[Any, int]]:
    """Each variable's levels mapped to their position in ``orders``."""
    return {var: {v: i for i, v in enumerate(cats)} for var, cats in (orders or {}).items()}


def row_order(
    estimates: Sequence[Any],
    *,
    param: str,
    as_factor: bool = False,
    orders: Mapping[str, Sequence[Any]] | None = None,
) -> list[int]:
    """Positions of ``estimates`` in the order ``to_polars()`` lists them.

    By domain, then by category, each compared with :func:`ranked_sort_key`:
    a variable in ``orders`` (an Enum's categories) by position, any other
    by :func:`row_sort_key`. The sort is stable, so rows sharing their levels
    (correlation pairs) keep their order.
    """
    if len(estimates) < 2:
        return list(range(len(estimates)))
    first = estimates[0]
    n_by = len(first.by) if first.by else 0
    names = label_vars(estimates, param=param, as_factor=as_factor)
    ranks = level_ranks(orders)
    levels = [_row_levels(p, names, n_by) for p in estimates]
    try:
        keys = [tuple(ranked_sort_key(v, ranks.get(c)) for c, v in lv) for lv in levels]
        return sorted(range(len(estimates)), key=keys.__getitem__)
    except TypeError:
        # A level the data lookup could not restore stays a string beside
        # native values; compare everything as text rather than fail.
        keys = [tuple(ranked_sort_key(str(v), ranks.get(c)) for c, v in lv) for lv in levels]
        return sorted(range(len(estimates)), key=keys.__getitem__)


def _code_ranks(
    estimates: Sequence[Any], names: Sequence[str], n_by: int, variables: set[str]
) -> dict[str, dict[Any, int]]:
    """Each of ``variables``' levels among ``estimates`` mapped to its position in code order."""
    codes: dict[str, set[Any]] = {var: set() for var in variables}
    for est in estimates:
        for col, raw in _row_levels(est, names, n_by):
            if col in codes:
                codes[col].add(raw)
    out = {}
    for var, raws in codes.items():
        try:
            ordered = sorted(raws, key=ranked_sort_key)
        except TypeError:
            # Same fallback as row_order: a level left as text beside native values.
            ordered = sorted(raws, key=lambda v: ranked_sort_key(str(v)))
        out[var] = {raw: i for i, raw in enumerate(ordered)}
    return out


def _label_of(lab: VarLabels | None, raw: Any) -> str | None:
    if raw is None:
        return None
    return lab.values.get(raw, _display_level(raw)) if lab is not None else _display_level(raw)


def result_column_clash(name: str, *, where: str) -> EstimationError:
    return EstimationError.ValueError(
        title="Variable clashes with a result column",
        detail=f"Every row of this result carries '{name}', which is also a variable here.",
        code=Code.RESULT_COLUMN_CLASH,
        where=where,
        hint="Rename the variable before the analysis.",
    )


def reject_column_clash(variables: Iterable[str], columns: Iterable[str], *, where: str) -> None:
    """Raise when a variable's column would overwrite one of the result's ``columns``."""
    clash = sorted(set(variables) & set(columns))
    if clash:
        raise result_column_clash(clash[0], where=where)


def _number_columns(estimates: Sequence[Any], *, param: str) -> set[str]:
    """The number columns an estimate's rows fill; ``deff`` only when requested."""
    keys = (*_DECIMAL_KEYS, "df", "fmi", "n")
    empty = (None, msgspec.UNSET)
    filled = {k for k in keys if any(getattr(e, k, None) not in empty for e in estimates)}
    return filled | ({"p"} if param == PopParam.QUANTILE else set())


def _shown_names(
    names: Sequence[str], labels: Mapping[str, VarLabels], numbers: set[str]
) -> dict[str, str]:
    """Each variable's printed column, kept apart from the others and from ``numbers``.

    Variable labels, or names when two columns would share a heading; a name
    that is itself a number column prints as ``<name> (level)``.
    """
    shown = {v: (labels[v].var_label if v in labels else "") or v for v in names}
    if len(set(shown.values())) == len(names) and not numbers & set(shown.values()):
        return shown
    return {v: f"{v} (level)" if v in numbers else v for v in names}


def with_settings(df: pl.DataFrame, settings: Mapping[str, Any], *, where: str) -> pl.DataFrame:
    """``df`` with each setting as a trailing column, the same on every row."""
    for name in settings:
        if name in df.columns:
            raise result_column_clash(name, where=where)
    return df.with_columns(
        pl.lit(v, dtype=pl.String if v is None else None).alias(k) for k, v in settings.items()
    )


def with_label_columns(
    df: pl.DataFrame, labels: Mapping[str, VarLabels] | None, *, where: str
) -> pl.DataFrame:
    """``df`` with a ``<var>_label`` column after each of its columns that has value labels."""
    for var, lab in (labels or {}).items():
        if var not in df.columns or not lab.values:
            continue
        name = f"{var}_label"
        if name in df.columns:
            raise EstimationError.ValueError(
                title="Label column clashes with a variable",
                detail=f"The labels of '{var}' would go in '{name}', which is also a variable here.",
                code=Code.LABEL_COLUMN_CLASH,
                where=where,
                hint="Rename the variable, or pass use_labels=False.",
            )
        values = [_label_of(lab, v) for v in df.get_column(var).to_list()]
        df = df.insert_column(df.get_column_index(var) + 1, pl.Series(name, values, pl.String))
    return df


def estimate_frame(
    estimates: Sequence[Any] | None,
    *,
    param: str,
    as_factor: bool = False,
    tidy: bool = True,
    labels: Mapping[str, VarLabels] | None = None,
    display: bool = False,
    row_index: str | None = None,
    orders: Mapping[str, Sequence[Any]] | None = None,
    settings: Mapping[str, Any] | None = None,
) -> pl.DataFrame:
    """The table of an estimate's rows, shared by ``Estimate`` and its serialized form.

    ``estimates`` are ``ParamEst`` or ``ParamEstData`` rows, which share their
    field names. The data view (``display=False``) keeps the codes under the
    variable names and adds a ``<var>_label`` column for each variable with
    value labels in ``labels``; rows sort by code. The display view, which
    printing uses, puts the labels in place of the codes and the variable
    labels in place of the names; labelled levels still sort by code, others
    on what is shown. Either view
    lists the levels of a variable in ``orders`` (an Enum's categories) in
    that order. Correlation and covariance rows also carry their pair in
    ``y`` and ``x`` columns, after the domains. ``row_index`` adds a first
    column holding each row's position in ``estimates``.
    """
    if not estimates:
        if display or not tidy:
            return pl.DataFrame()
        # An empty result has no levels to type, but its numbers and settings are known.
        df = pl.DataFrame(schema=_EMPTY_SCHEMA)
        df = with_settings(df, settings or {}, where="Estimate.to_polars")
        return df.insert_column(0, pl.Series(row_index, [], pl.UInt32)) if row_index else df
    labels = labels or {}
    first = estimates[0]
    n_by = len(first.by) if first.by else 0
    names = label_vars(estimates, param=param, as_factor=as_factor)
    labelled = {v for v in names if v in labels and labels[v].values}
    pair = param in _ASSOC_PARAMS

    if not tidy:
        recs = []
        combined = "fmi" in _number_columns(estimates, param=param)
        for p in estimates:
            rec: dict[str, Any] = {}
            for f in p.__struct_fields__:
                if f == "fmi" and not combined:
                    continue
                rec[f] = getattr(p, f)
                if f == "by_level":
                    # A struct keyed by variable, since levels of several
                    # variables differ in type and a list holds one type.
                    by_levels = _row_levels(p, names, n_by)[:n_by]
                    rec[f] = dict(by_levels) if p.by else None
                    if labelled & set(names[:n_by]):
                        rec["by_label"] = {
                            c: _label_of(labels.get(c), raw) for c, raw in by_levels
                        }
                elif f == "y_level" and len(names) > n_by and names[n_by] in labelled:
                    rec["y_level_label"] = _label_of(labels[names[n_by]], p.y_level)
            recs.append(rec)
        df = pl.from_dicts(recs)
        return df.with_row_index(row_index) if row_index else df

    pair_labelled = pair and any(
        labels.get(v) and labels[v].var_label for e in estimates for v in (e.y, e.x)
    )
    has_x = any(e.x is not None for e in estimates)
    numbers = _number_columns(estimates, param=param)
    if not display:
        identity = {*_IDENTITY_COLS}
        if pair_labelled:
            identity |= {f"{c}_label" for c in _IDENTITY_COLS}
        reject_column_clash(names, identity | numbers, where="Estimate.to_polars")
    heads = _shown_names(names, labels, numbers) if display else {}
    if pair and display:
        shown = [((labels[c].var_label if c in labels else "") or c) for c in names]
        clash = sorted(set(_PAIR_COLS) & set(shown))
        if clash:
            from svy.errors import EstimationError

            raise EstimationError.ValueError(
                title="Domain variable clashes with the pair columns",
                detail=(
                    f"Each row names its pair in 'y' and 'x', but '{clash[0]}' is "
                    "also a domain column here."
                ),
                code=Code.PAIR_COLUMN_CLASH,
                where="Estimate.to_polars",
                hint="Rename the domain variable before estimating.",
            )

    show_prob = param == PopParam.QUANTILE
    rows = []
    for pos, est in enumerate(estimates):
        r: dict[str, Any] = {_ROW_POS: pos}
        if not display:
            for col, var in zip(_IDENTITY_COLS, (est.y, est.x)):
                if col == "x_var" and not has_x:
                    continue
                r[col] = var
                if pair_labelled:
                    r[f"{col}_label"] = (labels[var].var_label if var in labels else "") or var
        if show_prob and est.p is not None:
            # Leading column, so quantiles read p → estimate left to right.
            r["p"] = est.p
        for col, raw in _row_levels(est, names, n_by):
            lab = labels.get(col)
            if display:
                r[heads[col]] = _label_of(lab, raw)
                continue
            r[col] = raw
        if pair and display:
            for col in _PAIR_COLS:
                var = getattr(est, col)
                r[col] = (labels[var].var_label if var in labels else "") or var
        for key in _DECIMAL_KEYS:
            val = getattr(est, key, None)
            if val is not None:
                r[key] = val
        if est.df is not None:
            r["df"] = float(est.df) if not display else est.df
        if "fmi" in numbers:
            r["fmi"] = est.fmi
        if est.n is not None:
            r["n"] = est.n
        rows.append(r)

    # Labelled levels sort by code in both views, so a questionnaire's answer
    # order survives printing; other display rows sort on the text shown.
    skip = {*_DECIMAL_KEYS, _ROW_POS, "fmi", "n"}
    if pair:
        # Pairs keep the order they were requested in within each domain.
        skip |= {*_PAIR_COLS, *(f"{c}_label" for c in _PAIR_COLS)}
    if not display:
        skip |= {"df", *_IDENTITY_COLS, *(f"{c}_label" for c in _IDENTITY_COLS)}
    code_ranks = level_ranks(orders)
    if display:
        code_ranks |= _code_ranks(estimates, names, n_by, labelled - code_ranks.keys())
    # A column's name and values differ between the views; rank what is shown.
    ranks: dict[str, dict[Any, int]] = {}
    for var, rank in code_ranks.items():
        if var not in names:
            continue
        lab = labels.get(var)
        if not display:
            ranks[var] = rank
            continue
        shown: dict[Any, int] = {}
        for raw, i in rank.items():
            shown.setdefault(_label_of(lab, raw), i)
        ranks[heads[var]] = shown
    sort_display_rows(rows, numeric_keys=skip, ranks=ranks)
    order = [r.pop(_ROW_POS) for r in rows]
    df = pl.from_dicts(rows)
    if not display:
        df = with_label_columns(df, {c: labels[c] for c in labelled}, where="Estimate.to_polars")
        df = with_settings(df, settings or {}, where="Estimate.to_polars")
    if row_index:
        df = df.insert_column(0, pl.Series(row_index, order, dtype=pl.UInt32))
    return df


def stack_estimate_frames(frames: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """Stack an estimate list's member frames, one row per estimate, levels before the numbers."""
    frames = [f for f in frames if not f.is_empty()]
    if not frames:
        return pl.DataFrame()
    df = pl.concat(frames, how="diagonal_relaxed")
    tail = [c for c in _TAIL_COLS if c in df.columns]
    return df.select(pl.exclude(tail), *tail)


def _header_plain(lines: Sequence[tuple[str, str]]) -> list[str]:
    return [f"  {key}: {value}" for key, value in lines]


def _header_rich(lines: Sequence[tuple[str, str]]) -> list[Any]:
    """The header lines as dim-keyed rich Text.

    No spacer after them: the table's top edge already renders as a blank line.
    """
    from rich.text import Text

    out: list[Any] = []
    for key, value in lines:
        text = Text()
        text.append(f"{key}: ", style="dim")
        text.append(value)
        out.append(text)
    return out


def _display_level(value: Any) -> str:
    """A level as printed: bools lowercase, as polars prints them."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _kernel_level_str(value: Any, *, as_float: bool = False) -> str:
    """``value`` spelled the way polars casts it to text (``True`` → ``"true"``)."""
    if value is None:
        return "__Null__"
    if isinstance(value, str):
        return value
    if as_float and isinstance(value, (bool, int, float)):
        value = float(value)
    try:
        return pl.Series([value]).cast(pl.Utf8).item()
    except Exception:
        return str(value)


# -----------------------------------------------------------------------------
# Data Classes
# -----------------------------------------------------------------------------


class ParamEst(msgspec.Struct, frozen=True):
    y: str
    est: Number
    se: Number
    cv: Number
    lci: Number
    uci: Number
    by: tuple[str, ...] | None = None
    by_level: tuple[Category, ...] | None = None
    y_level: Category | None = None
    x: str | None = None
    x_level: Category | None = None
    deff: Number | None = None
    df: Number | None = None
    #: Target probability, set only for quantile estimates (0.5 for the median).
    p: Number | None = None
    #: Records behind this row: in its domain, with a nonzero weight and the
    #: variables present (after ``where=`` and null handling).
    n: int | None = None
    #: Fraction of missing information, set when the row combines imputations.
    fmi: Number | None = None

    def to_dict(self) -> dict[str, object]:
        return {f: getattr(self, f) for f in self.__struct_fields__}


class Estimate:
    """
    Container for estimation results.

    ``estimates`` are sorted by domain level, then by category level, in the
    order ``to_polars()`` lists them: numbers numerically, strings naturally
    (``"a2"`` before ``"a10"``), and the levels of an Enum column in the
    Enum's order (recorded in ``level_orders``). ``keys()``, ``domains`` and
    the rows and columns of ``covariance`` follow the same order.
    """

    __getattr__ = guided_getattr("Estimate", "Estimate")

    __slots__ = (
        "param",
        "quantile_rule",
        "ci_method",
        "alpha",
        "estimates",
        "covariance",
        "strata",
        "singletons",
        "domains",
        "variance",
        "deff_ref",
        "n_strata",
        "n_psus",
        "as_factor",
        "level_orders",
        "where",
        "design_df",
        "findings",
        "_cov_filled",
        "_pooled",
        "_decimals",
        "_layout",
        "_print_width",
        "_use_labels",
        "_metadata",
    )

    def __init__(
        self,
        param: PopParam,
        *,
        alpha: float = 0.05,
        metadata: "MetadataStore | None" = None,
    ):
        self.param = param
        self.alpha = alpha
        self.estimates: list[ParamEst] = []
        self.covariance: np.ndarray = np.zeros((0, 0))
        self.strata: Sequence[Category] = []
        self.singletons: Sequence[Category] = []
        self.domains: Sequence[Category] = []
        self.variance: str = "Taylor"
        #: Which SRS reference the design effect was measured against, or None
        #: when no design effect was requested. Recorded because a deff is
        #: ambiguous without it: the two references differ by 1 - n/N.
        self.deff_ref: str | None = None
        self.n_strata: int = 0
        self.n_psus: int = 0
        self.as_factor: bool = False
        #: The categories of each Enum variable whose levels the rows carry,
        #: in the Enum's order; the rows list those levels in this order.
        self.level_orders: dict[str, list[str]] = {}
        #: Quantile rule of a median or quantile; None for every other parameter.
        self.quantile_rule: QuantileMethod | None = None
        #: How the intervals were built: "logit", "korn-graubard" or
        #: "wilson" for proportions, "fisher" for correlations, "woodruff" for
        #: Taylor quantiles, "wald" (est ± t·se) otherwise.
        self.ci_method: str | None = None
        self.where: str | None = None
        #: Full design degrees of freedom (R's ``degf``), as opposed to the
        #: per-row domain-aware df. Cross-domain contrasts are referred to
        #: this value.
        self.design_df: Number | None = None
        #: What the call found about the design that affects these estimates,
        #: e.g. strata with a single PSU in a domain (``DOMAIN_SINGLETON_PSU``);
        #: printed as notes under the table.
        self.findings: list[SvyWarning] = []
        #: Whether the off-diagonals of ``covariance`` were actually computed.
        #: Multi-variable convenience calls estimate each variable
        #: independently and leave them zeroed; ``contrast()`` refuses those.
        self._cov_filled: bool = False
        #: The within- and between-imputation covariances behind the rows.
        self._pooled: Pooled | None = None

        self._decimals = None
        self._layout = "auto"
        self._print_width = None
        self._use_labels = None
        self._metadata = metadata

    # =========================================================================
    # Label resolution helpers
    # =========================================================================

    def _resolve_use_labels(self) -> bool:
        """Resolve whether to use labels: style() -> svy.set_print_options."""
        if self._use_labels is not None:
            return self._use_labels
        return print_option("use_labels")

    def _get_var_label(self, var: str, use_labels: bool | None = None) -> str:
        """Get variable label or fall back to variable name."""
        resolve = use_labels if use_labels is not None else self._resolve_use_labels()
        if not resolve or self._metadata is None:
            return var
        resolved = self._metadata._resolve(var)
        return resolved.var_label if resolved.has_var_label else var

    def _levels(self) -> dict[str, dict[Category, None]]:
        """The levels of each variable among the rows."""
        if not self.estimates:
            return {}
        names = label_vars(self.estimates, param=self.param, as_factor=self.as_factor)
        n_by = len(self.estimates[0].by or ())
        out: dict[str, dict[Category, None]] = {var: {} for var in names}
        for p in self.estimates:
            for var, raw in _row_levels(p, names, n_by):
                if raw is not None:
                    out[var][raw] = None
        return out

    def _get_value_label(
        self,
        var: str,
        value: Category,
        use_labels: bool | None = None,
        *,
        levels: Collection[Category] = (),
    ) -> str:
        """Get value label or fall back to string representation."""
        resolve = use_labels if use_labels is not None else self._resolve_use_labels()
        if not resolve or self._metadata is None:
            return _display_level(value)
        label = self._metadata._resolve(var).display(value, levels=levels)
        return _display_level(value) if label == str(value) else label

    # =========================================================================
    # Label configuration
    # =========================================================================

    @property
    def use_labels(self) -> bool:
        """Whether to display labels (True) or raw codes (False)."""
        return self._resolve_use_labels()

    def _context(self) -> str:
        """Variance method, plus the quantile rule and design-effect reference when they apply.

        The reference belongs in the header rather than the frame: a deff is
        ambiguous without it, since the two references differ by 1 - n/N, but
        `to_polars` deliberately carries no provenance at all.
        """
        parts = [self.variance.upper()]
        if self._pooled is not None:
            parts.append(f"imputations={self._pooled.n_imputations}")
        if self.param in _QUANTILE_PARAMS and self.quantile_rule is not None:
            parts.append(f"quantile_rule={self.quantile_rule.value.lower()}")
        if self.deff_ref:
            parts.append(f"deff={self.deff_ref}")
        return ", ".join(parts)

    @property
    def metadata(self) -> "MetadataStore | None":
        """Get the metadata store."""
        return self._metadata

    @metadata.setter
    def metadata(self, value: "MetadataStore | None") -> None:
        """Set the metadata store."""
        self._metadata = value

    # --- Properties ---

    @property
    def decimals(self) -> int | dict[str, int] | None:
        return self._decimals

    def _set_decimals(self, value: int | dict[str, int] | None) -> None:
        if value is None or isinstance(value, int):
            self._decimals = value
        elif isinstance(value, dict):
            unknown = [k for k in value if k not in _DECIMAL_KEYS]
            if unknown:
                raise EstimationError.invalid_choice(
                    where="Estimate.style",
                    param="decimals",
                    got=unknown,
                    allowed=_DECIMAL_KEYS,
                )
            self._decimals = dict(value)
        else:
            raise EstimationError.invalid_type(
                where="Estimate.style",
                param="decimals",
                got=value,
                expected="int | dict[str, int] | None",
            )

    @property
    def print_width(self) -> int | None:
        return self._print_width

    @property
    def layout(self) -> Literal["auto", "horizontal", "vertical"]:
        return self._layout

    def _set_layout(self, value: Literal["auto", "horizontal", "vertical"]) -> None:
        if value not in ("auto", "horizontal", "vertical"):
            raise EstimationError.invalid_choice(
                where="Estimate.style",
                param="layout",
                got=value,
                allowed=("auto", "horizontal", "vertical"),
            )
        self._layout = value

    # --- Export ---

    def to_dicts(self) -> list[dict[str, Any]]:
        return [p.to_dict() for p in self.estimates] if self.estimates else []

    def to_polars(self, *, tidy: bool = True, use_labels: bool | None = None) -> pl.DataFrame:
        """
        The estimates as a DataFrame, one row per estimate.

        Each row leads with its variable (``y_var``, and ``x_var`` for a ratio
        or a pair) and ends with ``param``, ``variance`` and ``alpha``, so the
        frame reads on its own. Levels keep their codes under the variable's name. With labels on,
        each variable that has value labels gets a ``<var>_label`` column
        next to it. With ``tidy=False``, ``by_level`` (and ``by_label``) is a
        struct keyed by variable, and ``y_level_label`` follows ``y_level``.
        Rows sort by code.

        Parameters
        ----------
        tidy : bool
            One column per variable (default), or the raw rows with ``by``
            and ``by_level`` as list columns.
        use_labels : bool | None
            Add the label columns. None uses the instance/class default.
        """
        resolve = use_labels if use_labels is not None else self._resolve_use_labels()
        return estimate_frame(
            self.estimates,
            param=self.param,
            as_factor=self.as_factor,
            tidy=tidy,
            labels=self._labels() if resolve else None,
            orders=self.level_orders,
            settings={
                "param": str(self.param),
                "variance": self.variance,
                "alpha": float(self.alpha),
            },
        )

    def _to_polars_printable(self, *, use_labels: bool | None = None) -> pl.DataFrame:
        """
        Convert estimates to a printable DataFrame.

        Parameters
        ----------
        use_labels : bool | None
            If True, apply value labels to by_level and y_level columns.
            If None, uses instance/class default.

        Returns
        -------
        pl.DataFrame
            DataFrame formatted for display.
        """
        resolve = use_labels if use_labels is not None else self._resolve_use_labels()
        return estimate_frame(
            self.estimates,
            param=self.param,
            as_factor=self.as_factor,
            labels=self._labels() if resolve else None,
            display=True,
            orders=self.level_orders,
        )

    def _labels(self) -> dict[str, VarLabels]:
        """The label of each variable whose levels the rows carry, and of each level present.

        Empty without metadata. Only levels that appear in the result are
        included, so this is what a serialized estimate stores.
        """
        if self._metadata is None or not self.estimates:
            return {}
        out: dict[str, VarLabels] = {}
        for col, levels in self._levels().items():
            resolved = self._metadata._resolve(col)
            values: dict[Any, str] = {}
            if resolved.has_value_labels:
                values = {
                    raw: self._get_value_label(col, raw, use_labels=True, levels=levels)
                    for raw in levels
                }
            out[col] = VarLabels(resolved.var_label if resolved.has_var_label else "", values)
        if self.param in _ASSOC_PARAMS:
            for var in dict.fromkeys(v for p in self.estimates for v in (p.y, p.x)):
                if var is None or var in out:
                    continue
                resolved = self._metadata._resolve(var)
                out[var] = VarLabels(resolved.var_label if resolved.has_var_label else "", {})
        return out

    def _y_level_column(self, *, use_labels: bool | None = None) -> str | None:
        """Name of the column holding this estimate's category levels, if any.

        Proportions (and ``as_factor`` totals) put the level in a column named
        after the variable itself, which reads well alone but collides when
        several are stacked -- see ``_EstimateStack._combined``.
        """
        if not self.estimates:
            return None
        if not (self.param == PopParam.PROP or self.as_factor):
            return None
        resolve = use_labels if use_labels is not None else self._resolve_use_labels()
        names = label_vars(self.estimates, param=self.param, as_factor=self.as_factor)
        numbers = _number_columns(self.estimates, param=self.param)
        return _shown_names(names, self._labels() if resolve else {}, numbers)[names[-1]]

    def _estimand_line(self, *, use_labels: bool | None = None) -> tuple[str, str] | None:
        """The header line naming the estimated variable, or None when the table does.

        Proportions (and ``as_factor`` totals) head their level column with the
        variable. Correlations and covariances vary their pair by row.
        """
        if not self.estimates or self.as_factor:
            return None
        if self.param in (PopParam.PROP, PopParam.CORR, PopParam.COV):
            return None
        p = self.estimates[0]
        y = self._get_var_label(p.y, use_labels=use_labels)
        if self.param == PopParam.RATIO and p.x is not None:
            return "y / x", f"{y} / {self._get_var_label(p.x, use_labels=use_labels)}"
        return "y", y

    def _header_lines(self) -> list[tuple[str, str]]:
        lines = []
        estimand = self._estimand_line()
        if estimand is not None:
            lines.append(estimand)
        if self.where:
            lines.append(("where", self.where))
        return lines

    # --- Contrasts & covariance ---

    def _row_key(self, p: ParamEst) -> Any:
        """The contrast key identifying one estimate row.

        Domain estimates key on their by-level (a tuple when several ``by``
        variables), categorical proportions on the y-level, and combined
        cases on the (by-levels..., y-level) tuple. Correlation and
        covariance rows end with their (y, x) pair. A single ungrouped row
        keys on the variable name itself.
        """
        parts: list = []
        if p.by_level:
            parts.extend(p.by_level)
        if (self.param == PopParam.PROP or self.as_factor) and p.y_level is not None:
            parts.append(p.y_level)
        if self.param in _ASSOC_PARAMS:
            parts.extend((p.y, p.x))
        if not parts:
            return p.y
        return parts[0] if len(parts) == 1 else tuple(parts)

    def keys(self, *, labels: bool = False) -> list:
        """Contrast keys, one per estimate row, in row (and covariance) order.

        With ``labels=True``, each key component is replaced by its metadata
        value label where one exists, with the code when levels share a label:
        ``Yes (1)``, ``Yes (2)``. Both forms are accepted by :meth:`contrast`.
        """
        raw = [self._row_key(p) for p in self.estimates]
        if not labels or self._metadata is None:
            return raw
        names = self._level_names(codes=True)
        return [self._labeled_key(p, k, names) for p, k in zip(self.estimates, raw)]

    def _level_names(self, *, codes: bool) -> dict[str, dict[Category, str]]:
        """Each variable's levels by value label; ``codes`` adds the code to a shared label."""
        out: dict[str, dict[Category, str]] = {}
        for var, levels in self._levels().items():
            text = {
                raw: self._get_value_label(var, raw, use_labels=True, levels=levels)
                for raw in levels
            }
            uses = Counter(text.values())
            out[var] = {
                raw: f"{t} ({_display_level(raw)})" if codes and uses[t] > 1 else t
                for raw, t in text.items()
            }
        return out

    def _labeled_key(
        self, p: ParamEst, key: Any, names: Mapping[str, Mapping[Category, str]]
    ) -> Any:
        """The key with every component swapped for its name."""
        labeled: list = []
        if p.by_level:
            labeled.extend(names[var][val] for var, val in zip(p.by or (), p.by_level))
        if (self.param == PopParam.PROP or self.as_factor) and p.y_level is not None:
            labeled.append(names[p.y][p.y_level])
        if self.param in _ASSOC_PARAMS:
            labeled.extend((p.y, p.x))
        if not labeled:
            return key
        return labeled[0] if len(labeled) == 1 else tuple(labeled)

    def _label_aliases(self) -> list[tuple[Any, int]]:
        """(label key, row) pairs, so that a label shared by several rows is ambiguous."""
        if self._metadata is None:
            return []
        names = [self._level_names(codes=codes) for codes in (False, True)]
        return [
            (self._labeled_key(p, self._row_key(p), n), i)
            for i, p in enumerate(self.estimates)
            for n in names
        ]

    def _string_level_aliases(self) -> list[tuple[Any, int]]:
        """Keys as they were spelled when levels came back as strings.

        Levels used to be the kernel's text (``"false"``, and ``"1.0"`` for an
        ``as_factor`` total), so contrasts written against those keys still
        resolve. Pairs rather than a dict, so a spelling shared by two rows
        is ambiguous instead of silently picking one.
        """
        float_y = self.as_factor and self.param != PopParam.PROP
        pairs: list[tuple[Any, int]] = []
        for i, p in enumerate(self.estimates):
            parts = [_kernel_level_str(v) for v in (p.by_level or ())]
            if (self.param == PopParam.PROP or self.as_factor) and p.y_level is not None:
                parts.append(_kernel_level_str(p.y_level, as_float=float_y))
            if parts and self.param in _ASSOC_PARAMS:
                parts.extend((p.y, p.x))
            if parts:
                pairs.append((parts[0] if len(parts) == 1 else tuple(parts), i))
        return pairs

    def _reversed_pair_aliases(self) -> list[tuple[Any, int]]:
        """Correlation and covariance are symmetric, so ``(x, y)`` names the ``(y, x)`` row too."""
        if self.param not in _ASSOC_PARAMS:
            return []
        return [
            ((*(p.by_level or ()), p.x, p.y), i)
            for i, p in enumerate(self.estimates)
            if p.x != p.y
        ]

    def contrast(
        self,
        contrasts: "Mapping[Any, Any] | ContrastExpr",
        *,
        alpha: float | None = None,
    ) -> "Contrast":
        """Estimate linear contrasts between this result's estimands.

        ``contrasts`` is a contrast expression built from :func:`svy.estd`
        references (``estd("E") - estd("H")``), a sparse ``{key: coef}``
        dict, or several named contrasts ``{"name": expression-or-dict}``.
        Keys are the row identities listed by :meth:`keys` — metadata value
        labels are accepted wherever they are unambiguous. Unmentioned
        estimands get coefficient 0; unknown and ambiguous keys raise.

        Inference is t-based on the full design degrees of freedom
        (:attr:`design_df`, R's ``degf`` convention), not the per-row
        domain-aware df. When the estimates combine imputations, each contrast
        gets its own df from its within- and between-imputation variances.
        """
        from svy.errors import EstimationError
        from svy.estimation.contrast import linear_contrast
        from svy.utils.checks import validate_alpha

        if alpha is not None:
            alpha = validate_alpha(alpha, where="Estimate.contrast")

        if self.param in (PopParam.QUANTILE, PopParam.MEDIAN):
            raise EstimationError.ValueError(
                title="Contrasts are not defined for quantiles",
                detail=(
                    "Woodruff quantile intervals do not arise from a "
                    "linearized score column, so no between-quantile "
                    "covariance exists to combine them with."
                ),
                code=Code.CONTRAST_UNSUPPORTED_PARAM,
                where="Estimate.contrast",
                param="param",
                got=self.param.name,
            )
        if not self.estimates:
            raise EstimationError.ValueError(
                title="Nothing to contrast",
                detail="This result carries no estimates.",
                code=Code.CONTRAST_EMPTY,
                where="Estimate.contrast",
            )
        k = len(self.estimates)
        if k > 1 and not self._cov_filled and self.param in _ASSOC_PARAMS:
            raise EstimationError.ValueError(
                title="No between-estimate covariance on this result",
                detail=(
                    "Correlation and covariance results carry no covariance "
                    "between their rows, so only a single-row result can be "
                    "contrasted."
                ),
                code=Code.CONTRAST_NO_COVARIANCE,
                where="Estimate.contrast",
            )
        if k > 1 and not self._cov_filled:
            raise EstimationError.ValueError(
                title="No between-estimate covariance on this result",
                detail=(
                    "Multi-variable convenience calls estimate each variable "
                    "independently, so no covariance between their rows was "
                    "computed. Re-run the single-variable form (e.g. "
                    "prop('y') instead of prop(['y', ...])) and contrast "
                    "that result."
                ),
                code=Code.CONTRAST_NO_COVARIANCE,
                where="Estimate.contrast",
            )

        df = self.design_df
        if df is None:
            row_dfs = [p.df for p in self.estimates if p.df is not None]
            if not row_dfs:
                raise EstimationError.ValueError(
                    title="No degrees of freedom on this result",
                    detail="Neither a design df nor per-row df is available.",
                    code=Code.CONTRAST_NO_DF,
                    where="Estimate.contrast",
                )
            df = max(row_dfs)

        values = np.array([p.est for p in self.estimates], dtype=float)
        result = linear_contrast(
            self.keys(),
            values,
            self.covariance,
            contrasts,
            df=float(df),
            alpha=alpha if alpha is not None else self.alpha,
            variance=self.variance,
            pooled=self._pooled,
            aliases=[
                *self._string_level_aliases(),
                *self._label_aliases(),
                *self._reversed_pair_aliases(),
            ],
        )
        result.param = self.param.value
        result.y = self.estimates[0].y if self.estimates else None
        return result

    def covariance_to_polars(self) -> pl.DataFrame:
        """Tidy lower-triangle view of the between-estimate covariance.

        One row per (key_a, key_b) pair including the diagonal; the dense
        matrix stays on :attr:`covariance` in :meth:`keys` order.
        """
        keys = [str(k) for k in self.keys()]
        cov = np.asarray(self.covariance)
        rows = [
            {"key_a": keys[i], "key_b": keys[j], "cov": float(cov[i, j])}
            for i in range(len(keys))
            for j in range(i + 1)
        ]
        return pl.from_dicts(rows) if rows else pl.DataFrame()

    # --- Formatting ---

    def _get_precision(self, col: str) -> int:
        conf = self._decimals if self._decimals is not None else print_option("decimals")
        defaults = {"cv": 2, "est": 4, "se": 4, "lci": 4, "uci": 4, "deff": 4}
        if conf is None:
            return defaults.get(col, 4)
        if isinstance(conf, int):
            return conf
        return conf.get(col, defaults.get(col, 4))

    def _format_val(self, col: str, v: Any) -> str:
        if v is None:
            return ""
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        if isinstance(v, (float, np.floating)):
            prec = self._get_precision(col)
            val = float(v)
            if col == "cv":
                return f"{val * 100:.{prec}f}"
            if col in ("est", "se", "lci", "uci"):
                return f"{val:,.{prec}f}"
            return f"{val:.{prec}f}"
        return str(v)

    # --- Rendering ---

    def __plain_str__(self) -> str:
        """
        Plain-text fallback used when rich is not installed.
        Called by printing.plain_text_fallback(); must NOT call str(self).
        """
        df = self._to_polars_printable()
        if df.is_empty():
            return f"Estimate: {self.param.name} ({self._context()}) — <no estimates>"

        lines = [f"Estimate: {self.param.name} ({self._context()})"]
        lines.extend(_header_plain(self._header_lines()))
        lines.append("")

        shown = _display_columns(df)
        headers = [f"{c} (%)" if c == "cv" else c for c in shown]
        rows = [[self._format_val(c, row[c]) for c in shown] for row in df.iter_rows(named=True)]
        lines.append(render_plain_table(headers, rows))
        lines.extend(finding_notes(self.findings))

        return "\n".join(lines)

    def __str__(self) -> str:
        """
        Return string representation for standard print().
        Delegates completely to svy.ui.printing for consistency.
        """
        try:
            # 1. Resolve width (checks instance -> class -> env -> default)
            w = resolve_width(self)
            # 2. Render to string using the centralized console config
            return render_rich_to_str(self, width=w)
        except Exception:
            return self.__repr__()

    def __rich_console__(self, console, options):
        """Integration with the Rich library for pretty printing."""
        from rich import box
        from rich.table import Table
        from rich.text import Text

        df = self._to_polars_printable()

        if df.is_empty():
            yield Text("<no estimates>", style="italic dim")
            return

        content = _header_rich(self._header_lines())

        # TABLE CONFIGURATION
        table = Table(
            show_header=True,
            header_style="bold",
            box=box.SIMPLE_HEAVY,
            show_edge=True,
            show_lines=False,
            pad_edge=False,
            expand=False,
        )

        shown = _display_columns(df)

        for col in shown:
            justify = "right" if col in _DECIMAL_KEYS else "left"
            header = f"{col} (%)" if col == "cv" else col
            # A number too wide for its column folds; an ellipsis would hide digits.
            overflow = "fold" if justify == "right" else "ellipsis"
            table.add_column(header, justify=justify, overflow=overflow)

        for row in df.iter_rows(named=True):
            vals = [self._format_val(col, row[col]) for col in shown]
            table.add_row(*vals)

        content.append(table)
        content.extend(Text(n, style="dim") for n in finding_notes(self.findings))

        title = f"Estimate: [bold]{self.param.name}[/bold] ({self._context()})"

        # PANEL CONFIGURATION
        yield make_panel(content, title=title, obj=self, kind="estimate")

    def style(
        self,
        *,
        decimals: int | dict[str, int] | None = None,
        print_width: int | None = None,
        use_labels: bool | None = None,
        layout: Literal["auto", "horizontal", "vertical"] | None = None,
    ) -> "Estimate":
        """
        Fluent convenience to set presentation options.

        Parameters
        ----------
        decimals : int | dict[str, int] | None
            Decimal places for numeric columns.
        print_width : int | None
            Print width in characters.
        use_labels : bool | None
            Whether to display labels instead of codes.
        layout : {"auto", "horizontal", "vertical"} | None
            Table layout mode.

        Returns
        -------
        Estimate
            Self for method chaining.
        """
        if decimals is not None:
            self._set_decimals(decimals)
        if print_width is not None:
            self._print_width = checked_print_width(print_width, where="Estimate.style")
        if use_labels is not None:
            self._use_labels = use_labels
        if layout is not None:
            self._set_layout(layout)
        return self

    @experimental
    def plot(
        self,
        *,
        level: Any = None,
        rows: str | None = None,
        facet: str | None = None,
        group: str | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | Sequence[Axes] | np.ndarray | None = None,
    ) -> Axes | np.ndarray:
        """
        Draw the estimates as dots with their confidence intervals as lines.

        Needs matplotlib: ``pip install "svy[viz]"``. ``svy.viz.estimates()``
        draws several results, or a frame, the same way.

        Parameters
        ----------
        level : Any
            One category of a proportion to draw, by code or label. None draws
            every category.
        rows, facet, group : str | None
            The variable down the axis, across panels, and by color. By
            default the first domain is the rows, and the categories or the
            second domain are the colors.
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | sequence of Axes | None
            Where to draw: one ``Axes`` per panel. None makes a new figure.

        Returns
        -------
        Axes | np.ndarray
            The ``Axes``, or an array of them, one per panel, with ``facet``.
        """
        from svy.viz._estimates import draw_estimates

        return draw_estimates(
            self,
            level=level,
            rows=rows,
            facet=facet,
            group=group,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="Estimate.plot",
        )

    @experimental
    def reliability(
        self,
        *,
        caution: float | None = None,
        suppress: float | None = None,
        facet: str | None = None,
        group: str | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | Sequence[Axes] | np.ndarray | None = None,
    ) -> Axes | np.ndarray:
        """
        Draw each estimate's coefficient of variation (CV) against its size.

        ``svy.viz.reliability()`` draws several results, or a frame, the same
        way. Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        caution, suppress : float | None
            Your publication rule: the CV, as a fraction, above which an
            estimate needs a caution, and above which it is not published.
            svy sets none.
        facet, group : str | None
            The variable across panels, and by color.
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | sequence of Axes | None
            Where to draw: one ``Axes`` per panel. None makes a new figure.

        Returns
        -------
        Axes | np.ndarray
            The ``Axes``, or an array of them, one per panel, with ``facet``.
        """
        from svy.viz._reliability import draw_reliability

        return draw_reliability(
            self,
            caution=caution,
            suppress=suppress,
            facet=facet,
            group=group,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="Estimate.reliability",
        )

    @experimental
    def likert(
        self,
        *,
        neutral: str | float | None = "auto",
        rows: str | None = None,
        facet: str | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | Sequence[Axes] | np.ndarray | None = None,
    ) -> Axes | np.ndarray:
        """
        Draw the proportions of a question as stacked bars around its center.

        ``svy.viz.likert()`` draws several questions of one scale, or a frame,
        the same way. Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        neutral : str | float | None
            The code or label of the category the bars are centered on. By
            default the middle one of an odd number; an even number is split
            in half. None says that no category is neutral.
        rows, facet : str | None
            The domain down the axis, and across panels.
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | sequence of Axes | None
            Where to draw: one ``Axes`` per panel. None makes a new figure.

        Returns
        -------
        Axes | np.ndarray
            The ``Axes``, or an array of them, one per panel, with ``facet``.
        """
        from svy.viz._likert import draw_likert

        return draw_likert(
            self,
            neutral=neutral,
            rows=rows,
            facet=facet,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="Estimate.likert",
        )

    @experimental
    def trend(
        self,
        across: str | None = None,
        *,
        level: Any = None,
        facet: str | None = None,
        group: str | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | Sequence[Axes] | np.ndarray | None = None,
    ) -> Axes | np.ndarray:
        """
        Draw estimates by wave or year as a line, with their intervals as a band.

        ``svy.viz.trend()`` draws several results, or a frame, the same way.
        Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        across : str | None
            The variable the line runs across, by default the first domain.
            Numbers and dates keep their distances; other levels are evenly
            spaced, in the order of the estimates.
        level : Any
            One category of a proportion to draw, by code or label. None draws
            every category.
        facet, group : str | None
            The variable across panels, and by color.
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | sequence of Axes | None
            Where to draw: one ``Axes`` per panel. None makes a new figure.

        Returns
        -------
        Axes | np.ndarray
            The ``Axes``, or an array of them, one per panel, with ``facet``.
        """
        from svy.viz._estimates import draw_trend

        return draw_trend(
            self,
            across=across,
            level=level,
            facet=facet,
            group=group,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="Estimate.trend",
        )

    @staticmethod
    def _plot_all(members: Sequence[Estimate], **options: Any) -> Axes | np.ndarray:
        from svy.viz._estimates import draw_estimates

        return draw_estimates(members, where="ResultList.plot", **options)

    def _add_findings(self, found: Sequence[SvyWarning]) -> Self:
        self.findings = list(merge_findings(self.findings, found))
        return self

    @staticmethod
    def _stack_frame(
        members: Sequence[Estimate], *, use_labels: bool | None = None
    ) -> pl.DataFrame:
        frames = [m.to_polars(use_labels=use_labels) for m in members if m.estimates]
        return stack_estimate_frames(frames)

    @staticmethod
    def _stack_view(members: Sequence[Estimate]) -> _EstimateStack:
        return _EstimateStack(members)


class _EstimateStack:
    """Estimates printed as one table, with a column for whatever differs between them."""

    __slots__ = ("_items",)

    def __init__(self, items: Sequence[Estimate]) -> None:
        self._items = items

    def _members(self) -> list[Estimate]:
        return [e for e in self._items if e.estimates]

    def _combined(self, *, use_labels: bool | None = None) -> pl.DataFrame:
        """The printable frame, with ``y`` and ``x`` columns added when they differ.

        ``p`` already arrives as a column on quantile members, so only the
        variables need re-attaching: one shared by every member stays out of
        the table (it is in the header), while one that varies needs a column
        to keep the rows readable.
        """
        members = self._members()
        if not members:
            return pl.DataFrame()

        ys = [m.estimates[0].y for m in members]
        xs = [m.estimates[0].x for m in members]
        show_y = len(set(ys)) > 1
        show_x = len(set(xs)) > 1

        # Each proportion names its level column after its own variable, so a
        # diagonal concat of several would union them into one sparse column
        # per variable -- a staircase of blanks that also squeezes the numbers
        # into ellipses. Stacking needs them under one shared name instead.
        level_cols = {}
        if show_y:
            for m in members:
                col = m._y_level_column(use_labels=use_labels)
                if col:
                    level_cols[id(m)] = col
        level_name = ""
        if level_cols:
            taken = {
                c for m in members for c in m._to_polars_printable(use_labels=use_labels).columns
            }
            taken -= set(level_cols.values())
            level_name = next(n for n in ("level", "y_level", "category") if n not in taken)

        frames = []
        for m, y, x in zip(members, ys, xs):
            f = m._to_polars_printable(use_labels=use_labels)
            if f.is_empty():
                continue
            own = level_cols.get(id(m))
            if own and own in f.columns:
                f = f.rename({own: level_name})
            lead = []
            if show_y and "y" not in f.columns:
                lead.append(pl.lit(m._get_var_label(y, use_labels=use_labels)).alias("y"))
            if show_x and "x" not in f.columns:
                x_shown = None if x is None else m._get_var_label(x, use_labels=use_labels)
                lead.append(pl.lit(x_shown, dtype=pl.String).alias("x"))
            if lead:
                f = f.select(*lead, pl.all())
            frames.append(f)

        if not frames:
            return pl.DataFrame()
        return pl.concat(frames, how="diagonal_relaxed")

    def _title(self) -> str:
        members = self._members()
        if not members:
            return "Estimates"
        params = {m.param.name for m in members}
        methods = {m.variance.upper() for m in members}
        param = params.pop() if len(params) == 1 else "MIXED"
        method = methods.pop() if len(methods) == 1 else "MIXED"
        imputations = {m._pooled.n_imputations for m in members if m._pooled is not None}
        if len(imputations) == 1:
            method += f", imputations={imputations.pop()}"
        quantile_rules = {
            m.quantile_rule.value.lower()
            for m in members
            if m.param in _QUANTILE_PARAMS and m.quantile_rule is not None
        }
        if quantile_rules:
            method += (
                f", quantile_rule={quantile_rules.pop() if len(quantile_rules) == 1 else 'mixed'}"
            )
        return f"Estimate: [bold]{param}[/bold] ({method})"

    def _header_lines(self) -> list[tuple[str, str]]:
        """What every member shares, which ``_combined`` keeps out of the table."""
        members = self._members()
        if not members:
            return []
        first = members[0]
        ys = {m.estimates[0].y for m in members}
        xs = {m.estimates[0].x for m in members}
        estimand = None
        if len(ys) == 1 and len(xs) == 1:
            own = {m._estimand_line() for m in members}
            estimand = own.pop() if len(own) == 1 else ("y", first._get_var_label(ys.pop()))
        elif len(ys) == 1:
            estimand = ("y", first._get_var_label(ys.pop()))
        elif len(xs) == 1 and None not in xs:
            estimand = ("x", first._get_var_label(xs.pop()))

        lines = [estimand] if estimand is not None else []
        wheres = {m.where for m in members if m.where}
        if len(wheres) == 1:
            lines.append(("where", wheres.pop()))
        return lines

    def __plain_str__(self) -> str:
        """Plain-text fallback used when rich is not installed."""
        members = self._members()
        if not members:
            return "Estimates — <no estimates>"

        df = self._combined()
        if df.is_empty():
            return "Estimates — <no estimates>"

        # Strip the rich markup the panel title carries.
        title = self._title().replace("[bold]", "").replace("[/bold]", "")
        lines = [title, *_header_plain(self._header_lines()), ""]
        shown = _display_columns(df)
        headers = [f"{c} (%)" if c == "cv" else c for c in shown]
        fmt = members[0]._format_val
        rows = [[fmt(c, row[c]) for c in shown] for row in df.iter_rows(named=True)]
        lines.append(render_plain_table(headers, rows))
        lines.extend(finding_notes(f for m in members for f in m.findings))
        return "\n".join(lines)

    def __rich_console__(self, console, options):
        from rich import box
        from rich.table import Table
        from rich.text import Text

        members = self._members()
        df = self._combined() if members else pl.DataFrame()
        if df.is_empty():
            yield Text("<no estimates>", style="italic dim")
            return

        table = Table(
            show_header=True,
            header_style="bold",
            box=box.SIMPLE_HEAVY,
            show_edge=True,
            show_lines=False,
            pad_edge=False,
            expand=False,
        )

        shown = _display_columns(df)
        for col in shown:
            justify = "right" if col in _DECIMAL_KEYS else "left"
            overflow = "fold" if justify == "right" else "ellipsis"
            table.add_column(
                f"{col} (%)" if col == "cv" else col, justify=justify, overflow=overflow
            )

        fmt = members[0]._format_val
        for row in df.iter_rows(named=True):
            table.add_row(*[fmt(col, row[col]) for col in shown])

        content = _header_rich(self._header_lines())
        content.append(table)
        notes = finding_notes(f for m in members for f in m.findings)
        content.extend(Text(n, style="dim") for n in notes)

        yield make_panel(content, title=self._title(), obj=self, kind="estimate")
