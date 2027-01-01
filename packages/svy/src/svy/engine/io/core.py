# svy/engine/io/core.py
from __future__ import annotations

import math

from datetime import date, datetime
from typing import Any, Dict

import polars as pl

from svy.core.enumerations import MeasurementType, MetadataSource
from svy.core.types import Category
from svy.metadata import MetadataStore, UserMissing, VariableMeta


# ---- hard-require your ReadStat port (no fallbacks) ----
try:
    import svy_io as sio  # your C/Rust-backed ReadStat port
except Exception as e:  # pragma: no cover
    raise ImportError("svy.engine.io requires 'svy-io' (pip install svy-io).") from e

# --------------------- shared helpers --------------------- #


def _py_scalar(x: Any) -> Any:
    """Normalize numpy/arrow scalars to plain Python primitives."""
    try:
        import numpy as np  # lazy

        if isinstance(x, np.generic):
            return x.item()
    except Exception:
        pass
    if hasattr(x, "as_py"):
        try:
            return x.as_py()
        except Exception:
            pass
    return x


def _object_dtype(values: list[Any]) -> pl.DataType | type[pl.DataType] | None:
    """Dtype for an Object column whose TaggedNA are now None; None leaves the column as it is."""
    kinds = {type(v) for v in values if v is not None}
    if kinds <= {int, float}:
        return pl.Float64
    if kinds == {date}:
        return pl.Date
    if kinds == {datetime}:
        return pl.Datetime("us")
    return None


def _missing_as_null(df: pl.DataFrame) -> pl.DataFrame:
    """
    svy has no model of missing values, so every kind of missing becomes a null:
    Stata's .a-.z arrive as TaggedNA objects, SAS's .A-.Z as NaN. None of the
    three formats stores a NaN that means anything else.
    """
    fixed = []
    for name, dtype in df.schema.items():
        if dtype.is_float():
            fixed.append(pl.col(name).fill_nan(None))
        elif dtype == pl.Object:
            values = [None if isinstance(v, sio.TaggedNA) else v for v in df[name].to_list()]
            if (target := _object_dtype(values)) is not None:
                fixed.append(pl.Series(name, values, dtype=target, strict=False))
    return df.with_columns(fixed) if fixed else df


def to_polars(df_like: Any) -> pl.DataFrame:
    """Best-effort conversion to Polars without adding hard deps."""
    if isinstance(df_like, pl.DataFrame):
        return _missing_as_null(df_like)
    # Try Arrow first (common interop path), then pandas/iterables
    try:
        import pyarrow as pa

        if isinstance(df_like, pa.Table):
            return pl.from_arrow(df_like)  # type: ignore[return-value]
    except Exception:
        pass
    try:
        return pl.from_dataframe(df_like)  # handles pandas/arrow table
    except Exception:
        try:
            return pl.DataFrame(df_like)
        except Exception as e:
            raise TypeError("svy-io returned an unsupported table type.") from e


def to_writer_table(df: pl.DataFrame) -> Any:
    """
    Produce a table type that svy-io's writers accept.
    Prefer Polars; fall back to Arrow; then Pandas.
    """
    # Many svy-io backends accept Polars directly
    try:
        _ = df.schema  # cheap sanity
        return df
    except Exception:
        pass
    try:
        return df.to_arrow()
    except Exception:
        pass
    return df.to_pandas()


def _canonical_code(x: Any) -> str:
    """
    Render a value-label code and a data value into one comparable form.

    Codes arrive from svy-io as strings ("1"), while the column that carries
    them is usually Float64 (1.0), so the two never compare equal as-is. Whole
    floats collapse to their integer spelling; everything else falls back to
    str().
    """
    x = _py_scalar(x)
    if isinstance(x, bool):
        return str(int(x))
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):  # NaN / +-Inf
            return str(x)
        if x.is_integer():
            return str(int(x))
        return str(x)
    if isinstance(x, int):
        return str(x)
    if isinstance(x, str):
        # A string code may itself be a numeric spelling ("1.0" vs "1").
        try:
            return _canonical_code(float(x))
        except ValueError:
            return x
    return str(x)


def _labels_cover_all_observed(series: pl.Series, codes: set[str]) -> bool:
    """
    True when every observed non-null value in `series` carries a label.

    This is what separates a real categorical from a continuous variable that
    merely labels a few sentinel codes. A survey's "how many TVs?" labels only
    `0 = none` and `4 = 4 or more` out of {0,1,2,3,4}, so it fails here and
    stays continuous; a 4-category nominal labels all four and passes.
    """
    if not codes:
        return False
    try:
        observed = series.drop_nulls().unique().to_list()
    except Exception:
        return False
    if not observed:
        # Nothing observed (all-null column): no evidence either way, and
        # calling it categorical on an empty column would be a guess.
        return False
    return all(_canonical_code(v) in codes for v in observed)


def _resolve_mtype(
    measure: str | None,
    value_labels: dict[Category, str],
    series: pl.Series,
) -> MeasurementType | None:
    """
    Decide the measurement type a file implies, or None to keep what the
    dtype-based inference already chose.

    `measure` is authoritative only when it positively says nominal or ordinal.
    SPSS defaults every numeric variable to "scale" and Stata carries no such
    attribute at all, so those cases fall through to the label-coverage rule.
    """
    if measure == "ordinal":
        return MeasurementType.ORDINAL
    if measure == "nominal":
        return MeasurementType.NOMINAL

    if not value_labels:
        return None

    codes = {_canonical_code(c) for c in value_labels}
    if _labels_cover_all_observed(series, codes):
        return MeasurementType.NOMINAL
    return None


_NONE_OBSERVED = pl.Series(dtype=pl.Null)


def _distinct_values(df: pl.DataFrame, cols: list[str]) -> dict[str, pl.Series]:
    """Each column's distinct non-null values, in one pass polars runs across columns."""
    # polars cannot take distinct Object values; those columns count as unlabelled.
    schema = df.schema
    cols = [c for c in cols if schema[c] != pl.Object]
    if not cols:
        return {}
    out = df.select(pl.col(c).drop_nulls().unique().implode() for c in cols)
    return {s.name: s[0] for s in out.get_columns()}


def _mtype_for(
    var: str,
    measure: str | None,
    values: dict[Category, str],
    present: set[str],
    distinct: dict[str, pl.Series],
    store: MetadataStore,
) -> MeasurementType | None:
    """
    Measurement type to apply to `var` on import, or None to leave it alone.

    A type the user set by hand outranks anything the file claims, so those are
    left untouched.
    """
    if var not in present:
        return None
    existing = store.get(var)
    if existing is not None and existing.source == MetadataSource.USER:
        return None
    return _resolve_mtype(measure, values, distinct.get(var, _NONE_OBSERVED))


def _svyio_entries(meta: Dict[str, Any]) -> list[tuple[str, str | None, dict, str | None]]:
    """(name, label, value labels, measure) per variable, from either svy-io layout."""
    variables = meta.get("variables")
    if isinstance(variables, dict) and variables:
        return [
            (var, v.get("label") or None, v.get("values") or {}, v.get("measure"))
            for var, v in variables.items()
        ]
    sets = {vl.get("set_name"): (vl.get("mapping") or {}) for vl in meta.get("value_labels") or []}
    return [
        (v["name"], v.get("label") or None, sets.get(v.get("label_set")) or {}, v.get("measure"))
        for v in meta.get("vars") or []
        if v.get("name")
    ]


def _declared(spec: Dict[str, Any]) -> UserMissing:
    limits = spec["na_range"]
    if limits:
        # svy-io gives the open end of a range, as in SPSS's LO THRU 0, as None.
        low, high = limits
        limits = (-math.inf if low is None else low, math.inf if high is None else high)
    return UserMissing(na_values=tuple(spec["na_values"]), na_range=limits or None)


def import_labels_from_svyio_meta(
    store: MetadataStore,
    meta: Dict[str, Any],
    df: pl.DataFrame,
) -> None:
    """
    Import labels and declared missing codes from svy-io metadata into a MetadataStore.

    Accepts either:
      A) {"variables": {
             "<var>": {"label": "...", "values": {code: "label", ...}}
         }}
      B) {"vars": [{"name":..., "label":..., "label_set":...}],
          "value_labels": [{"set_name":..., "mapping": {...}}, ...]}

    Parameters
    ----------
    store : MetadataStore
        The metadata store to populate.
    meta : dict
        The metadata dict from svy-io.
    df : pl.DataFrame
        The frame the metadata describes. Required: the measurement type is
        resolved partly from how well the value labels cover the observed
        values, which cannot be judged without the data.
    """
    entries = _svyio_entries(meta)
    present = set(df.columns)
    labelled = {var: None for var, _, values, _ in entries if values and var in present}
    distinct = _distinct_values(df, list(labelled))
    declared = {spec["col"]: _declared(spec) for spec in meta.get("user_missing") or []}
    for var, var_label, values, measure in entries:
        mtype = _mtype_for(var, measure, values, present, distinct, store)
        existing = store.get(var)
        if existing is not None:
            store.set(
                var,
                existing._clone(
                    label=var_label if var_label else existing.label,
                    value_labels=dict(values) if values else existing.value_labels,
                    scheme_ref=None if values else existing.scheme_ref,
                    mtype=mtype if mtype is not None else existing.mtype,
                    source=MetadataSource.IMPORTED,
                    user_missing=declared.get(var, existing.user_missing),
                ),
            )
        else:
            store.set(
                var,
                VariableMeta(
                    name=var,
                    label=var_label,
                    value_labels=dict(values) if values else None,
                    **({"mtype": mtype} if mtype is not None else {}),
                    source=MetadataSource.IMPORTED,
                    user_missing=declared.get(var),
                ),
            )


def build_metadata_for_export(
    df: pl.DataFrame,
    store: MetadataStore,
) -> Dict[str, Any]:
    """
    Produce {"var_labels": {...}, "value_labels": {...}} for svy-io writers.

    - var_labels: {var: "Variable label"}
    - value_labels: {var: {code: "text", ...}}

    Parameters
    ----------
    df : pl.DataFrame
        The DataFrame being written.
    store : MetadataStore
        The metadata store.

    Returns
    -------
    dict
        Metadata dict suitable for svy-io writers.
    """
    var_labels: Dict[str, str] = {}
    value_labels: Dict[str, dict] = {}

    for var in df.columns:
        meta = store.get(var)
        if meta is None:
            continue

        if meta.label:
            var_labels[var] = str(meta.label)

        # Get value labels (direct or resolved from scheme)
        resolved = store._resolve(var)
        if resolved.has_value_labels:
            # ensure codes are JSON-serializable primitives; texts are str
            value_labels[var] = {
                _py_scalar(k): ("" if v is None else str(v)) for k, v in resolved.labels.items()
            }

    return {"var_labels": var_labels, "value_labels": value_labels}


__all__ = [
    "sio",
    "to_polars",
    "to_writer_table",
    "import_labels_from_svyio_meta",
    "build_metadata_for_export",
]
