# src/svy/core/_compare.py
"""The comparison behind ``Sample.compare()``: design, metadata, then data."""

from __future__ import annotations

import math
import numbers

from typing import TYPE_CHECKING, Any, Mapping, Sequence, cast

import polars as pl

from svy.core import design_parts as _dp
from svy.core._check import _as_cols, _check_limit, check_key, check_weights, key_values
from svy.core.compare import (
    ColumnsCompare,
    DataCompare,
    DesignCompare,
    DesignCounts,
    DesignDiff,
    MetaCompare,
    MetaDiff,
    RowsCompare,
    SampleCompare,
    ValuesCompare,
    VarCompare,
)
from svy.core.enumerations import MeasurementType, MetadataSource
from svy.core.panel import case_id_cols
from svy.errors import Code, DataError
from svy.metadata import VariableMeta
from svy.wrangling.join import _align_key, _as


if TYPE_CHECKING:
    from svy.core.sample import Sample

__all__ = ["compare_samples"]

_WHERE = "Sample.compare"
_ROW_BASE = "__svy_compare_row_base"
_ROW_OTHER = "__svy_compare_row_other"


def compare_samples(
    base: Sample,
    other: Any,
    *,
    on: Any,
    cols: Any,
    abs_tol: Any,
    rel_tol: Any,
    limit: Any,
) -> SampleCompare:
    from svy.core.sample import Sample

    if not isinstance(other, Sample):
        raise DataError.invalid_type(
            where=_WHERE,
            param="other",
            got=other,
            expected="a svy.Sample",
            hint="Compare several samples one by one: [base.compare(s) for s in others].",
        )
    abs_tol = _tolerance(abs_tol, "abs_tol")
    rel_tol = _tolerance(rel_tol, "rel_tol")
    limit = _check_limit(limit, where=_WHERE)
    left, right = cast(pl.DataFrame, base.data), cast(pl.DataFrame, other.data)
    key = _key_columns(base, other, left, right, on)
    chosen = None if cols is None else _as_cols(cols, param="cols", where=_WHERE)
    if chosen is not None:
        missing = [c for c in chosen if c not in left.columns and c not in right.columns]
        if missing:
            raise DataError.missing_columns(
                where=_WHERE,
                param="cols",
                missing=missing,
                available=list(dict.fromkeys([*left.columns, *right.columns])),
            )
        # A changed weight is a difference whatever the variables asked about.
        needed = {
            *chosen,
            *(key or ()),
            *base.design.columns(left.columns),
            *other.design.columns(right.columns),
        }
        left = left.select(c for c in left.columns if c in needed)
        right = right.select(c for c in right.columns if c in needed)

    return SampleCompare(
        design=_compare_designs(base, other),
        meta=_compare_meta(base, other, chosen, limit),
        data=_compare_data(base, other, left, right, key, abs_tol, rel_tol, limit),
        cols=chosen,
    )


def _tolerance(value: Any, param: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise DataError.invalid_type(
            where=_WHERE, param=param, got=value, expected="a non-negative number"
        )
    if not (math.isfinite(value) and value >= 0):
        raise DataError.invalid_range(
            where=_WHERE,
            param=param,
            got=value,
            detail=f"{param} must be finite and not negative.",
        )
    return float(value)


# ── Design and metadata ──────────────────────────────────────────────────────


def _compare_designs(base: Sample, other: Sample) -> DesignCompare:
    left, right = base.design, other.design
    names = [*left._fields(), *(p.name for p in _dp.registered())]
    return DesignCompare(
        differs=[
            DesignDiff(field=f, base=getattr(left, f), other=getattr(right, f))
            for f in names
            if getattr(left, f) != getattr(right, f)
        ],
        base=_counts(base),
        other=_counts(other),
    )


def _counts(sample: Sample) -> DesignCounts:
    design = sample.design
    weights = None if design.wgt is None else check_weights(sample.data, design.wgt)
    return DesignCounts(
        n_strata=sample.n_strata,
        n_psus=None if design.variance_psu is None else sample.n_psus,
        n_singletons=None if design.stratum is None else sample.n_singletons,
        wgt_sum=None if weights is None else weights.sum,
        wgt_deff=None if weights is None else weights.deff,
    )


def _compare_meta(
    base: Sample, other: Sample, cols: Sequence[str] | None, limit: int
) -> MetaCompare:
    left, right = base.meta, other.meta
    shared = [v for v in left if v in right and (cols is None or v in cols)]
    # ``source`` is how the metadata got here, not what they say.
    skipped = ("name", "value_labels", "source")
    fields = [f for f in VariableMeta.__struct_fields__ if f not in skipped]
    differs: list[MetaDiff] = []
    for var in shared:
        lm, rm = left._vars[var], right._vars[var]
        differs += [
            MetaDiff(var=var, field=f, kind="changed", base=getattr(lm, f), other=getattr(rm, f))
            for f in fields
            if _field_differs(f, lm, rm)
            and not (
                _read_from_data(f, lm, cast(pl.DataFrame, base.data)[var])
                and _read_from_data(f, rm, cast(pl.DataFrame, other.data)[var])
            )
        ]
        differs += _label_diffs(var, left._resolve(var).labels, right._resolve(var).labels)

    concepts = None
    if cols is not None:
        refs = [m.scheme_ref for s in (left, right) for v in cols if (m := s.get(v)) is not None]
        concepts = {r.concept for r in refs if r is not None}
    return MetaCompare(
        differs=[
            *differs,
            *_imputation_diffs(base, other, cols),
            *_catalog_diffs(left.catalog, right.catalog, concepts),
        ],
        limit=limit,
    )


def _imputation_diffs(base: Sample, other: Sample, cols: Sequence[str] | None) -> list[MetaDiff]:
    left, right = ({r.y: r._described() for r in s._imputation} for s in (base, other))
    return [
        MetaDiff(
            var=y,
            field="imputation",
            kind="imputation_changed"
            if y in left and y in right
            else "imputation_only_base"
            if y in left
            else "imputation_only_other",
            base=left.get(y),
            other=right.get(y),
        )
        for y in dict.fromkeys([*left, *right])
        if left.get(y) != right.get(y) and (cols is None or y in cols)
    ]


def _read_from_data(field: str, meta: VariableMeta, values: pl.Series) -> bool:
    """Whether svy filled the field from the variable's values, which the data part compares."""
    categories, dtype = meta.categories, values.dtype
    if field == "mtype":
        # A text variable is nominal when it has few enough values to list.
        listed = MeasurementType.STRING if categories is None else MeasurementType.NOMINAL
        return dtype == pl.String and meta.mtype == listed
    if field != "categories" or meta.is_ordered:
        return False
    if categories is None:
        return True
    if dtype.is_numeric() or dtype.is_temporal() or dtype in (pl.Boolean, pl.Object):
        return False
    # A label marks all the metadata as the user's, so the source alone cannot tell.
    return meta.source is MetadataSource.INFERRED or (
        set(map(repr, categories)) == set(map(repr, values.drop_nulls().unique().to_list()))
    )


def _field_differs(field: str, base: VariableMeta, other: VariableMeta) -> bool:
    b, o = getattr(base, field), getattr(other, field)
    if b == o:
        return False
    if field == "categories" and b and o and not (base.is_ordered or other.is_ordered):
        # Inferred in the order the rows hold them, which means nothing here. By
        # repr: the categories of a list column do not hash.
        return set(map(repr, b)) != set(map(repr, o))
    return True


def _label_diffs(var: str, base: Mapping, other: Mapping) -> list[MetaDiff]:
    changed = [c for c in base if c in other and base[c] != other[c]]
    found = (
        ("codes_only_base", {c: t for c, t in base.items() if c not in other}, None),
        ("codes_only_other", None, {c: t for c, t in other.items() if c not in base}),
        ("codes_relabelled", {c: base[c] for c in changed}, {c: other[c] for c in changed}),
    )
    return [
        MetaDiff(var=var, field="value_labels", kind=kind, base=b, other=o)
        for kind, b, o in found
        if b or o
    ]


def _catalog_diffs(base: Any, other: Any, concepts: set[str] | None) -> list[MetaDiff]:
    def schemes(catalog: Any) -> dict[str, Any]:
        found = [] if catalog is None else catalog.list()
        return {s.concept: s for s in found if concepts is None or s.concept in concepts}

    left, right = schemes(base), schemes(other)
    out = []
    for concept in dict.fromkeys([*left, *right]):
        b, o = left.get(concept), right.get(concept)
        if b == o:
            continue
        kind = "scheme_only_other" if b is None else "scheme_only_base"
        if b is not None and o is not None:
            kind = "scheme_changed"
        out.append(MetaDiff(var=None, field="catalog", kind=kind, base=b, other=o))
    return out


# ── Rows ─────────────────────────────────────────────────────────────────────


def _key_columns(
    base: Sample, other: Sample, left: pl.DataFrame, right: pl.DataFrame, on: Any
) -> list[str] | None:
    """The columns that pair the rows; None pairs them by position."""
    if on is not None:
        key = _as_cols(on, param="on", where=_WHERE)
        for frame, side in ((left, "this sample"), (right, "the other sample")):
            missing = [c for c in key if c not in frame.columns]
            if missing:
                raise DataError.missing_columns(
                    where=_WHERE,
                    param="on",
                    missing=missing,
                    available=frame.columns,
                    hint=f"Not in {side}. The key must have the same name in both samples.",
                )
        return key

    def declared(sample: Sample) -> list[str] | None:
        design = sample.design
        if design.case_id is None:
            return None
        return [*case_id_cols(design.case_id), *([design.wave] if design.wave else [])]

    ours, theirs = declared(base), declared(other)
    if set(ours or ()) != set(theirs or ()):
        raise DataError.ValueError(
            title="Samples declare different case ids",
            detail=(
                f"This sample's design identifies rows by {ours or 'no case id'}, "
                f"the other's by {theirs or 'no case id'}."
            ),
            code=Code.COMPARE_KEY_MISMATCH,
            where=_WHERE,
            param="on",
            hint="Name the columns that identify a row in both samples, e.g. on='id'.",
        )
    return ours


def _aligned_keys(
    left: pl.DataFrame, right: pl.DataFrame, key: list[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The key columns of each frame, on types that join."""
    types = {c: _align_key(left[c], right[c], where=_WHERE) for c in key}

    def cast(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.select(
            pl.col(c) if t is None else _as(pl.col(c), t).alias(c) for c, t in types.items()
        )

    return cast(left), cast(right)


def _match(
    left: pl.DataFrame, right: pl.DataFrame, key: list[str] | None, limit: int
) -> tuple[RowsCompare, pl.Series, pl.Series]:
    """How the rows pair, and the positions of the pairs in each frame."""
    if key is None:
        n = min(left.height, right.height)
        rows = pl.int_range(n, dtype=pl.UInt32, eager=True)
        report = RowsCompare(
            key=None,
            n_base=left.height,
            n_other=right.height,
            n_matched=n,
            n_only_base=left.height - n,
            n_only_other=right.height - n,
            n_null_key_base=0,
            n_null_key_other=0,
            examples_only_base=list(range(n, min(left.height, n + limit))),
            examples_only_other=list(range(n, min(right.height, n + limit))),
        )
        return report, rows, rows

    lk, rk = _aligned_keys(left, right, key)
    for frame, side in ((lk, "this sample"), (rk, "the other sample")):
        check = check_key(frame, key, limit=limit)
        if check.n_duplicated:
            raise DataError.ValueError(
                title="Comparison key is not unique",
                detail=(
                    f"{check.n_duplicated:,} values of {key} are held by several rows of "
                    f"{side} ({check.n_rows_duplicated:,} rows)"
                    + (f", e.g. {check.examples[:3]}." if check.examples else ".")
                ),
                code=Code.COMPARE_KEY_NOT_UNIQUE,
                where=_WHERE,
                param="on",
                got=key,
                hint="Add the columns that make a row unique, e.g. on=['household', 'person'].",
            )

    lk, rk = lk.with_row_index(_ROW_BASE), rk.with_row_index(_ROW_OTHER)
    pairs = lk.join(rk, on=key, how="inner", maintain_order="left")
    has_key = ~pl.any_horizontal(pl.col(c).is_null() for c in key)
    only_left = lk.filter(has_key).join(rk, on=key, how="anti", maintain_order="left")
    only_right = rk.filter(has_key).join(lk, on=key, how="anti", maintain_order="left")
    n = pairs.height
    report = RowsCompare(
        key=key,
        n_base=left.height,
        n_other=right.height,
        n_matched=n,
        n_only_base=only_left.height,
        n_only_other=only_right.height,
        n_null_key_base=left.height - n - only_left.height,
        n_null_key_other=right.height - n - only_right.height,
        examples_only_base=key_values(only_left.head(limit), key),
        examples_only_other=key_values(only_right.head(limit), key),
    )
    return report, pairs[_ROW_BASE], pairs[_ROW_OTHER]


# ── Values ───────────────────────────────────────────────────────────────────


def _is_text(dtype: pl.DataType) -> bool:
    return dtype == pl.String or isinstance(dtype, (pl.Categorical, pl.Enum))


def _comparable(base: pl.DataType, other: pl.DataType) -> bool:
    if base == pl.Object or other == pl.Object:
        return False
    if base == other or pl.Null in (base, other):
        return True
    if isinstance(base, pl.Datetime) and isinstance(other, pl.Datetime):
        return base.time_zone == other.time_zone
    return (
        (base.is_numeric() and other.is_numeric())
        or (_is_text(base) and _is_text(other))
        or (isinstance(base, pl.Duration) and isinstance(other, pl.Duration))
    )


def _on_one_type(base: pl.Series, other: pl.Series) -> tuple[pl.Series, pl.Series]:
    if _is_text(base.dtype) and _is_text(other.dtype):
        # Categorical codes are physical; only the strings mean the same in both.
        return base.cast(pl.String), other.cast(pl.String)
    if base.dtype == other.dtype:
        return base, other
    if base.dtype == pl.Null:
        return base.cast(other.dtype), other
    if other.dtype == pl.Null:
        return base, other.cast(base.dtype)
    if base.dtype.is_integer() and other.dtype.is_integer():
        return base.cast(pl.Int128), other.cast(pl.Int128)
    if base.dtype.is_numeric():
        return base.cast(pl.Float64), other.cast(pl.Float64)
    return base, other


def _signed_gap(base: pl.Series, other: pl.Series) -> pl.Series:
    """``other - base``; exact for integers, where Float64 loses large ids' digits."""
    if base.dtype.is_integer() and other.dtype.is_integer():
        return other.cast(pl.Int128) - base.cast(pl.Int128)
    return other.cast(pl.Float64) - base.cast(pl.Float64)


def _compare_values(
    base: pl.Series, other: pl.Series, abs_tol: float, rel_tol: float
) -> tuple[pl.Series, float | None, float | None]:
    """Positions that differ and the largest absolute and relative differences."""
    rows = base.ne_missing(other).arg_true()
    if not base.dtype.is_numeric():
        return rows, None, None
    b, o = base.gather(rows), other.gather(rows)
    sizes = pl.DataFrame({"gap": _signed_gap(b, o), "b": b, "o": o}).select(
        gap=pl.col("gap").cast(pl.Float64).abs(),
        scale=pl.max_horizontal(pl.col("b", "o").cast(pl.Float64).abs()),
    )
    gap, scale = pl.col("gap"), pl.col("scale")
    out = sizes.select(
        gap=gap.fill_nan(None),
        # inf / inf is NaN, and an infinite difference is within no tolerance.
        rel=pl.when(gap.is_infinite()).then(gap).otherwise(gap / scale).fill_nan(None),
        within=gap.is_finite() & ((gap <= abs_tol) | (gap <= rel_tol * scale)),
    )
    max_abs = cast("float | None", out["gap"].max())
    max_rel = cast("float | None", out["rel"].max())
    if max_abs is None and (base == other).any():
        max_abs = max_rel = 0.0
    return rows.filter(~out["within"].fill_null(False)), max_abs, max_rel


def _representation(
    base: pl.Series, other: pl.Series, base_labels: Mapping, other_labels: Mapping
) -> tuple[str, str] | None:
    """Which side holds codes and which labels, when one variable is stored both ways."""
    if not base_labels or dict(base_labels) != dict(other_labels):
        return None
    labels = set(base_labels.values())
    # A value readable as a code and as a label gives no single translation.
    if any(_code_text(c) in labels for c in base_labels):
        return None

    def within(values: pl.Series, allowed: Any) -> bool:
        present = values.drop_nulls()
        if present.is_empty() or present.n_unique() > len(allowed):
            return False
        return all(v in allowed for v in present.unique().to_list())

    for coded, labelled, found in (
        (base, other, ("codes", "labels")),
        (other, base, ("labels", "codes")),
    ):
        if _is_text(labelled.dtype) and within(coded, base_labels) and within(labelled, labels):
            return found
    return None


def _code_text(code: Any) -> str:
    if isinstance(code, float) and code.is_integer():
        return str(int(code))
    return str(code)


def _translate(values: pl.Series, labels: Mapping) -> pl.Series:
    codes = values.drop_nulls().unique().to_list()
    return values.replace_strict(
        codes, [labels[c] for c in codes], default=None, return_dtype=pl.String
    )


class _Pairs:
    """The matched rows of both frames and where each variable differs.

    Holds positions, not values: frames are immutable, so ``mismatches`` reads
    the values the comparison saw without copying them.
    """

    __slots__ = ("left", "right", "key", "rows_left", "rows_right", "differing", "translation")

    def __init__(
        self,
        left: pl.DataFrame,
        right: pl.DataFrame,
        key: list[str] | None,
        rows_left: pl.Series,
        rows_right: pl.Series,
    ) -> None:
        self.left, self.right, self.key = left, right, key
        self.rows_left, self.rows_right = rows_left, rows_right
        self.differing: dict[str, pl.Series] = {}
        self.translation: dict[str, tuple[tuple[str, str], Mapping]] = {}

    def values(self, var: str) -> tuple[pl.Series, pl.Series]:
        return (
            self.left[var].gather(self.rows_left),
            self.right[var].gather(self.rows_right),
        )

    def mismatches(self, col: str) -> pl.DataFrame:
        where = "SampleCompare.mismatches"
        if col not in self.differing:
            raise DataError.missing_columns(
                where=where,
                param="col",
                missing=[col],
                available=list(self.differing),
                hint="Not compared: it is in one sample only, its types cannot be compared, "
                "or cols= left it out. See to_polars(component='data').",
            )
        rows = self.differing[col]
        at_left, at_right = self.rows_left.gather(rows), self.rows_right.gather(rows)
        base, other = self.left[col].gather(at_left), self.right[col].gather(at_right)
        out: dict[str, pl.Series] = {"base": base, "other": other}
        if col in self.translation:
            (held, _), labels = self.translation[col]
            out["translated"] = _translate(base if held == "codes" else other, labels)
        elif base.dtype.is_numeric() and other.dtype.is_numeric():
            gap = _signed_gap(base, other)
            out["diff"] = gap.cast(pl.Int64, strict=False) if gap.dtype == pl.Int128 else gap

        if self.key is None:
            ids = pl.DataFrame({"row": at_left})
        else:
            clash = [k for k in self.key if k in out]
            if clash:
                from svy.estimation.estimate import result_column_clash

                raise result_column_clash(clash[0], where=where)
            ids = self.left.select(self.key)[at_left]
        return ids.with_columns(s.alias(name) for name, s in out.items())


def _compare_data(
    base: Sample,
    other: Sample,
    left: pl.DataFrame,
    right: pl.DataFrame,
    key: list[str] | None,
    abs_tol: float,
    rel_tol: float,
    limit: int,
) -> DataCompare:
    names = [*left.columns, *(c for c in right.columns if c not in left.columns)]
    dtypes = [(c, left.schema.get(c), right.schema.get(c)) for c in names]
    shared = [c for c in left.columns if c in right.columns]
    columns = ColumnsCompare(
        only_base=[c for c, _, o in dtypes if o is None],
        only_other=[c for c, b, _ in dtypes if b is None],
        dtype_differs=[
            (c, b, o) for c, b, o in dtypes if b is not None and o is not None and b != o
        ],
        order_differs=shared != [c for c in right.columns if c in left.columns],
        limit=limit,
    )

    rows, rows_left, rows_right = _match(left, right, key, limit)
    pairs = _Pairs(left, right, key, rows_left, rows_right)
    base_labels, other_labels = base.meta.value_labels, other.meta.value_labels
    any_diff = pl.zeros(rows.n_matched, dtype=pl.Boolean, eager=True)
    variables: list[VarCompare] = []
    skipped: list[str] = []
    for var in shared:
        stored = _representation(
            left[var], right[var], base_labels.get(var, {}), other_labels.get(var, {})
        )
        if stored is None and not _comparable(left[var].dtype, right[var].dtype):
            skipped.append(var)
            continue
        b, o = pairs.values(var)
        if stored is not None:
            labels = dict(base_labels[var])
            pairs.translation[var] = (stored, labels)
            b, o = (
                (_translate(b, labels), o) if stored[0] == "codes" else (b, _translate(o, labels))
            )
        b, o = _on_one_type(b, o)
        differing, max_abs, max_rel = _compare_values(b, o, abs_tol, rel_tol)
        pairs.differing[var] = differing
        if not differing.is_empty():
            any_diff = any_diff.scatter(differing, True)
        variables.append(
            VarCompare(
                var=var,
                n_compared=rows.n_matched,
                n_diff=differing.len(),
                n_null_mismatch=int((b.is_null() != o.is_null()).sum()),
                max_abs_diff=max_abs,
                max_rel_diff=max_rel,
                representation=stored,
            )
        )
    values = ValuesCompare(
        n_matched=rows.n_matched,
        n_rows_any_diff=int(any_diff.sum()),
        variables=variables,
        skipped=skipped,
        abs_tol=abs_tol,
        rel_tol=rel_tol,
        limit=limit,
        _pairs=pairs,
    )
    return DataCompare(columns=columns, rows=rows, values=values, _dtypes=dtypes)
