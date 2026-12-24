# src/svy/wrangling/columns.py
"""
Column operations: clean, rename, remove, keep.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Mapping, Sequence

import polars as pl

from svy.core.constants import BOOKKEEPING_COLUMNS, SVY_HIT, SVY_PROB, SVY_WEIGHT
from svy.core.imputed import forget_incomplete, imputation_columns, renamed_records
from svy.core.repwgts import RepWgts
from svy.engine.wrangling.cleaning import _clean_names, _rename
from svy.errors import Code, DataError
from svy.utils.helpers import _normalize_columns_arg
from svy.wrangling._helpers import (
    _auto_clean_design,
    _design_source_columns,
    _internal_columns,
    _rebuild_concat_columns,
    _require_columns,
    _required_columns,
    _resolve_target,
)
from svy.wrangling._naming import (
    _design_with_renamed_columns,
    _history_with_renamed_columns,
    _normalize_case_style,
    _normalize_letter_case,
    _update_metadata_keys,
)


if TYPE_CHECKING:
    from svy.core.sample import Sample


def clean_names(
    sample: "Sample",
    minimal: bool = False,
    remove: str | None = None,
    case_style: Literal["snake", "camel", "pascal", "kebab"] = "snake",
    letter_case: Literal["lower", "upper", "title", "original"] = "lower",
    *,
    inplace: bool = False,
) -> "Sample":
    """Standardize column names for easier downstream work."""
    _df_data: pl.DataFrame = sample._data
    cleaned_data, renames = _clean_names(
        data=_df_data,
        minimal=minimal,
        remove=remove,
        case_style=_normalize_case_style(case_style),
        letter_case=_normalize_letter_case(letter_case),
    )

    design = getattr(sample, "_design", None)
    new_design = (
        None
        if design is None or not renames
        else _design_with_renamed_columns(design, renames, _df_data.columns)
    )
    imputation = renamed_records(sample._imputation, renames, cleaned_data)
    target = _resolve_target(sample, cleaned_data, inplace=inplace)
    if renames:
        _update_metadata_keys(target, renames)
        target._imputation = imputation
        if new_design is not None:
            target._design = new_design
            _history_with_renamed_columns(target, renames, _df_data.columns)
        _rebuild_concat_columns(target)
    return target


def rename_columns(
    sample: "Sample",
    renames: dict[str, str],
    *,
    inplace: bool = False,
) -> "Sample":
    """Rename columns directly."""
    if not isinstance(renames, Mapping):
        raise DataError.invalid_type(
            where="wrangling.rename_columns",
            param="renames",
            got=renames,
            expected="a mapping {old_name: new_name}",
        )
    if not renames:
        return sample
    _require_columns(sample, renames, where="wrangling.rename_columns", param="renames")

    forbidden = BOOKKEEPING_COLUMNS | {SVY_WEIGHT, SVY_PROB, SVY_HIT}
    hit = sorted({c for pair in renames.items() for c in pair if c in forbidden})
    if hit:
        raise DataError.ValueError(
            title="Reserved column names cannot be renamed",
            detail=f"Forbidden: {hit}",
            code=Code.RENAME_FORBIDDEN,
            where="wrangling.rename_columns",
            got=hit,
            hint="These names are svy's own; rename to or from another name.",
        )

    try:
        _df2: pl.DataFrame = sample._data
        renamed_data = _rename(_df2, renames=renames)
    except (ValueError, KeyError):
        raise
    except Exception as ex:
        raise DataError.RuntimeError(
            title="Rename failed",
            detail=str(ex),
            code=Code.RENAME_FAILED,
            where="wrangling.rename_columns",
        ) from ex

    # The design and the imputation records are renamed before anything is rebound,
    # so a rename they cannot represent leaves an inplace sample untouched.
    design = getattr(sample, "_design", None)
    new_design = (
        None if design is None else _design_with_renamed_columns(design, renames, _df2.columns)
    )
    imputation = renamed_records(sample._imputation, renames, renamed_data)
    touches_sources = bool(set(renames.keys()) & _design_source_columns(sample))

    target = _resolve_target(sample, renamed_data, inplace=inplace)
    _update_metadata_keys(target, renames)
    target._imputation = imputation

    if new_design is not None:
        target._design = new_design
        _history_with_renamed_columns(target, renames, _df2.columns)

    if touches_sources:
        _rebuild_concat_columns(target)

    return target


def _rep_sets(sample: "Sample", data_columns: list[str]) -> dict[str, tuple[RepWgts, list[str]]]:
    """Replicate sets the sample carries, by prefix: the design's, then those
    of earlier designs whose columns are all still in the data."""
    present = set(data_columns)
    history = getattr(sample, "_design_history", ())
    sets: dict[str, tuple[RepWgts, list[str]]] = {}
    for d in (sample._design, *reversed(history)):
        rw = None if d is None else d.rep_wgts
        if rw is None or rw.prefix in sets:
            continue
        cols = rw.columns_from_data(data_columns)
        if all(c in present for c in cols):
            sets[rw.prefix] = (rw, cols)
    return sets


def rename_rep_wgts(
    sample: "Sample",
    prefixes: Mapping[str, str],
    *,
    inplace: bool = False,
) -> "Sample":
    """Rename replicate-weight sets to new prefixes.

    Each set's columns come from its own spec, never from pattern matching, and
    the combined mapping goes through ``rename_columns``, so every design using
    a set, current or earlier, follows. A prefix mapped to itself is a no-op.
    """
    where = "wrangling.rename_rep_wgts"
    if not isinstance(prefixes, Mapping):
        raise DataError.invalid_rep_prefix(where=where, got=prefixes)
    data_columns = sample._data.collect_schema().names()
    sets = _rep_sets(sample, data_columns)
    if not sets:
        raise DataError.no_rep_wgts(where=where)

    for old, new in prefixes.items():
        if not isinstance(new, str) or not new.strip():
            raise DataError.invalid_rep_prefix(where=where, got=new)
        if old not in sets:
            known = {p: (rw.wgt, rw.n_reps) for p, (rw, _) in sets.items()}
            raise DataError.unknown_rep_prefix(where=where, got=old, known=known)

    renames: dict[str, str] = {}
    targets: dict[str, str] = {}
    overlap: set[str] = set()
    for old, new in prefixes.items():
        if new == old:
            continue
        rw, cols = sets[old]
        for c in cols:
            # What follows the prefix -- the number and its padding -- is kept.
            name = f"{new}{c[len(rw.prefix) :]}"
            if name in targets and targets[name] != old:
                overlap.add(name)
            targets[name] = old
            renames[c] = name
    if overlap:
        raise DataError.rep_rename_collision(
            where=where, prefix=", ".join(sorted(set(prefixes.values()))), existing=sorted(overlap)
        )
    renames = {c: n for c, n in renames.items() if c != n}
    if not renames:
        return sample
    taken = sorted(set(renames.values()) & (set(data_columns) - set(renames)))
    if taken:
        raise DataError.rep_rename_collision(
            where=where, prefix=", ".join(sorted(set(prefixes.values()))), existing=taken
        )
    return rename_columns(sample, renames, inplace=inplace)


def _with_use(sample: "Sample", cols: Sequence[str]) -> str:
    use = imputation_columns(sample._imputation)
    return ", ".join(f"{c} ({use[c]})" if c in use else c for c in cols)


def remove_columns(
    sample: "Sample",
    cols: str | Sequence[str],
    *,
    force: bool = False,
    inplace: bool = False,
) -> "Sample":
    """Remove columns from the sample."""
    cols = _normalize_columns_arg(data=sample._data, columns=cols)
    _require_columns(sample, cols, where="wrangling.remove_columns", param="cols")

    internal = _internal_columns(sample)
    cols = [c for c in cols if c not in internal]

    if not cols:
        return sample

    protected = _required_columns(sample)
    blocked = [c for c in cols if c in protected]
    if blocked and not force:
        raise DataError.ValueError(
            title="Cannot remove design-referenced or imputation columns",
            detail=_with_use(sample, blocked),
            code=Code.DROP_PROTECTED_COLUMNS,
            where="wrangling.remove_columns",
            hint="Pass force=True to drop them; the design and the imputed variables are then "
            "updated automatically.",
        )

    new_data = sample._data.drop(cols)
    target = _resolve_target(sample, new_data, inplace=inplace)
    if blocked:
        _auto_clean_design(target)
        forget_incomplete(target)
    return target


def keep_columns(
    sample: "Sample",
    cols: str | Sequence[str],
    *,
    force: bool = False,
    inplace: bool = False,
) -> "Sample":
    """Keep only specified columns, removing all others."""
    cols = _normalize_columns_arg(data=sample._data, columns=cols)
    _require_columns(sample, cols, where="wrangling.keep_columns", param="cols")

    internal = _internal_columns(sample)
    cols_with_internal = list(cols) + [c for c in internal if c not in cols]

    protected = _required_columns(sample)
    to_drop = [c for c in protected if c not in cols]
    if to_drop and not force:
        raise DataError.ValueError(
            title="Keeping these columns would remove design-referenced or imputation columns",
            detail=_with_use(sample, to_drop),
            code=Code.KEEP_DROPS_PROTECTED,
            where="wrangling.keep_columns",
            hint="Pass force=True to proceed; the design and the imputed variables are then "
            "updated automatically.",
        )

    new_data = sample._data.select(cols_with_internal)
    target = _resolve_target(sample, new_data, inplace=inplace)
    if to_drop:
        _auto_clean_design(target)
        forget_incomplete(target)
    return target
