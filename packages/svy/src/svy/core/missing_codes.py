# src/svy/core/missing_codes.py
"""Codes a file declares as missing, in the columns of a design."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Sequence

import numpy as np
import polars as pl

from svy.errors import Code, DataError


if TYPE_CHECKING:
    from svy.core.sample import Sample
    from svy.metadata import UserMissing

_MAX_SHOWN = 5
_HINT = (
    "Remove these rows (wrangling.filter_records), or write the column under a new name with "
    "real values in place of the codes (wrangling.mutate) and use it in the design. If a code "
    "is a real value, a plain copy under a new name is enough."
)


def refuse_missing_codes(
    sample: Sample,
    *,
    where: str,
    cols: Iterable[str] | None = None,
    data: pl.DataFrame | None = None,
    replicates: bool = False,
    source: str = "",
) -> None:
    """Raise when a design column holds codes listed in ``sample.meta.user_missing``.

    - ``cols``: the design fields by default, with the replicate weights if ``replicates``.
    - ``data``: the rows to check, all by default. ``source``: which sample, for the message.
    """
    if cols is None:
        cols = _design_columns(sample, replicates=replicates)
    store = sample._metadata
    declared = {c: m.user_missing for c in cols if (m := store.get(c)) and m.user_missing}
    if not declared:
        return
    if data is None:
        data = sample._data
    held = {c: _codes_held(data.get_column(c), codes) for c, codes in declared.items()}
    found = [
        f"{col!r} ({codes.len()} row{'s' if codes.len() > 1 else ''}: "
        f"{_listed([_shown(c) for c in codes.unique().sort()])})"
        for col, codes in held.items()
        if codes.len()
    ]
    if not found:
        return
    raise DataError.ValueError(
        title="Missing values",
        detail=f"Design columns{source} hold codes for missing values: {_listed(found)}.",
        code=Code.MISSING_VALUES,
        where=where,
        param="design",
        got=[col for col, codes in held.items() if codes.len()],
        hint=_HINT,
    )


def _design_columns(sample: Sample, *, replicates: bool) -> list[str]:
    design = sample._design
    cols = design._specified_fields()
    if design.rep_wgts is None:
        return cols
    # Names made from the prefix alone; sample.rep_columns has those of the data.
    unpadded = set(design.rep_wgts.columns)
    cols = [c for c in cols if c not in unpadded]
    return [*cols, *sample.rep_columns] if replicates else cols


def _codes_held(column: pl.Series, declared: UserMissing) -> pl.Series:
    """The values of ``column`` that are declared codes, one per row."""
    values = column.drop_nulls()
    text: list[str] = []
    if values.dtype in (pl.String, pl.Categorical, pl.Enum):
        values = values.cast(pl.String)
        text = [c for c in declared.na_values if isinstance(c, str)]
    elif not values.dtype.is_numeric():
        return values.clear()
    # A column cast to text keeps its declaration, so its numbers are compared too.
    numbers = values.cast(pl.Float64, strict=False).to_numpy()
    # Float32 rounds the codes of .a to .z; round the declaration the same way.
    dtype = np.float32 if values.dtype == pl.Float32 else np.float64
    held = np.zeros(values.len(), dtype=bool)
    if singles := [str(c) for c in declared.na_values if c not in text]:
        codes = pl.Series(singles).cast(pl.Float64, strict=False).drop_nulls()
        held |= np.isin(numbers, codes.to_numpy().astype(dtype))
    if declared.na_range is not None:
        low, high = np.asarray(declared.na_range, dtype=dtype)
        held |= (numbers >= low) & (numbers <= high)
    if text:
        held |= values.is_in(text).to_numpy()
    return values.filter(pl.Series(held))


def _shown(code: Any) -> str:
    return str(int(code)) if isinstance(code, float) and code.is_integer() else str(code)


def _listed(items: Sequence[str]) -> str:
    more = f" and {len(items) - _MAX_SHOWN} more" if len(items) > _MAX_SHOWN else ""
    return ", ".join(items[:_MAX_SHOWN]) + more
