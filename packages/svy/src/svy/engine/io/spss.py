# svy/engine/io/spss.py
from __future__ import annotations

from math import isinf
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import polars as pl

from svy.errors import Code, IoWarning
from svy.errors._findings import emit_finding
from svy.metadata import MetadataStore, UserMissing

from .core import (
    build_metadata_for_export,
    to_polars,
    to_writer_table,
)


try:
    import svy_io as sio
except Exception as e:
    raise ImportError("svy.engine.io requires 'svy-io' (pip install svy-io).") from e


def _read_spss(
    path: str | Path,
    *,
    columns: Iterable[str] | None = None,
    encoding: str | None = None,
    **kwargs,
) -> Tuple[pl.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """
    Read an SPSS file.

    Returns
    -------
    Tuple[pl.DataFrame, dict, dict]
        - DataFrame with the data
        - Raw metadata dict (to be imported via import_labels_from_svyio_meta)
        - File info dict
    """
    # 1. Call Engine (Capture generic result, DO NOT unpack here)
    kwargs.setdefault("coerce_temporals", True)
    kwargs.setdefault("normalize_names", False)
    res = sio.read_spss(str(path), encoding=encoding, **kwargs)

    # 2. Normalize Result (Handle 2-tuple vs 3-tuple vs Dict)
    if isinstance(res, tuple):
        if len(res) == 2:
            raw_data, raw_meta = res
            file_info = {}
        elif len(res) >= 3:
            raw_data = res[0]
            raw_meta = res[1]
            file_info = res[2]
        else:
            raise ValueError(f"Unexpected tuple length: {len(res)}")
    elif isinstance(res, dict):
        raw_data = res["data"]
        raw_meta = res.get("metadata", {})
        file_info = res.get("file_info", {})
    else:
        raise TypeError(f"Unexpected return type: {type(res)}")

    # 3. Convert to Polars
    df = to_polars(raw_data)

    # 4. Select Columns
    if columns is not None:
        df = df.select(list(columns))

    # 5. Return raw metadata (caller will import into MetadataStore)
    return df, raw_meta, file_info


def _spss_can_declare(series: pl.Series, declared: UserMissing) -> bool:
    """Whether SPSS takes this declaration for the column as it is now."""
    values, limits = declared.na_values, declared.na_range or ()
    codes = [*values, *limits]
    if len(codes) > 3:
        return False
    if series.dtype.is_numeric():
        return not any(isinstance(code, str) for code in values)
    if series.dtype in (pl.Date, pl.Datetime, pl.Duration):
        # Codes are in SPSS seconds; a date is written as midnight, so a code later in the day would not match.
        unit = 86_400 if series.dtype == pl.Date else 1
        return all(not isinstance(c, str) and (isinf(c) or c % unit == 0) for c in codes)
    if series.dtype != pl.String and not isinstance(series.dtype, pl.Enum):
        return False
    narrow = (series.cast(pl.String).str.len_bytes() <= 8).all()
    return narrow and not limits and all(isinstance(code, str) for code in values)


def _declared_missing(df: pl.DataFrame, store: MetadataStore) -> list[dict[str, Any]]:
    specs, unfit = [], []
    for var in df.columns:
        meta = store.get(var)
        if meta is None or meta.user_missing is None:
            continue
        declared = meta.user_missing
        if _spss_can_declare(df[var], declared):
            specs.append(
                {
                    "col": var,
                    "na_values": list(declared.na_values),
                    "na_range": declared.na_range,
                }
            )
        else:
            unfit.append(var)
    if unfit:
        emit_finding(
            IoWarning(
                code=Code.IO_MISSING_CODES_NOT_KEPT,
                title="Missing-value codes not declared",
                detail=f"The codes declared as missing for {', '.join(sorted(unfit))} do not fit the "
                "columns, so SPSS will read them as ordinary values.",
                where="io.write_spss",
            )
        )
    return specs


def _write_spss(
    df: pl.DataFrame,
    store: MetadataStore,
    path: str | Path,
    *,
    compress: str = "byte",
) -> None:
    """
    Write an SPSS file.

    Parameters
    ----------
    df : pl.DataFrame
        The data to write.
    store : MetadataStore
        The metadata store with labels.
    path : str | Path
        Output file path.

    Notes
    -----
    There is no ``encoding`` parameter: ``svy_io.write_sav`` writes UTF-8 and
    takes none. The old signature accepted one and passed it to a function that
    did not exist.
    """
    meta = build_metadata_for_export(df, store)
    table = to_writer_table(df)
    # `write_sav`, not `write_spss`: the latter has never existed in svy-io, and
    # the `# type: ignore[attr-defined]` that used to sit here was the type
    # checker saying so.
    sio.write_sav(
        table,
        str(path),
        var_labels=meta["var_labels"] or None,
        value_labels=meta["value_labels"] or None,
        user_missing=_declared_missing(df, store) or None,
        compress=compress,
    )
