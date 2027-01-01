# svy/engine/io/stata.py
from __future__ import annotations

import logging
import re

from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import polars as pl

from svy.errors import Code, IoWarning
from svy.errors._findings import emit_finding
from svy.metadata import MetadataStore

from .core import (
    _canonical_code,
    build_metadata_for_export,
    to_polars,
    to_writer_table,
)


log = logging.getLogger(__name__)

_DTA_CODE_MIN, _DTA_CODE_MAX = -2147483647, 2147483620  # int32, minus . and .a-.z
_DTA_TAG_MIN, _DTA_TAG_MAX = 2147483622, 2147483647  # .a-.z as label codes

try:
    import svy_io as sio

    from svy_io import TaggedNA
    from svy_io.stata import read_stata_arrow
    from svy_io.temporals import coerce_stata_temporals
except Exception as e:
    raise ImportError("svy.engine.io requires 'svy-io' (pip install svy-io).") from e


def _read_stata(
    path: str | Path,
    *,
    columns: Iterable[str] | None = None,
    encoding: str | None = None,
    user_missing: bool = False,
    **kwargs,
) -> Tuple[pl.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """
    Read a Stata file.

    Returns
    -------
    Tuple[pl.DataFrame, dict, dict]
        - DataFrame with the data
        - Raw metadata dict (to be imported via import_labels_from_svyio_meta)
        - File info dict
    """
    # 1. Forward the file encoding (iconv name, or "utf8-lossy")
    if encoding is not None:
        kwargs["encoding"] = encoding
    if user_missing:
        return *_read_with_tag_codes(str(path), columns, **kwargs), {}

    # 2. Call Engine
    # 'columns' is applied here, after the read, and NOT passed to sio.
    kwargs.setdefault("coerce_temporals", True)
    res = sio.read_stata(str(path), **kwargs)

    # 3. Normalize Result
    if isinstance(res, tuple):
        if len(res) == 2:
            raw_data, raw_meta = res
            file_info = {}
        elif len(res) >= 3:
            raw_data = res[0]
            raw_meta = res[1]
            file_info = res[2]
        else:
            raise ValueError(f"Unexpected tuple length from engine: {len(res)}")
    elif isinstance(res, dict):
        raw_data = res["data"]
        raw_meta = res.get("metadata", {})
        file_info = res.get("file_info", {})
    else:
        raise TypeError(f"Unexpected return type from engine: {type(res)}")

    # 4. Convert to Polars
    df = to_polars(raw_data)

    # 5. Apply Column Selection
    if columns is not None:
        df = df.select(list(columns))

    # 6. Return raw metadata (caller will import into MetadataStore)
    return df, raw_meta, file_info


def _tag_code(tag: str) -> int:
    return _DTA_TAG_MIN + ord(tag) - ord("a")


def _tag_letter(code: Any) -> str:
    return chr(ord("a") + int(_canonical_code(code)) - _DTA_TAG_MIN)


def _read_with_tag_codes(
    path: str, columns: Iterable[str] | None, *, rows_skip: int = 0, **kwargs
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """Read .a-.z as the codes Stata's value labels use for them."""
    table, meta = read_stata_arrow(path, rows_skip=rows_skip, **kwargs)
    df = coerce_stata_temporals(to_polars(pl.from_arrow(table)), meta)
    if columns is not None:
        df = df.select(list(columns))

    schema = df.schema
    coded, dates = [], []
    for spec in meta["tagged_missings"]:
        name = spec["col"]
        if name not in schema:
            continue
        if not schema[name].is_numeric():
            dates.append(name)
            continue
        # svy-io numbers the rows from the start of the file, skipped ones included.
        rows = [row - rows_skip for row in spec["rows"]]
        codes = pl.Series([_tag_code(tag) for tag in spec["tags"]], dtype=schema[name])
        coded.append(df[name].scatter(rows, codes))
        _label_bare_tags(meta, name, set(spec["tags"]))
        # A range, because SPSS takes at most three single codes.
        meta["user_missing"].append(
            {"col": name, "na_values": [], "na_range": (_DTA_TAG_MIN, _DTA_TAG_MAX)}
        )
    if dates:
        emit_finding(
            IoWarning(
                code=Code.IO_MISSING_CODES_NOT_KEPT,
                title="Missing-value codes not kept",
                detail=f"{', '.join(sorted(dates))} hold dates, which cannot hold a code, so their "
                "missing values .a to .z are read as nulls.",
                where="io.read_stata",
            )
        )
    return df.with_columns(coded), meta


def _label_bare_tags(meta: Dict[str, Any], name: str, tags: set[str]) -> None:
    """Label the tags the file gives no label as .a to .z, in a set of the variable's own."""
    var = next(v for v in meta["vars"] if v["name"] == name)
    labels = next(
        (s["mapping"] for s in meta["value_labels"] if s["set_name"] == var["label_set"]), {}
    )
    bare = {str(_tag_code(tag)): f".{tag}" for tag in sorted(tags)}
    if bare.keys() <= labels.keys():
        return
    var["label_set"] = f".{name}"  # no Stata label set can start with a dot
    meta["value_labels"].append({"set_name": var["label_set"], "mapping": {**bare, **labels}})


def _stata_temporals(df: pl.DataFrame) -> pl.DataFrame:
    """Times and durations as milliseconds; Stata has no type for them. Dates go through as %td/%tc."""
    exprs = {}
    for name, dtype in df.schema.items():
        col = pl.col(name)
        if dtype == pl.Time:
            exprs[name] = (col.cast(pl.Int64) // 1_000_000).cast(pl.Float64)
        elif isinstance(dtype, pl.Duration):
            exprs[name] = col.dt.total_milliseconds().cast(pl.Float64)
    if not exprs:
        return df
    emit_finding(
        IoWarning(
            code=Code.IO_TEMPORAL_AS_NUMBER,
            title="Times written as numbers",
            detail=f"{', '.join(exprs)} are written as milliseconds (since midnight, for times of day); "
            "Stata has no time-of-day or duration type.",
            where="io.write_stata",
        )
    )
    return df.with_columns(**exprs)


def _is_tag_code(code: Any) -> bool:
    text = _canonical_code(code)
    return bool(re.fullmatch(r"\d+", text)) and _DTA_TAG_MIN <= int(text) <= _DTA_TAG_MAX


def _codes_as_tags(df: pl.DataFrame, value_labels: Dict[str, dict]) -> pl.DataFrame:
    """Turn labeled tag codes back into tags; without a label, such a number may be an ID."""
    tagged = []
    for var, labels in value_labels.items():
        tags = {
            int(_canonical_code(k)): TaggedNA(_tag_letter(k)) for k in labels if _is_tag_code(k)
        }
        if not tags or not df.schema[var].is_numeric():
            continue
        values = df[var].to_list()
        if not tags.keys().isdisjoint(values):
            tagged.append(pl.Series(var, [tags.get(v, v) for v in values], dtype=pl.Object))
    return df.with_columns(tagged)


def _write_stata(
    df: pl.DataFrame,
    store: MetadataStore,
    path: str | Path,
    *,
    version: int = 15,
    label: str | None = None,
) -> None:
    """
    Write a Stata file.

    Parameters
    ----------
    df : pl.DataFrame
        The data to write.
    store : MetadataStore
        The metadata store with labels.
    path : str | Path
        Output file path.
    version : int
        Stata file version.
    label : str | None
        The file's label.
    """
    meta = build_metadata_for_export(df, store)
    df = _stata_temporals(df)
    table = to_writer_table(_codes_as_tags(df, meta["value_labels"]))

    # Stata labels integer codes of numeric variables only, below its missing-value
    # codes; SPSS also labels text and fractional codes, so a converted file can carry
    # sets Stata cannot hold.
    unfit = sorted(
        var
        for var, labels in meta["value_labels"].items()
        if not df.schema[var].is_numeric()
        or not all(
            re.fullmatch(r"-?\d+", code := _canonical_code(k))
            and _DTA_CODE_MIN <= int(code) <= _DTA_CODE_MAX
            for k in labels
            if not _is_tag_code(k)
        )
    )
    if unfit:
        emit_finding(
            IoWarning(
                code=Code.IO_LABELS_NOT_WRITTEN,
                title="Value labels not written",
                detail=f"Stata labels integer codes of numeric variables only, so value labels for "
                f"{', '.join(unfit)} are not written. Use write_spss to keep them.",
                where="io.write_stata",
            )
        )
        meta["value_labels"] = {v: m for v, m in meta["value_labels"].items() if v not in unfit}

    # svy-io refuses labels on the codes of .a-.z.
    tagged = {v: m for v, m in meta["value_labels"].items() if any(map(_is_tag_code, m))}
    lost = sorted(
        var
        for var, labels in tagged.items()
        if any(_is_tag_code(k) and text != f".{_tag_letter(k)}" for k, text in labels.items())
    )
    if lost:
        emit_finding(
            IoWarning(
                code=Code.IO_LABELS_NOT_WRITTEN,
                title="Missing-value labels not written",
                detail=f"The labels of Stata's missing values .a to .z are not written for "
                f"{', '.join(lost)}; their other value labels are.",
                where="io.write_stata",
            )
        )
    for var, labels in tagged.items():
        kept = {k: text for k, text in labels.items() if not _is_tag_code(k)}
        if kept:
            meta["value_labels"][var] = kept
        else:
            del meta["value_labels"][var]

    sio.write_stata(
        table,
        str(path),
        var_labels=meta["var_labels"] or None,
        value_labels=meta["value_labels"] or None,
        version=version,
        file_label=label,
    )
