# svy/io/base.py
"""Read files into a labelled ``Sample``, and write a ``Sample`` out."""

from __future__ import annotations

import logging
import os
import time

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable, Literal, TypeVar

import msgspec
import polars as pl

from svy.core.design import Design
from svy.core.imputed import Imputed, check_records, restored
from svy.core.sample import Sample
from svy.core.types import ColumnsArg
from svy.engine.io import (
    _read_sas,
    _read_spss,
    _read_stata,
    _write_sas,
    _write_spss,
    _write_stata,
)
from svy.errors import Code, DataError
from svy.errors._findings import emit_finding
from svy.errors._io import IoError, IoWarning, map_os_error
from svy.errors._serialization import SerializationError
from svy.serialize import from_json, to_design, to_json, to_meta


log = logging.getLogger(__name__)


# ---------------- internal helpers: error wrapping ---------------- #

_EXPECTED_EXTS = {
    "spss": (".sav", ".zsav", ".por", ".zip"),
    "stata": (".dta", ".zip"),
    "sas": (".sas7bdat", ".xpt", ".xport", ".ssp", ".zip"),
    "csv": (".csv", ".tsv", ".txt"),
    "parquet": (".parquet", ".pqt"),
}


def _summarize_df(df: Any) -> tuple[Any, Any]:
    try:
        if hasattr(df, "height") and hasattr(df, "columns"):
            return df.height, len(df.columns)
        if hasattr(df, "collect_schema"):
            return "lazy", len(df.collect_schema().names())
    except Exception:
        pass
    return "?", "?"


def _preflight_read(path: str | Path, *, where: str, fmt: str) -> None:
    p = Path(path)
    if not p.exists():
        raise IoError.not_found(where=where, path=p)
    if not p.is_file():
        raise IoError.not_a_file(where=where, path=p)

    valid_exts = _EXPECTED_EXTS.get(fmt)
    if valid_exts and p.suffix.lower() not in valid_exts:
        log.warning(
            "File extension '%s' may not match format '%s' (expected %s)",
            p.suffix,
            fmt,
            valid_exts,
        )


def _sample_frame(sample: Any, *, where: str) -> pl.DataFrame:
    if isinstance(sample, Sample):
        return sample.data
    raise IoError.invalid_type(
        where=where,
        param="sample",
        got=sample,
        expected="a svy.Sample",
        hint="Write a polars frame with polars itself, e.g. df.write_csv(path).",
    )


def _wrap_io_op(op_name: str, fmt: str, path: str | Path, engine_fn: Callable, **kwargs) -> Any:
    """
    Generic wrapper to handle logging, timing, and error mapping uniformly.
    """
    where = f"io.{op_name}_{fmt}"
    if not isinstance(path, (str, os.PathLike)):
        raise IoError.invalid_type(
            where=where, param="path", got=path, expected="a str or pathlib.Path"
        )
    path_obj = Path(path)
    reading = op_name in ("read", "scan")

    safe_kw = {k: v for k, v in kwargs.items() if k not in {"df", "store", "metadata"}}
    log.debug("%s: path=%s, opts=%s", where, path_obj, safe_kw)

    # Not for scan: it takes glob patterns, which name no single file.
    if op_name == "read":
        _preflight_read(path_obj, where=where, fmt=fmt)

    t0 = time.perf_counter()
    try:
        if any(k in kwargs for k in ("source", "file", "path")):
            result = engine_fn(**kwargs)

        elif op_name.startswith("read"):
            result = engine_fn(path, **kwargs)

        else:
            result = engine_fn(path=path, **kwargs)

    except (FileNotFoundError, IsADirectoryError, PermissionError) as e:
        log.debug("%s os error: %s", where, e)
        raise map_os_error(e, where=where, path=path_obj) from e
    except pl.exceptions.ColumnNotFoundError as e:
        raise IoError.KeyError(
            title="Column(s) not found",
            detail=str(e).split("\n")[0],
            code=Code.MISSING_COLUMNS,
            where=where,
            param="cols",
            hint="Check spelling; cols=None reads every column.",
        ) from e
    except TypeError as e:
        log.debug("%s failed: %s", where, e, exc_info=True)
        failed = IoError.read_failed if reading else IoError.write_failed
        raise failed(where=where, path=path_obj, error=e) from e
    except RuntimeError as e:
        if not reading:
            log.debug("%s failed: %s", where, e)
            raise IoError.write_failed(where=where, path=path_obj, reason=str(e)) from e
        log.debug("%s parse failed: %s", where, e)
        # The engine appends ". Hint: ..." to errors it knows the fix for
        # (e.g. a Stata 13 file holding UTF-8 text needs encoding="utf-8").
        engine_msg, _, hint = str(e).partition(". Hint: ")
        extra = {"hint": hint} if hint else {}
        raise IoError.parse_failed(
            where=where, fmt=fmt, path=path_obj, engine_msg=engine_msg, **extra
        ) from e
    except Exception as e:
        log.debug("%s failed: %s", where, e, exc_info=True)
        failed = IoError.read_failed if reading else IoError.write_failed
        raise failed(where=where, path=path_obj, error=e) from e

    ms = (time.perf_counter() - t0) * 1000.0

    if reading:
        df_part = result[0] if isinstance(result, tuple) else result
        r, c = _summarize_df(df_part)
        log.debug("%s ok: rows=%s, cols=%s, elapsed=%.1f ms", where, r, c, ms)
    else:
        log.debug("%s done in %.1f ms", where, ms)

    return result


def _cols(cols: ColumnsArg, *, where: str) -> list[str] | None:
    if cols is None:
        return None
    if isinstance(cols, str):
        return [cols]
    if not isinstance(cols, Sequence) or not all(isinstance(c, str) for c in cols):
        raise IoError.invalid_type(
            where=where, param="cols", got=cols, expected="a column name or a list of them"
        )
    return list(cols)


def _sample(df: pl.DataFrame, design: Design | None, raw_meta: dict | None = None) -> Sample:
    sample = Sample(df, design)
    if raw_meta:
        sample.meta.import_labels(raw_meta)
    return sample


def _read_labelled(
    fmt: str,
    engine_fn: Callable,
    path: str | Path,
    design: Design | None,
    cols: ColumnsArg,
    **opts,
) -> Sample:
    columns = _cols(cols, where=f"io.read_{fmt}")
    df, raw_meta, _ = _wrap_io_op("read", fmt, path, engine_fn, columns=columns, **opts)
    return _sample(df, design, raw_meta)


# ---------------- Readers ---------------- #


def read_csv(
    path: str | Path,
    *,
    design: Design | None = None,
    cols: ColumnsArg = None,
    n_rows: int | None = None,
    separator: str = ",",
) -> Sample:
    """Read a CSV file into a ``Sample``; anything polars reads, read with polars and pass to ``svy.Sample``."""
    columns = _cols(cols, where="io.read_csv")
    df = _wrap_io_op(
        "read", "csv", path, pl.read_csv, source=path, columns=columns, n_rows=n_rows,
        separator=separator,
    )  # fmt: skip
    return _sample(df, design)


# Parquet key-value metadata keys; each value is the payload svy.serialize.to_json writes.
_PARQUET_DESIGN = "svy-design"
_PARQUET_META = "svy-meta"
_PARQUET_IMPUTATION = "svy-imputation"


def read_parquet(
    path: str | Path,
    *,
    design: Design | None = None,
    cols: ColumnsArg = None,
    n_rows: int | None = None,
) -> Sample:
    """Read a Parquet file into a ``Sample``, with the design, metadata and imputed variables ``write_parquet`` saved.

    ``design`` replaces the saved design. A file written by another tool reads as its data alone.
    """
    columns = _cols(cols, where="io.read_parquet")
    df = _wrap_io_op(
        "read", "parquet", path, pl.read_parquet, source=path, columns=columns, n_rows=n_rows
    )
    saved = _wrap_io_op("read", "parquet", path, pl.read_parquet_metadata, source=path)
    if design is None:
        design = _saved_design(saved.get(_PARQUET_DESIGN), df.columns)
    store = _saved(
        saved.get(_PARQUET_META),
        to_meta,
        lambda reason: IoWarning(
            code=Code.IO_METADATA_NOT_READ,
            title="Saved labels not read",
            detail=f"{reason} The data is read without its labels.",
            where="io.read_parquet",
        ),
    )
    sample = Sample(df, design, catalog=None if store is None else store.catalog)
    for var in () if store is None else store.variables:
        meta = store.get(var)
        if meta is not None and var in df.columns:
            sample.meta.set(var, meta)
    sample._imputation = _saved_imputation(saved.get(_PARQUET_IMPUTATION), df)
    return sample


def _saved_imputation(raw: str | None, df: pl.DataFrame) -> tuple[Imputed, ...]:
    """The saved records, less those whose columns ``cols=`` or ``n_rows=`` leaves unusable."""
    if raw is None:
        return ()
    kept: list[Imputed] = []
    lost: list[str] = []
    try:
        records = tuple(map(restored, msgspec.json.decode(raw, type=tuple[Imputed, ...])))
    except (msgspec.MsgspecError, TypeError) as e:
        records, lost = (), [f"they are malformed: {e}"]
    for r in records:
        try:
            check_records([*kept, r], df)
        except DataError as e:
            lost.append(f"{r.y!r}: {e.detail}")
        else:
            kept.append(r)
    if lost:
        emit_finding(
            IoWarning(
                code=Code.IO_IMPUTATION_NOT_READ,
                title="Saved imputed variables not read",
                detail=" ".join(lost),
                where="io.read_parquet",
                hint="Read their columns too, or declare them again with "
                "sample.imputation.declare().",
            )
        )
    return tuple(kept)


def _saved_design(raw: str | None, columns: list[str]) -> Design | None:
    design = _saved(
        raw,
        to_design,
        lambda reason: IoWarning(
            code=Code.IO_DESIGN_NOT_READ,
            title="Saved design not read",
            detail=f"{reason} The data is read without it.",
            where="io.read_parquet",
        ),
    )
    if design is None:
        return None
    left_out = [c for c in design.columns(columns) if c not in columns]
    if left_out:
        emit_finding(
            IoWarning(
                code=Code.IO_DESIGN_NOT_READ,
                title="Saved design not read",
                detail=f"It uses {', '.join(left_out)}, which cols= leaves out, "
                "so the data is read without it.",
                where="io.read_parquet",
                hint="Add those columns to cols=, or pass design=.",
            )
        )
        return None
    return None if design == Design() else design


_T = TypeVar("_T")


def _saved(
    raw: str | None, build: Callable[[Any], _T], warning: Callable[[str], IoWarning]
) -> _T | None:
    """The live object a saved payload holds; one that cannot be read is dropped with a warning."""
    if raw is None:
        return None
    try:
        return build(from_json(raw.encode()))
    except (SerializationError, msgspec.MsgspecError) as e:
        reason = e.detail if isinstance(e, SerializationError) else f"It is malformed: {e}."
        emit_finding(warning(reason))
        return None


def read_spss(
    path: str | Path,
    *,
    design: Design | None = None,
    cols: ColumnsArg = None,
    encoding: str | None = None,
    n_rows: int | None = None,
    skip_rows: int = 0,
    user_missing: bool = False,
) -> Sample:
    """Read an SPSS file (``.sav``, ``.zsav``, ``.por``) into a ``Sample`` with its labels.

    ``user_missing=True`` keeps user-defined missing codes as values instead of nulls;
    ``sample.meta.user_missing`` lists them either way.
    """
    return _read_labelled(
        "spss", _read_spss, path, design, cols, encoding=encoding, n_max=n_rows,
        rows_skip=skip_rows, user_na=user_missing,
    )  # fmt: skip


def read_stata(
    path: str | Path,
    *,
    design: Design | None = None,
    cols: ColumnsArg = None,
    encoding: str | None = None,
    n_rows: int | None = None,
    skip_rows: int = 0,
    user_missing: bool = False,
) -> Sample:
    """Read a Stata ``.dta`` file into a ``Sample`` with its labels.

    ``user_missing=True`` keeps the missing values ``.a`` to ``.z`` as labeled codes, 2147483622 to
    2147483647, instead of nulls. A mean or a model counts those codes as numbers, so set them to
    null first.
    """
    return _read_labelled(
        "stata", _read_stata, path, design, cols, encoding=encoding, n_max=n_rows,
        rows_skip=skip_rows, user_missing=user_missing,
    )  # fmt: skip


def read_sas(
    path: str | Path,
    *,
    design: Design | None = None,
    cols: ColumnsArg = None,
    encoding: str | None = None,
    n_rows: int | None = None,
    skip_rows: int = 0,
    catalog: str | Path | None = None,
) -> Sample:
    """Read a SAS file (``.sas7bdat`` or SAS Transport, told apart by content) into a ``Sample``.

    ``catalog`` is the ``.sas7bcat`` formats catalog, where SAS keeps value labels.
    """
    return _read_labelled(
        "sas", _read_sas, path, design, cols, encoding=encoding, n_max=n_rows,
        rows_skip=skip_rows, catalog_path=None if catalog is None else str(catalog),
    )  # fmt: skip


# ---------------- Writers ---------------- #


def write_csv(sample: Sample, path: str | Path) -> None:
    """Write the sample's data to CSV; labels and design are not kept."""
    df = _sample_frame(sample, where="io.write_csv")
    _wrap_io_op("write", "csv", path, df.write_csv, file=path)


def write_parquet(sample: Sample, path: str | Path) -> None:
    """Write the sample's data to Parquet, with its design, metadata and imputed variables, which ``read_parquet`` restores."""
    df = _sample_frame(sample, where="io.write_parquet")
    saved = {_PARQUET_META: to_json(sample.meta).decode()}
    if sample._imputation:
        saved[_PARQUET_IMPUTATION] = msgspec.json.encode(sample._imputation).decode()
    try:
        saved[_PARQUET_DESIGN] = to_json(sample.design).decode()
    except SerializationError as e:
        emit_finding(
            IoWarning(
                code=Code.IO_DESIGN_NOT_WRITTEN,
                title="Design not written",
                detail=f"{e.detail} The data and labels are written without it.",
                where="io.write_parquet",
                hint=e.hint,
            )
        )
    _wrap_io_op("write", "parquet", path, df.write_parquet, file=path, metadata=saved)


def write_spss(
    sample: Sample, path: str | Path, *, compress: Literal["byte", "none", "zsav"] = "byte"
) -> None:
    """Write an SPSS file with the sample's variable and value labels; ``"zsav"`` writes ``.zsav``."""
    df = _sample_frame(sample, where="io.write_spss")
    _wrap_io_op("write", "spss", path, _write_spss, df=df, store=sample.meta, compress=compress)


def write_stata(
    sample: Sample, path: str | Path, *, version: int = 15, label: str | None = None
) -> None:
    """Write a Stata ``.dta`` file with the sample's labels; ``label`` is the file's label."""
    df = _sample_frame(sample, where="io.write_stata")
    _wrap_io_op(
        "write", "stata", path, _write_stata, df=df, store=sample.meta, version=version,
        label=label,
    )  # fmt: skip


def write_sas(
    sample: Sample, path: str | Path, *, version: Literal[5, 8] = 8, label: str | None = None
) -> None:
    """Write SAS Transport (XPT), the SAS format open tools can write; ``label`` is the file's label."""
    df = _sample_frame(sample, where="io.write_sas")
    if isinstance(path, (str, os.PathLike)) and Path(path).suffix.lower() == ".sas7bdat":
        raise IoError.invalid_value(
            where="io.write_sas",
            param="path",
            got=str(path),
            detail="write_sas writes SAS Transport (XPT); SAS will not open it as a .sas7bdat file.",
            hint="Name the file .xpt, e.g. write_sas(sample, 'survey.xpt').",
        )
    _wrap_io_op(
        "write", "sas", path, _write_sas, df=df, store=sample.meta, version=version, label=label
    )
