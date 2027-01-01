# svy/engine/io/labels.py
"""Variable and value labels as CSV, one label per row; the variable label has no code."""

from __future__ import annotations

import csv
import io
import os

from pathlib import Path

import polars as pl

from svy.core.types import Category
from svy.engine.io.core import _py_scalar
from svy.errors import Code, LabelError
from svy.errors._findings import emit_finding
from svy.errors._io import IoError, IoWarning, map_os_error
from svy.metadata.variable_meta import MetadataStore, _code_number


_COLUMNS = ("variable", "code", "label")
_TEXT = (pl.String, pl.Categorical, pl.Enum)


def _blank(text: str) -> bool:
    return not text.strip()


def _csv_path(path: str | Path, *, where: str) -> Path:
    if not isinstance(path, (str, os.PathLike)):
        raise IoError.invalid_type(
            where=where, param="path", got=path, expected="a str or pathlib.Path"
        )
    path = Path(path).expanduser()
    if path.suffix.lower() != ".csv":
        raise IoError.invalid_value(
            where=where,
            param="path",
            got=str(path),
            detail="Labels are kept in a CSV file, so its name must end in .csv.",
        )
    return path


# ---------------- write ---------------- #


def _code_text(code: Category | None) -> str:
    code = _py_scalar(code)
    if code is None:
        return ""
    return str(int(code)) if isinstance(code, float) and code.is_integer() else str(code)


def write_labels(store: MetadataStore, path: str | Path) -> None:
    where = "meta.write"
    path = _csv_path(path, where=where)
    var_labels, value_labels = store.var_labels, store.value_labels
    rows: list[tuple[str, str | None, str]] = []
    no_code: list[str] = []
    for var in store.variables if store._frame is None else store._frame.columns:
        if not _blank(var_label := var_labels.get(var, "")):
            rows.append((var, None, var_label))
        for code, label in value_labels.get(var, {}).items():
            if _blank(label):
                continue
            if _blank(text := _code_text(code)):
                no_code.append(var)
            else:
                rows.append((var, text, label))
    # The BOM is what makes Excel read the file as UTF-8.
    table = pl.DataFrame(rows, schema=dict.fromkeys(_COLUMNS, pl.String), orient="row")
    try:
        table.write_csv(path, include_bom=True)
    except OSError as e:
        raise map_os_error(e, where=where, path=path) from e
    if no_code:
        emit_finding(
            IoWarning(
                code=Code.IO_LABELS_NOT_WRITTEN,
                title="Labels of empty codes not written",
                detail="In the file an empty code marks the variable label, so the labels of None "
                f"and blank codes are not written for {', '.join(dict.fromkeys(no_code))}; "
                "their other labels are.",
                where=where,
            )
        )


# ---------------- read ---------------- #


def _table(path: Path, *, where: str) -> list[list[str]]:
    """The file's rows, the header first."""
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except OSError as e:
        raise map_os_error(e, where=where, path=path) from e
    except UnicodeDecodeError as e:
        raise IoError.parse_failed(
            where=where,
            fmt="csv",
            path=path,
            engine_msg="The file is not UTF-8 text.",
            hint="In Excel, save it as 'CSV UTF-8'.",
        ) from e
    header = text.partition("\n")[0]
    # Excel separates with ";" where the comma is the decimal mark.
    delimiter = ";" if ";" in header and "," not in header else ","
    try:
        return list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True))
    except csv.Error as e:
        raise IoError.parse_failed(
            where=where,
            fmt="csv",
            path=path,
            engine_msg=f"{e}.",
            hint='Check the double quotes: a label that holds one is written "say ""yes""".',
        ) from e


def _label_rows(path: Path, *, where: str) -> list[tuple[str, str, str]]:
    """(variable, code, label) of every row that is not blank."""
    header, *rows = _table(path, where=where) or [[]]
    missing = [c for c in _COLUMNS if c not in header]
    if missing:
        raise LabelError.missing_columns(
            where=where,
            param="path",
            missing=missing,
            available=header,
            hint="The first row of the file names the columns: variable, code, label.",
        )
    at = [header.index(c) for c in _COLUMNS]
    out = []
    for row in rows:
        if all(map(_blank, row)):
            continue
        var, code, label = (row[i] if i < len(row) else "" for i in at)
        if not all(map(_blank, row[len(header) :])):
            raise LabelError.invalid_value(
                where=where,
                param="path",
                got=row,
                detail=f"{_row_name(var, code)}: the row has more cells than the header.",
                hint="Put a label that holds the separator in double quotes.",
            )
        if _blank(var):
            raise LabelError.invalid_value(
                where=where,
                param="path",
                got=row,
                detail=f"The row with code {code!r} and label {label!r} names no variable.",
                hint="Repeat the variable's name on each of its rows.",
            )
        out.append((var, code, label))
    return out


def _row_name(var: str, code: str) -> str:
    return f"Variable {var!r}, " + ("variable label" if _blank(code) else f"code {code!r}")


def _typed_code(text: str, dtype: pl.DataType | None) -> Category:
    """The code as the column holds it: 1 and 1.0 are one number, 01 in a text column stays 01."""
    if dtype is None or dtype.base_type() in _TEXT:
        return text
    if (flag := text.strip().lower()) in ("true", "false"):
        return flag == "true"
    try:
        return int(text)
    except ValueError:
        number = _code_number(text)
    if number is None:
        return text
    return int(number) if number.is_integer() else number


def _skipped_warning(names: list[str], *, where: str) -> IoWarning:
    n = len(names)
    shown = ", ".join(names[:5]) + (f", ... (+{n - 5} more)" if n > 5 else "")
    return IoWarning(
        code=Code.IO_METADATA_NOT_READ,
        title="Labels of some variables not read",
        detail=f"Skipped {n} variable{'s' if n > 1 else ''} the data lacks: {shown}.",
        where=where,
        hint="Check the spelling of the names; the labels of the other variables are set.",
    )


def read_labels(store: MetadataStore, path: str | Path) -> None:
    where = "meta.read"
    rows = _label_rows(_csv_path(path, where=where), where=where)
    schema = {} if store._frame is None else dict(store._frame.schema)
    found: dict[str, dict[Category | None, str]] = {}  # the variable label is under None
    for var, code, label in rows:
        if _blank(label):
            raise LabelError.invalid_value(
                where=where,
                param="path",
                got=label,
                detail=f"{_row_name(var, code)}: the label is empty.",
                hint="Write the label, or delete the row.",
            )
        key = None if _blank(code) else _typed_code(code, schema.get(var))
        labels = found.setdefault(var, {})
        if key in labels:
            raise LabelError.ValueError(
                title="Duplicate category code",
                detail=f"{_row_name(var, code)}: the file has it twice, as {labels[key]!r} "
                f"and {label!r}.",
                code=Code.LABEL_DUPLICATE_CODE,
                where=where,
                param="path",
                got=code,
                hint="Keep one of the two rows.",
            )
        labels[key] = label
    skipped = [] if store._frame is None else [var for var in found if var not in schema]
    for var in skipped:
        del found[var]
    store.set_var_labels({var: labels[None] for var, labels in found.items() if None in labels})
    codes = {
        var: {code: label for code, label in labels.items() if code is not None}
        for var, labels in found.items()
    }
    store.set_value_labels({var: labels for var, labels in codes.items() if labels})
    if skipped:
        emit_finding(_skipped_warning(skipped, where=where))
