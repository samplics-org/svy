# src/svy/datasets/types.py
"""
A dataset's catalog entry and the catalog of them.

- The registry's design and variables are stored as read; ``design`` and ``variables`` give them as svy types.
"""

from __future__ import annotations

import re

from typing import TYPE_CHECKING, Any, ClassVar, Mapping

import msgspec


if TYPE_CHECKING:
    import polars as pl

    from svy.core.design import Design
    from svy.metadata import VariableMeta

_INT = re.compile(r"-?\d+")


def _code(key: str) -> Any:
    """A catalog code as the data holds it: JSON keys are strings, survey codes are numbers."""
    if _INT.fullmatch(key):
        return int(key)
    try:
        return float(key)
    except ValueError:
        return key


def _fmt_size(n_bytes: int) -> str:
    """Human-readable file size (KB under 1 MB, else MB)."""
    mb = n_bytes / (1024 * 1024)
    if mb >= 1:
        return f"{mb:.1f} MB"
    return f"{n_bytes / 1024:.0f} KB"


class Dataset(msgspec.Struct, frozen=True, kw_only=True):
    """
    Metadata for a single example dataset in the svylab catalog.

    Attributes
    ----------
    name : str
        The dataset's name, as ``svy.datasets.load(name)`` takes it.
    title, description : str
        Human-facing name and prose description.
    version : str
        Semantic version of the dataset content.  Changing this invalidates
        client caches so users receive updates.
    download_url : str
        Fully qualified URL to the parquet file.  May point at the svylab
        API, a CDN, or an object store — the client does not care.
    sha256 : str
        Hex digest for integrity verification after download.
    size_bytes, n_rows, n_cols : int
        File and shape metadata.
    license, citation, source : str
        Attribution and reuse metadata.
    design : svy.Design | None
        The design ``load`` gives the sample.
    variables : Mapping[str, VariableMeta]
        Each labelled column's variable and value labels, codes typed as numbers where they
        are; ``mtype`` is None (the type comes from the data, in ``load(name).meta``).
    tags : tuple[str, ...]
        Free-form tags for discovery.
    notes : str
        Important caveats about this specific dataset — e.g. how a bundled
        subset was derived/tweaked from the full remote version.  Empty for
        datasets with nothing to flag.
    """

    name: str = msgspec.field(name="slug")
    title: str
    description: str
    version: str
    download_url: str
    sha256: str
    size_bytes: int
    n_rows: int
    n_cols: int
    license: str
    citation: str
    source: str
    # The registry's own form, read by load with the data in hand; public views below.
    _design: Mapping[str, Any] | None = msgspec.field(default=None, name="design")
    _variables: Mapping[str, Mapping[str, Any]] = msgspec.field(
        default_factory=dict, name="variables"
    )
    tags: tuple[str, ...] = ()
    notes: str = ""

    @property
    def design(self) -> Design | None:
        from svy.core.design import Design

        return Design(**self._design) if self._design else None

    @property
    def variables(self) -> Mapping[str, VariableMeta]:
        from svy.enums import MetadataSource
        from svy.metadata import VariableMeta

        return {
            var: VariableMeta(
                name=var,
                label=spec.get("label"),
                value_labels={_code(str(k)): v for k, v in (spec.get("values") or {}).items()}
                or None,
                mtype=None,
                source=MetadataSource.IMPORTED,
            )
            for var, spec in self._variables.items()
        }

    # ---- display ---------------------------------------------------------
    # Class-level print-width override (ClassVar so msgspec treats it as a
    # class attribute, not a struct field).
    PRINT_WIDTH: ClassVar[int | None] = None

    def __rich_console__(self, console, options):
        from rich.table import Table as RTable

        from svy.ui.printing import make_panel

        t = RTable(
            show_header=False,
            box=None,
            show_edge=False,
            pad_edge=False,
            expand=False,
            padding=(0, 2),
        )
        t.add_column("Field", justify="left", no_wrap=True, style="bold")
        # Cap the value width so long descriptions wrap instead of stretching
        # the panel.
        t.add_column("Value", justify="left", overflow="fold", max_width=60)

        t.add_row("Title", self.title)
        t.add_row("Description", self.description or "—")
        t.add_row("Rows × Cols", f"{self.n_rows:,} × {self.n_cols}")
        t.add_row("Size", _fmt_size(self.size_bytes))
        t.add_row("Version", self.version)
        # One row per design key so long designs stay readable.
        if self._design:
            t.add_row("Design", "")
            for key, value in self._design.items():
                t.add_row("", f"{key} = {value!r}")
        else:
            t.add_row("Design", "—")
        t.add_row("Source", self.source or "—")
        t.add_row("License", self.license or "—")
        if self.tags:
            t.add_row("Tags", ", ".join(self.tags))
        # Notes last — it's the longest, wrapping field.
        if self.notes:
            t.add_row("Notes", self.notes)
        yield make_panel([t], title=f"Dataset: {self.name}", obj=self, kind="panel")

    def __plain_str__(self) -> str:
        lines = [
            f"Dataset: {self.name}",
            f"  Title       : {self.title}",
            f"  Description : {self.description}",
            f"  Rows x Cols : {self.n_rows:,} x {self.n_cols}",
            f"  Size        : {_fmt_size(self.size_bytes)}",
            f"  Version     : {self.version}",
        ]
        if self._design:
            lines.append("  Design      :")
            for key, value in self._design.items():
                lines.append(f"      {key} = {value!r}")
        else:
            lines.append("  Design      : —")
        if self.notes:
            lines.append(f"  Notes       : {self.notes}")
        return "\n".join(lines)

    def __str__(self) -> str:
        from svy.ui.printing import render_rich_to_str, resolve_width

        try:
            return render_rich_to_str(self, width=resolve_width(self))
        except Exception:
            return self.__plain_str__()

    # Plain (no ANSI) repr — safe in logs and renders cleanly as a bare
    # expression in notebooks. Use print() / str() for the rich panel.
    def __repr__(self) -> str:
        return self.__plain_str__()


class DatasetCatalog(tuple):
    """
    An immutable, iterable collection of :class:`Dataset` records.

    Behaves exactly like a ``tuple`` (index it, iterate it, ``len()`` it) but
    prints as a compact table and can be exported to Polars.  Use
    :meth:`get` to drill into a single dataset's full metadata.
    """

    PRINT_WIDTH: int | None = None

    def get(self, name: str) -> Dataset:
        """The :class:`Dataset` named ``name``; ``DATASET_NOT_FOUND`` if there is none."""
        for ds in self:
            if ds.name == name:
                return ds
        from svy.errors._dataset import DatasetError

        raise DatasetError.not_found(where="DatasetCatalog.get", name=name)

    @property
    def names(self) -> tuple[str, ...]:
        """The name of every dataset in the catalog."""
        return tuple(ds.name for ds in self)

    def to_polars(self) -> pl.DataFrame:
        """One row per dataset, with the ``Dataset`` field names."""
        import polars as pl

        fields = [
            "name",
            "title",
            "version",
            "n_rows",
            "n_cols",
            "size_bytes",
            "license",
            "source",
        ]
        data: dict[str, list[Any]] = {f: [getattr(d, f) for d in self] for f in fields}
        data["tags"] = [list(d.tags) for d in self]
        schema = {
            **dict.fromkeys(["name", "title", "version", "license", "source"], pl.String),
            **dict.fromkeys(["n_rows", "n_cols", "size_bytes"], pl.Int64),
            "tags": pl.List(pl.String),
        }
        return pl.DataFrame(data, schema={c: schema[c] for c in data})

    def __rich_console__(self, console, options):
        from rich import box
        from rich.table import Table
        from rich.text import Text

        from svy.ui.printing import make_panel

        # Header: summary stats (borderless key/value grid).
        header = Table(show_header=False, box=None, pad_edge=False, expand=False, padding=(0, 2))
        header.add_column(justify="left", style="bold")
        header.add_column(justify="left")
        header.add_row("Number of datasets", str(len(self)))
        if self:
            header.add_row("Total size", _fmt_size(sum(d.size_bytes for d in self)))

        # Body: one row per dataset, with a header rule (svy house style).
        # The title is cropped with an ellipsis when it exceeds the column.
        table = Table(
            show_header=True,
            header_style="bold",
            box=box.SIMPLE_HEAVY,
            show_edge=True,
            show_lines=False,
            pad_edge=False,
            expand=False,
            padding=(0, 2),
        )
        table.add_column("name", justify="left", no_wrap=True)
        table.add_column("title", justify="left", no_wrap=True, overflow="ellipsis", max_width=40)
        table.add_column("rows", justify="right", no_wrap=True)
        table.add_column("cols", justify="right", no_wrap=True)
        table.add_column("size", justify="right", no_wrap=True)
        for d in self:
            table.add_row(d.name, d.title, f"{d.n_rows:,}", str(d.n_cols), _fmt_size(d.size_bytes))

        yield make_panel([header, Text(""), table], title="Datasets", obj=self, kind="panel")

    def __plain_str__(self) -> str:
        lines = [f"Datasets: {len(self)}"]
        if self:
            lines.append(f"Total size: {_fmt_size(sum(d.size_bytes for d in self))}")
        lines.append("")
        for d in self:
            lines.append(
                f"  {d.name:<24} {d.n_rows:>10,} rows  {d.n_cols:>3} cols  "
                f"{_fmt_size(d.size_bytes):>8}"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        from svy.ui.printing import render_rich_to_str, resolve_width

        try:
            return render_rich_to_str(self, width=resolve_width(self))
        except Exception:
            return self.__plain_str__()

    # Plain (no ANSI) repr — safe in logs; use print() / str() for the rich
    # table.
    def __repr__(self) -> str:
        return self.__plain_str__()
