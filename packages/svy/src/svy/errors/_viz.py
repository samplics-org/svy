# svy/errors/_viz.py
"""Charts: ``svy.viz`` and the ``plot()`` methods."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Sequence

from ._base import SvyError
from ._codes import Code


@dataclass(eq=False)
class VizError(SvyError):
    _DEFAULT_CODE: ClassVar[str] = Code.VIZ_ERROR

    @classmethod
    def unavailable(cls, *, where: str) -> VizError:
        return cls.ImportError(
            title="Charts unavailable",
            detail="Charts need the optional 'matplotlib' package, which is not installed.",
            code=Code.VIZ_UNAVAILABLE,
            where=where,
            hint='Install it with pip install "svy[viz]".',
        )

    @classmethod
    def unassigned(
        cls,
        *,
        where: str,
        columns: Sequence[str],
        assigned: str,
        places: str = "three variables: rows=, facet= and group=",
        function: str = "estimates",
    ) -> VizError:
        return cls.ValueError(
            title="Too many variables for one chart",
            detail=f"No place is left for {', '.join(map(repr, columns))}; the chart has {assigned}.",
            code=Code.PLOT_COLUMNS_UNASSIGNED,
            where=where,
            got=list(columns),
            hint=f"A chart shows {places}. Estimate by fewer, "
            "or filter result.to_polars() to one level, drop its column, and pass the frame "
            f"to svy.viz.{function}().",
        )

    @classmethod
    def overlapping(
        cls,
        *,
        where: str,
        differ: Sequence[str],
        places: Sequence[str] = ("rows", "facet", "group"),
        mapping: bool = False,
    ) -> VizError:
        *others, last = [f"{p}=" for p in places]
        if differ:
            detail = f"Some estimates would be drawn in one place; they differ in {', '.join(map(repr, differ))}."
            hint = f"Tell them apart with {', '.join(others)} or {last}, e.g. {last}{differ[0]!r}."
        elif mapping:
            detail = "Some estimates would be drawn in one place, and no column tells them apart."
            hint = (
                "Pass a mapping that names each result, "
                "e.g. svy.viz.estimates({'First': a, 'Second': b})."
            )
        else:
            detail = "Some estimates would be drawn in one place, and no column tells them apart."
            hint = f"Add a column that names each source and pass it as {last}."
        return cls.ValueError(
            title="Estimates would overlap",
            detail=detail,
            code=Code.PLOT_ESTIMATES_OVERLAP,
            where=where,
            hint=hint,
        )

    @classmethod
    def level_missing(cls, *, where: str, column: str) -> VizError:
        return cls.ValueError(
            title="Estimates of different kinds in one chart",
            detail=f"Some estimates have no level of '{column}'.",
            code=Code.PLOT_LEVEL_MISSING,
            where=where,
            got=column,
            hint="Chart estimates by the same variables together; for the others, draw each "
            "one on its own axes with ax=.",
        )

    @classmethod
    def too_many_groups(
        cls,
        *,
        where: str,
        column: str,
        n: int,
        limit: int,
        param: str = "group",
        hint: str | None = None,
    ) -> VizError:
        return cls.ValueError(
            title="Too many groups to tell apart",
            detail=f"'{column}' has {n} levels; colors and markers separate at most {limit}.",
            code=Code.PLOT_TOO_MANY_GROUPS,
            where=where,
            param=param,
            got=n,
            hint=hint or f"Put it elsewhere: rows={column!r} or facet={column!r}.",
        )

    @classmethod
    def selection_missing(cls, *, where: str, role: str) -> VizError:
        return cls.ValueError(
            title="No selection to chart",
            detail=f"The design names no {role} column in the data.",
            code=Code.PLOT_SELECTION_MISSING,
            where=where,
            hint="Chart a sample drawn with a pps_* method of sample.sampling, "
            "or set mos= and prob= on the Design.",
        )

    @classmethod
    def panel_missing(cls, *, where: str) -> VizError:
        return cls.ValueError(
            title="No panel to chart",
            detail="The design does not say which rows are one case, or their wave.",
            code=Code.PLOT_PANEL_MISSING,
            where=where,
            hint="Set case_id= and wave= on the Design.",
        )

    @classmethod
    def adjustment_missing(cls, *, where: str, detail: str, hint: str) -> VizError:
        return cls.ValueError(
            title="No weight adjustment to chart",
            detail=detail,
            code=Code.PLOT_ADJUSTMENT_MISSING,
            where=where,
            hint=hint,
        )
