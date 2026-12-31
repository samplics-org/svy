"""Several results of one kind, from one call given several variables, probabilities or terms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Iterator, Self, Sequence, TypeVar

import polars as pl

from svy.errors import Code, SvyWarning
from svy.errors._api import UnknownNameError, guided_getattr
from svy.ui.printing import render_rich_to_str, resolve_width
from svy.utils.experimental import experimental


if TYPE_CHECKING:
    import numpy as np

    from matplotlib.axes import Axes


T = TypeVar("T")


class ResultList(list[T]):
    """Results of one kind, from a call given several variables, probabilities or terms.

    A ``list``: indexing, iteration and ``len()`` work as on any list.
    """

    __getattr__ = guided_getattr("ResultList", "ResultList")

    __slots__ = ()

    # A member kind may define `_stack_frame(members, **options)`, `_stack_view(members)`
    # and `_plot_all(members, **options)`.
    def _hook(self, name: str) -> Callable[..., Any] | None:
        return getattr(type(self[0]), name, None) if self else None

    def to_polars(self, **options: Any) -> pl.DataFrame:
        """The members' frames stacked; a column one member lacks is null in the others' rows."""
        stack = self._hook("_stack_frame")
        if stack is not None:
            return stack(list(self), **options)
        frames = [m.to_polars(**options) for m in self]  # type: ignore[attr-defined]
        return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()

    @experimental
    def plot(
        self,
        *,
        level: Any = None,
        rows: str | None = None,
        facet: str | None = None,
        group: str | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | Sequence[Axes] | np.ndarray | None = None,
    ) -> Axes | np.ndarray:
        """The list's estimates or margins in one chart, as ``plot()`` on one of them draws it."""
        plot_all = self._hook("_plot_all")
        if plot_all is None:
            kind = type(self[0]).__name__ if self else "no results"
            raise UnknownNameError(
                title="This list has no chart of its own",
                detail=f"plot() draws a list of estimates or margins; this one holds {kind}.",
                code=Code.UNKNOWN_NAME,
                where="ResultList.plot",
                got=kind,
            )
        return plot_all(
            list(self),
            level=level,
            rows=rows,
            facet=facet,
            group=group,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
        )

    def _view(self) -> Any:
        view = self._hook("_stack_view")
        return None if view is None else view(list(self))

    def __rich_console__(self, console: Any, options: Any) -> Iterator[Any]:
        view = self._view()
        if view is None:
            yield from self
        else:
            yield view

    def __plain_str__(self) -> str:
        view = self._view()
        if view is not None:
            return view.__plain_str__()
        return "\n\n".join(m.__plain_str__() for m in self)  # type: ignore[attr-defined]

    def __str__(self) -> str:
        if not self:
            return "[]"
        try:
            return render_rich_to_str(self, width=resolve_width(self[0]))
        except Exception:
            return self.__plain_str__()

    # print([...]) and the REPL both reach for a list's repr.
    __repr__ = __str__

    def _add_findings(self, found: Sequence[SvyWarning]) -> Self:
        return type(self)(m._add_findings(found) for m in self)  # type: ignore[attr-defined]
