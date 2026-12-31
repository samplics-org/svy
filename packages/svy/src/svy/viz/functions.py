# svy/viz/functions.py
"""Charts of several results, or of a frame of results, and how every chart looks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import polars as pl

from svy.core.types import _MISSING, _MissingType
from svy.utils.experimental import experimental
from svy.viz._estimates import draw_estimates, draw_trend
from svy.viz._likert import draw_likert
from svy.viz._options import update_options
from svy.viz._reliability import draw_reliability


if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from svy.estimation.estimate import Estimate
    from svy.size.base import SampleSize


@experimental
def estimates(
    data: Estimate | Sequence[Estimate] | Mapping[str, Estimate] | pl.DataFrame,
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
    """
    Estimates as dots with their confidence intervals as lines.

    Parameters
    ----------
    data : Estimate | sequence or mapping of Estimate | pl.DataFrame
        One result, several by the same variables, a mapping of names to
        results, or a frame with the columns of ``Estimate.to_polars()``:
        ``est``, ``lci``, ``uci``, and a column per variable.
    level : Any
        One category of a proportion to draw, by code or label. None draws
        every category.
    rows, facet, group : str | None
        The variable down the axis, across panels, and by color. By default
        several outcomes (``y_var``) are panels, the first domain is the rows,
        and named results (``result``), the categories, or the second domain
        are the colors. Proportions of several variables have their categories
        under ``level``.
    title, xlabel, ylabel : str | None
        Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
    ax : Axes | sequence of Axes | None
        Where to draw: one ``Axes`` per panel. None makes a new figure.

    Returns
    -------
    Axes | np.ndarray
        The ``Axes``, or an array of them, one per panel, with ``facet``.
    """
    return draw_estimates(
        data,
        level=level,
        rows=rows,
        facet=facet,
        group=group,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        ax=ax,
        where="viz.estimates",
    )


@experimental
def reliability(
    data: Estimate | Sequence[Estimate] | pl.DataFrame,
    *,
    caution: float | None = None,
    suppress: float | None = None,
    facet: str | None = None,
    group: str | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Axes | Sequence[Axes] | np.ndarray | None = None,
) -> Axes | np.ndarray:
    """
    The coefficient of variation (CV) of each estimate against its size.

    A CV above 100% is drawn at the top edge with its value beside it. Names go
    where there is room, least reliable first; past 20 estimates in a panel,
    only those above a cut-off are named.

    Parameters
    ----------
    data : Estimate | sequence of Estimate | pl.DataFrame
        One result, several by the same variables, or a frame with the columns
        of ``Estimate.to_polars()``: ``est``, ``cv``, and a column per variable.
    caution, suppress : float | None
        Your publication rule: the CV, as a fraction, above which an estimate
        needs a caution, and above which it is not published. svy sets none.
    facet, group : str | None
        The variable across panels, and by color. By default several outcomes
        are panels.
    title, xlabel, ylabel : str | None
        Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
    ax : Axes | sequence of Axes | None
        Where to draw: one ``Axes`` per panel. None makes a new figure.

    Returns
    -------
    Axes | np.ndarray
        The ``Axes``, or an array of them, one per panel, with ``facet``.
    """
    return draw_reliability(
        data,
        caution=caution,
        suppress=suppress,
        facet=facet,
        group=group,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        ax=ax,
        where="viz.reliability",
    )


@experimental
def likert(
    data: Estimate | Sequence[Estimate] | pl.DataFrame,
    *,
    neutral: str | float | None = "auto",
    rows: str | None = None,
    facet: str | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Axes | Sequence[Axes] | np.ndarray | None = None,
) -> Axes | np.ndarray:
    """
    The answers to questions of one scale, as stacked bars around its center.

    The axis title names the center. "Don't know" and the like count as part
    of the scale: leave them out of the estimates if they are not.

    Parameters
    ----------
    data : Estimate | sequence of Estimate | pl.DataFrame
        The proportions of one question, of several with the same answers, or
        a frame with the columns of ``Estimate.to_polars()``, its rows in the
        order of the scale.
    neutral : str | float | None
        The code or label of the category the bars are centered on. By default
        the middle one of an odd number; an even number is split in half. None
        says that no category is neutral.
    rows, facet : str | None
        The variable down the axis, and across panels. By default several
        questions (``y_var``) or the first domain are the rows.
    title, xlabel, ylabel : str | None
        Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
    ax : Axes | sequence of Axes | None
        Where to draw: one ``Axes`` per panel. None makes a new figure.

    Returns
    -------
    Axes | np.ndarray
        The ``Axes``, or an array of them, one per panel, with ``facet``.
    """
    return draw_likert(
        data,
        neutral=neutral,
        rows=rows,
        facet=facet,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        ax=ax,
        where="viz.likert",
    )


@experimental
def trend(
    data: Estimate | Sequence[Estimate] | pl.DataFrame,
    across: str | None = None,
    *,
    level: Any = None,
    facet: str | None = None,
    group: str | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Axes | Sequence[Axes] | np.ndarray | None = None,
) -> Axes | np.ndarray:
    """
    Estimates by wave or year as a line, with their intervals as a band.

    Parameters
    ----------
    data : Estimate | sequence of Estimate | pl.DataFrame
        One result, several by the same variables, or a frame with the columns
        of ``Estimate.to_polars()``: ``est``, ``lci``, ``uci``, and a column
        per variable.
    across : str | None
        The variable the line runs across, by default the first domain.
        Numbers and dates keep their distances; other levels are evenly
        spaced, in the order of the estimates.
    level : Any
        One category of a proportion to draw, by code or label. None draws
        every category.
    facet, group : str | None
        The variable across panels, and by color.
    title, xlabel, ylabel : str | None
        Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
    ax : Axes | sequence of Axes | None
        Where to draw: one ``Axes`` per panel. None makes a new figure.

    Returns
    -------
    Axes | np.ndarray
        The ``Axes``, or an array of them, one per panel, with ``facet``.
    """
    return draw_trend(
        data,
        across=across,
        level=level,
        facet=facet,
        group=group,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        ax=ax,
        where="viz.trend",
    )


@experimental
def allocations(
    data: Mapping[str, SampleSize],
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """
    The sample size of each stratum under several allocations, side by side.

    Parameters
    ----------
    data : mapping of str to SampleSize
        ``allocate()`` results of the same strata, by the name to show.
    title, xlabel, ylabel : str | None
        Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
    ax : Axes | None
        Where to draw. None makes a new figure.
    """
    from svy.viz._size import draw_allocations

    return draw_allocations(
        data, title=title, xlabel=xlabel, ylabel=ylabel, ax=ax, where="viz.allocations"
    )


@experimental
def set_options(
    *,
    width: float | None | _MissingType = _MISSING,
    colors: str | Sequence[str] | None | _MissingType = _MISSING,
) -> None:
    """
    Set how every svy chart looks; only the options passed change, and None restores one.

    Fonts and resolution follow matplotlib's own settings, and labels follow
    ``svy.set_print_options(use_labels=)``.

    Parameters
    ----------
    width : float | None
        Inches across a new figure, its legend included; a figure passed with
        ``ax=`` keeps its size. None: what each chart needs.
    colors : str | Sequence[str] | None
        Hex codes or color names, in the order groups take them. svy's own
        follow when a chart has more groups. None: svy's own.
    """
    update_options(width=width, colors=colors, where="viz.set_options")
