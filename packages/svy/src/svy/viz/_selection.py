# svy/viz/_selection.py
"""The chart behind ``sample.viz.selection()``."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl

from svy.core.constants import SVY_CERTAINTY
from svy.errors import VizError
from svy.viz._facet import check_labels, fact_line, given_panels, set_axis_labels, set_chart_title
from svy.viz._intervals import as_number, as_percent
from svy.viz._options import figure_width, palette
from svy.viz._style import MARKERS, REFERENCE, SURFACE, load_pyplot, rc_params


if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from svy.core.sample import Sample


def draw_selection(
    sample: Sample,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Axes:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    data, design = cast(pl.DataFrame, sample._data), sample._design
    for role, name in (("measure of size", design.mos), ("selection probability", design.prob)):
        if name is None or name not in data.columns:
            raise VizError.selection_missing(where=where, role=role)
    mos_name, prob_name = cast(str, design.mos), cast(str, design.prob)
    mos, prob = (
        data[c].cast(pl.Float64).fill_null(float("nan")).to_numpy() for c in (mos_name, prob_name)
    )
    certain = (
        data[SVY_CERTAINTY].fill_null(False).to_numpy()
        if SVY_CERTAINTY in data.columns
        else prob >= 1
    )
    known = np.isfinite(mos) & np.isfinite(prob)

    created = ax is None
    with plt.rc_context({**rc_params(), "axes.grid.axis": "both"}) if created else nullcontext():
        from svy.viz._ticks import FittingLocator

        if created:
            _, a = plt.subplots(figsize=(figure_width(), 3.8), layout="constrained")
        else:
            a = given_panels(ax, 1, where=where)[0]
        for rows in _strata(data, design.stratum):
            rows = rows[known[rows]]
            rows = rows[np.argsort(mos[rows], kind="stable")]
            # Apart: a line from one kind to the other would show a slope no unit has.
            for part in (rows[~certain[rows]], rows[certain[rows]]):
                if part.size > 1:
                    a.plot(
                        mos[part], prob[part], color=REFERENCE, linewidth=0.8, alpha=0.6, zorder=1
                    )
        kinds = ((~certain, "Selected by chance"), (certain, "Taken with certainty"))
        for k, (mine, label) in enumerate(kinds):
            rows = mine & known
            if not rows.any():
                continue
            a.plot(
                mos[rows],
                prob[rows],
                linestyle="none",
                marker=MARKERS[k],
                markersize=6,
                markerfacecolor=palette()[k],
                markeredgecolor=SURFACE,
                markeredgewidth=0.6,
                label=label,
                zorder=3,
            )
        facts = [f"{known.sum():,} units"]
        if (known & certain).any():
            facts.append(f"{(known & certain).sum():,} taken with certainty")
            a.legend(**({"loc": "upper left", "bbox_to_anchor": (1.0, 1.0)} if created else {}))
        if not known.all():
            facts.append(f"{(~known).sum():,} without a size or probability")
        a.set_title(fact_line(facts, created=created))
        a.set_xlim(left=0)
        a.set_ylim(bottom=0)
        set_axis_labels(
            [a],
            xlabel=f"Measure of size ({mos_name})",
            ylabel="Selection probability",
            labels=labels,
            created=created,
        )
        a.xaxis.set_major_formatter(as_number)
        a.yaxis.set_major_formatter(as_percent)
        if created:
            a.xaxis.set_major_locator(FittingLocator(6))
        set_chart_title([a], labels, created=created)
    return a


def _strata(data: pl.DataFrame, stratum: str | tuple[str, ...] | None) -> list[np.ndarray]:
    """The rows of each stratum the units were selected in."""
    if stratum is None:
        return [np.arange(data.height)]
    by = [stratum] if isinstance(stratum, str) else list(stratum)
    rows = data.select(by).with_row_index("__row__").group_by(by, maintain_order=True)
    return [part["__row__"].to_numpy() for _, part in rows]
