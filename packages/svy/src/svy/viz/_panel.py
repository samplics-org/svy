# svy/viz/_panel.py
"""The chart behind ``sample.viz.retention()``."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, cast

import polars as pl

from svy.errors import VizError
from svy.viz._across import name_places, places
from svy.viz._facet import check_labels, given_panels, set_axis_labels, set_chart_title
from svy.viz._intervals import as_percent
from svy.viz._options import figure_width, palette, sample_labels
from svy.viz._style import COLORS, MARKERS, SURFACE, load_pyplot, rc_params


if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from svy.core.sample import Sample


def draw_retention(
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
    design = sample._design
    if not design.is_panel:
        raise VizError.panel_missing(where=where)
    wave = cast(str, design.wave)
    kept = _retention(cast(pl.DataFrame, sample._data), _names(design.case_id), wave)
    waves = kept["wave"].unique().sort().to_list()
    joined = kept["joined"].unique().sort().to_list()
    if len(joined) > len(COLORS):
        raise VizError.too_many_groups(
            where=where, column=f"first {wave}", n=len(joined), limit=len(COLORS)
        )
    title_x, labels_map = sample_labels(sample, wave)
    texts = [str(labels_map.get(w, w)) for w in waves]
    at = dict(zip(waves, places(waves)))

    created = ax is None
    with plt.rc_context({**rc_params(), "axes.grid.axis": "y"}) if created else nullcontext():
        if created:
            _, a = plt.subplots(figsize=(figure_width(), 3.6), layout="constrained")
        else:
            a = given_panels(ax, 1, where=where)[0]
        for k, first in enumerate(joined):
            mine = kept.filter(pl.col("joined") == first).sort("wave")
            x, share = [at[w] for w in mine["wave"]], mine["share"].to_list()
            a.plot(
                x,
                share,
                color=palette()[k],
                linewidth=1.5,
                marker=MARKERS[k],
                markersize=6,
                markeredgecolor=SURFACE,
                markeredgewidth=0.8,
                label=f"{labels_map.get(first, first)} ({mine['n'][0]:,} cases)",
                zorder=3,
            )
            if len(joined) == 1:
                for xi, yi, n in zip(x, share, mine["n"]):
                    a.annotate(
                        f"{n:,}",
                        (xi, yi),
                        xytext=(0, 7),
                        textcoords="offset points",
                        ha="center",
                        fontsize="small",
                    )
        name_places(a, [at[w] for w in waves], texts)
        a.set_ylim(0, 1.1)
        a.set_yticks([0, 0.25, 0.5, 0.75, 1])
        a.yaxis.set_major_formatter(as_percent)
        set_axis_labels(
            [a],
            xlabel=title_x,
            ylabel="Share of cases still there",
            labels=labels,
            created=created,
        )
        if len(joined) > 1:
            beside = {"loc": "upper left", "bbox_to_anchor": (1.0, 1.0)} if created else {}
            a.legend(title="Joined at", alignment="left", **beside)
        set_chart_title([a], labels, created=created)
    return a


def _names(case_id: str | tuple[str, ...] | None) -> list[str]:
    return [case_id] if isinstance(case_id, str) else list(case_id or ())


def _retention(data: pl.DataFrame, case_id: list[str], wave: str) -> pl.DataFrame:
    """Per wave a case joined at and each wave since: the cases there and their share."""
    ids = [f"id{i}" for i in range(len(case_id))]
    seen = (
        data.select(**dict(zip(ids, map(pl.col, case_id))), wave=pl.col(wave))
        .drop_nulls()
        .unique()
        .with_columns(joined=pl.col("wave").min().over(ids))
    )
    counts = seen.group_by("joined", "wave").len("n")
    grid = seen.select("joined").unique().join(seen.select("wave").unique(), how="cross")
    return (
        grid.filter(pl.col("wave") >= pl.col("joined"))
        .join(counts, on=["joined", "wave"], how="left")
        .with_columns(pl.col("n").fill_null(0))
        .sort("joined", "wave")
        .with_columns(share=pl.col("n") / pl.col("n").first().over("joined"))
    )
