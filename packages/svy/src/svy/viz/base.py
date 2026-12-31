# svy/viz/base.py
"""``sample.viz``: charts of the sample itself, which no result holds."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from svy.utils.experimental import experimental


if TYPE_CHECKING:
    import numpy as np

    from matplotlib.axes import Axes

    from svy.core.sample import Sample


class Viz:
    """Charts of a sample's selection, weights and waves. Results draw themselves, e.g. ``estimate.plot()``."""

    def __init__(self, sample: Sample) -> None:
        self._sample = sample

    @experimental
    def weights(
        self,
        wgts: str | Sequence[str] | None = None,
        *,
        relative: bool = False,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | Sequence[Axes] | np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Draw how the weights are distributed after each adjustment.

        One panel per weight, on the same axis, with its Kish design effect and
        effective sample size, over the rows the sample has now. Zero weights
        are counted, not drawn. Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        wgts : str | Sequence[str] | None
            The weight columns. By default the current weight and those it was
            made from, first to last.
        relative : bool
            Divide each weight by its mean, to compare weights on different
            scales, as after ``normalize()``.
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | sequence of Axes | None
            Where to draw: one ``Axes`` per weight. None makes a new figure.

        Returns
        -------
        np.ndarray
            The ``Axes``, one per weight.
        """
        from svy.viz._weights import draw_weights

        return draw_weights(
            self._sample,
            wgts=wgts,
            relative=relative,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="Sample.viz.weights",
        )

    @experimental
    def factors(
        self,
        wgt: str | None = None,
        *,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """
        Draw the factors one adjustment multiplied the weights by.

        A dashed line marks 1, no change. Units set to zero are counted, not
        drawn. Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        wgt : str | None
            The weight the adjustment made. By default the current one.
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | None
            Where to draw. None makes a new figure.
        """
        from svy.viz._weights import draw_factors

        return draw_factors(
            self._sample,
            wgt=wgt,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="Sample.viz.factors",
        )

    @experimental
    def trimming(
        self,
        wgt: str | None = None,
        *,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | Sequence[Axes] | np.ndarray | None = None,
    ) -> Axes | np.ndarray:
        """
        Draw each weight before and after ``trim()``, with the bounds it used.

        Weights on the diagonal did not change; those just above it took a
        share of what was trimmed. Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        wgt : str | None
            The weight ``trim()`` made. By default the last one.
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | sequence of Axes | None
            Where to draw: one ``Axes`` per panel. None makes a new figure.

        Returns
        -------
        Axes | np.ndarray
            The ``Axes``, or an array of them, one per domain, after ``trim(by=...)``.
        """
        from svy.viz._weights import draw_trimming

        return draw_trimming(
            self._sample,
            wgt=wgt,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="Sample.viz.trimming",
        )

    @experimental
    def retention(
        self,
        *,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """
        Draw the share of a panel's cases that are still there at each wave.

        A case is there when it has a row in the wave, whatever its weight.
        Cases that joined at different waves are separate lines. Shares are of
        cases, unweighted. Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | None
            Where to draw. None makes a new figure.
        """
        from svy.viz._panel import draw_retention

        return draw_retention(
            self._sample,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="Sample.viz.retention",
        )

    @experimental
    def selection(
        self,
        *,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """
        Draw each unit's selection probability against its measure of size.

        A thin line joins the units of a stratum drawn by chance, and another
        those taken with certainty. The first is straight and points at zero
        when the probability follows the size. Needs matplotlib:
        ``pip install "svy[viz]"``.

        Parameters
        ----------
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | None
            Where to draw. None makes a new figure.
        """
        from svy.viz._selection import draw_selection

        return draw_selection(
            self._sample,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            ax=ax,
            where="Sample.viz.selection",
        )
