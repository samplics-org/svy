# src/svy/sampling/base.py
"""
Sampling facade: each method runs its module-level function on a fork of the sample.

Module map
----------
_helpers.py     _psu_list, _apply_order, edge-case warning guards
_group_keys.py  _build_group_keys, _normalize_n_for_groups, _compute_pop_sizes
srs.py          srs() + _srs_writeback, _ensure_row_index, _apply_where
pps.py          pps_sys/wr/brewer/murphy/rs() + _pps() + _pps_writeback
multistage.py   add_stage()
stages.py       multistage() + Stage
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence, overload

from svy.core.types import Category, WhereArg
from svy.errors import SelectionError
from svy.errors._api import guided_getattr
from svy.sampling.multistage import add_stage as _add_stage
from svy.sampling.pps import pps_brewer as _pps_brewer
from svy.sampling.pps import pps_murphy as _pps_murphy
from svy.sampling.pps import pps_rs as _pps_rs
from svy.sampling.pps import pps_sys as _pps_sys
from svy.sampling.pps import pps_wr as _pps_wr
from svy.sampling.srs import srs as _srs
from svy.sampling.stages import Stage
from svy.sampling.stages import multistage as _multistage
from svy.utils.random_state import RandomState


if TYPE_CHECKING:
    import polars as pl

    from svy.core.sample import Sample


class Sampling:
    __getattr__ = guided_getattr("Sampling", "sample.sampling")

    def __init__(self, sample: "Sample") -> None:
        self._sample = sample

    def _run(
        self,
        method: str,
        fn: Callable[..., Any],
        *args: Any,
        inplace: bool,
        **kwargs: Any,
    ) -> Any:
        """Run ``fn`` on a fork; with ``inplace=True`` this sample takes on the result."""
        if inplace and kwargs.get("n_draws") is not None:
            raise SelectionError.not_applicable(
                where=f"Sample.sampling.{method}",
                method="inplace=True",
                reason="n_draws returns new samples and leaves this one as it was",
                param="inplace",
                hint="Drop inplace=True, or drop n_draws to draw one sample into this one.",
            )
        work = self._sample._fork()
        try:
            out = fn(work, *args, **kwargs)
        except Exception:
            if inplace:
                self._sample._warnings = work._warnings
            raise
        return self._sample._adopt(out) if inplace else out

    # ------------------------------------------------------------------ #
    # Simple Random Sampling
    # ------------------------------------------------------------------ #

    @overload
    def srs(
        self,
        n: int | Mapping[Category, int],
        *,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        wr: bool = False,
        order_by: str | Sequence[str] | None = None,
        order_type: Literal["ascending", "descending", "random"] = "ascending",
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: None = None,
        inplace: bool = False,
    ) -> "Sample": ...

    @overload
    def srs(
        self,
        n: int | Mapping[Category, int],
        *,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        wr: bool = False,
        order_by: str | Sequence[str] | None = None,
        order_type: Literal["ascending", "descending", "random"] = "ascending",
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int,
        inplace: Literal[False] = False,
    ) -> "list[Sample]": ...

    def srs(
        self,
        n: int | Mapping[Category, int],
        *,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        wr: bool = False,
        order_by: str | Sequence[str] | None = None,
        order_type: Literal["ascending", "descending", "random"] = "ascending",
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int | None = None,
        inplace: bool = False,
    ) -> "Sample | list[Sample]":
        """
        Simple random sample, optionally stratified by stratum x ``by``.

        Parameters
        ----------
        n : int or mapping
            Units per stratum, or per stratum x ``by`` cell. A mapping may be keyed by cell, by
            ``by`` level or by stratum; every key must be given (0 skips one).
        by : str or sequence of str, optional
            Columns that subdivide the design's strata; units are drawn in each stratum x ``by`` cell.
        where : expression or mapping, optional
            Draw only from rows where this holds; the other rows stay in the output with null
            selection columns.
        wr : bool, default False
            With replacement; a unit drawn k times is one row with ``k`` hits.
        order_by : str or sequence of str, optional
            Columns to sort the frame by before drawing.
        order_type : {"ascending", "descending", "random"}, default "ascending"
            Sort direction; ``"random"`` shuffles, within ``order_by`` groups when given.
        prob_name, wgt_name, hit_name : str, optional
            Names of the probability, weight and hit columns (default ``svy_prob_selection``,
            ``svy_sample_weight``, ``svy_number_of_hits``); a name already in the data raises.
        rstate : int, Generator or SeedSequence, optional
            Seed; a Generator advances with each call.
        drop_nulls : bool, default False
            Drop rows missing a value the draw uses (design, ``by`` and ``order_by`` columns);
            otherwise such rows raise.
        n_draws : int, optional
            Draw this many samples and return them as a list, also for 1; draw r equals a single
            call with child r of ``SeedSequence(rstate)``.
        inplace : bool, default False
            Put the drawn sample in this one instead of returning a new one; not with ``n_draws``.

        Returns
        -------
        Sample or list[Sample]
            A new sample (this one with ``inplace=True``) holding the drawn rows with their
            selection columns and its design's ``prob``, ``wgt`` and ``hit`` set; with
            ``n_draws``, a list of new samples.
        """
        return self._run(
            "srs",
            _srs,
            n,
            by=by,
            where=where,
            wr=wr,
            order_by=order_by,
            order_type=order_type,
            prob_name=prob_name,
            wgt_name=wgt_name,
            hit_name=hit_name,
            rstate=rstate,
            drop_nulls=drop_nulls,
            n_draws=n_draws,
            inplace=inplace,
        )

    # ------------------------------------------------------------------ #
    # PPS methods
    # ------------------------------------------------------------------ #

    @overload
    def pps_sys(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        order_by: str | Sequence[str] | None = None,
        order_type: Literal["ascending", "descending", "random"] = "ascending",
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: None = None,
        inplace: bool = False,
    ) -> "Sample": ...

    @overload
    def pps_sys(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        order_by: str | Sequence[str] | None = None,
        order_type: Literal["ascending", "descending", "random"] = "ascending",
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int,
        inplace: Literal[False] = False,
    ) -> "list[Sample]": ...

    def pps_sys(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        order_by: str | Sequence[str] | None = None,
        order_type: Literal["ascending", "descending", "random"] = "ascending",
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int | None = None,
        inplace: bool = False,
    ) -> "Sample | list[Sample]":
        """
        PPS systematic sampling without replacement.

        The size measure is the design's ``mos``. Systematic selection depends on the frame's order (``order_by``).

        Parameters
        ----------
        n : int or mapping
            Units per stratum, or per stratum x ``by`` cell. A mapping may be keyed by cell, by
            ``by`` level or by stratum; every key must be given (0 skips one).
        certainty_threshold : float, optional
            Units whose inclusion probability reaches this, in (0, 1], are taken with certainty,
            and the rest are drawn from what remains. By default none is, and a unit whose
            probability would reach 1 raises.
        by : str or sequence of str, optional
            Columns that subdivide the design's strata; units are drawn in each stratum x ``by`` cell.
        where : expression or mapping, optional
            Draw only from rows where this holds; the other rows stay in the output with null
            selection columns.
        order_by : str or sequence of str, optional
            Columns to sort the frame by before drawing.
        order_type : {"ascending", "descending", "random"}, default "ascending"
            Sort direction; ``"random"`` shuffles, within ``order_by`` groups when given.
        prob_name, wgt_name, hit_name : str, optional
            Names of the probability, weight and hit columns (default ``svy_prob_selection``,
            ``svy_sample_weight``, ``svy_number_of_hits``); a name already in the data raises.
        rstate : int, Generator or SeedSequence, optional
            Seed; a Generator advances with each call.
        drop_nulls : bool, default False
            Drop rows missing a value the draw uses (design, ``by`` and ``order_by`` columns);
            otherwise such rows raise.
        n_draws : int, optional
            Draw this many samples and return them as a list, also for 1; draw r equals a single
            call with child r of ``SeedSequence(rstate)``.
        inplace : bool, default False
            Put the drawn sample in this one instead of returning a new one; not with ``n_draws``.

        Returns
        -------
        Sample or list[Sample]
            A new sample (this one with ``inplace=True``) holding the drawn rows with their
            selection columns and its design's ``prob``, ``wgt`` and ``hit`` set; with
            ``n_draws``, a list of new samples.
        """
        return self._run(
            "pps_sys",
            _pps_sys,
            n,
            certainty_threshold=certainty_threshold,
            by=by,
            where=where,
            order_by=order_by,
            order_type=order_type,
            prob_name=prob_name,
            wgt_name=wgt_name,
            hit_name=hit_name,
            rstate=rstate,
            drop_nulls=drop_nulls,
            n_draws=n_draws,
            inplace=inplace,
        )

    @overload
    def pps_wr(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: None = None,
        inplace: bool = False,
    ) -> "Sample": ...

    @overload
    def pps_wr(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int,
        inplace: Literal[False] = False,
    ) -> "list[Sample]": ...

    def pps_wr(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int | None = None,
        inplace: bool = False,
    ) -> "Sample | list[Sample]":
        """
        PPS sampling with replacement.

        The size measure is the design's ``mos``. A unit drawn k times is one row with ``k`` hits.

        Parameters
        ----------
        n : int or mapping
            Units per stratum, or per stratum x ``by`` cell. A mapping may be keyed by cell, by
            ``by`` level or by stratum; every key must be given (0 skips one).
        certainty_threshold : float, optional
            Not used by this method.
        by : str or sequence of str, optional
            Columns that subdivide the design's strata; units are drawn in each stratum x ``by`` cell.
        where : expression or mapping, optional
            Draw only from rows where this holds; the other rows stay in the output with null
            selection columns.
        prob_name, wgt_name, hit_name : str, optional
            Names of the probability, weight and hit columns (default ``svy_prob_selection``,
            ``svy_sample_weight``, ``svy_number_of_hits``); a name already in the data raises.
        rstate : int, Generator or SeedSequence, optional
            Seed; a Generator advances with each call.
        drop_nulls : bool, default False
            Drop rows missing a value the draw uses (design and ``by`` columns); otherwise such
            rows raise.
        n_draws : int, optional
            Draw this many samples and return them as a list, also for 1; draw r equals a single
            call with child r of ``SeedSequence(rstate)``.
        inplace : bool, default False
            Put the drawn sample in this one instead of returning a new one; not with ``n_draws``.

        Returns
        -------
        Sample or list[Sample]
            A new sample (this one with ``inplace=True``) holding the drawn rows with their
            selection columns and its design's ``prob``, ``wgt`` and ``hit`` set; with
            ``n_draws``, a list of new samples.
        """
        return self._run(
            "pps_wr",
            _pps_wr,
            n,
            certainty_threshold=certainty_threshold,
            by=by,
            where=where,
            prob_name=prob_name,
            wgt_name=wgt_name,
            hit_name=hit_name,
            rstate=rstate,
            drop_nulls=drop_nulls,
            n_draws=n_draws,
            inplace=inplace,
        )

    @overload
    def pps_brewer(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: None = None,
        inplace: bool = False,
    ) -> "Sample": ...

    @overload
    def pps_brewer(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int,
        inplace: Literal[False] = False,
    ) -> "list[Sample]": ...

    def pps_brewer(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int | None = None,
        inplace: bool = False,
    ) -> "Sample | list[Sample]":
        """
        Brewer PPS sampling without replacement.

        The size measure is the design's ``mos``.

        Parameters
        ----------
        n : int or mapping
            Units per stratum, or per stratum x ``by`` cell. A mapping may be keyed by cell, by
            ``by`` level or by stratum; every key must be given (0 skips one).
        certainty_threshold : float, optional
            Units whose inclusion probability reaches this, in (0, 1], are taken with certainty,
            and the rest are drawn from what remains. By default none is, and a unit whose
            probability would reach 1 raises.
        by : str or sequence of str, optional
            Columns that subdivide the design's strata; units are drawn in each stratum x ``by`` cell.
        where : expression or mapping, optional
            Draw only from rows where this holds; the other rows stay in the output with null
            selection columns.
        prob_name, wgt_name, hit_name : str, optional
            Names of the probability, weight and hit columns (default ``svy_prob_selection``,
            ``svy_sample_weight``, ``svy_number_of_hits``); a name already in the data raises.
        rstate : int, Generator or SeedSequence, optional
            Seed; a Generator advances with each call.
        drop_nulls : bool, default False
            Drop rows missing a value the draw uses (design and ``by`` columns); otherwise such
            rows raise.
        n_draws : int, optional
            Draw this many samples and return them as a list, also for 1; draw r equals a single
            call with child r of ``SeedSequence(rstate)``.
        inplace : bool, default False
            Put the drawn sample in this one instead of returning a new one; not with ``n_draws``.

        Returns
        -------
        Sample or list[Sample]
            A new sample (this one with ``inplace=True``) holding the drawn rows with their
            selection columns and its design's ``prob``, ``wgt`` and ``hit`` set; with
            ``n_draws``, a list of new samples.
        """
        return self._run(
            "pps_brewer",
            _pps_brewer,
            n,
            certainty_threshold=certainty_threshold,
            by=by,
            where=where,
            prob_name=prob_name,
            wgt_name=wgt_name,
            hit_name=hit_name,
            rstate=rstate,
            drop_nulls=drop_nulls,
            n_draws=n_draws,
            inplace=inplace,
        )

    @overload
    def pps_murphy(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: None = None,
        inplace: bool = False,
    ) -> "Sample": ...

    @overload
    def pps_murphy(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int,
        inplace: Literal[False] = False,
    ) -> "list[Sample]": ...

    def pps_murphy(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int | None = None,
        inplace: bool = False,
    ) -> "Sample | list[Sample]":
        """
        Murphy PPS sampling without replacement; ``n`` must be 2 per stratum.

        The size measure is the design's ``mos``.

        Parameters
        ----------
        n : int or mapping
            Units per stratum, or per stratum x ``by`` cell. A mapping may be keyed by cell, by
            ``by`` level or by stratum; every key must be given (0 skips one).
        certainty_threshold : float, optional
            Not used by this method.
        by : str or sequence of str, optional
            Columns that subdivide the design's strata; units are drawn in each stratum x ``by`` cell.
        where : expression or mapping, optional
            Draw only from rows where this holds; the other rows stay in the output with null
            selection columns.
        prob_name, wgt_name, hit_name : str, optional
            Names of the probability, weight and hit columns (default ``svy_prob_selection``,
            ``svy_sample_weight``, ``svy_number_of_hits``); a name already in the data raises.
        rstate : int, Generator or SeedSequence, optional
            Seed; a Generator advances with each call.
        drop_nulls : bool, default False
            Drop rows missing a value the draw uses (design and ``by`` columns); otherwise such
            rows raise.
        n_draws : int, optional
            Draw this many samples and return them as a list, also for 1; draw r equals a single
            call with child r of ``SeedSequence(rstate)``.
        inplace : bool, default False
            Put the drawn sample in this one instead of returning a new one; not with ``n_draws``.

        Returns
        -------
        Sample or list[Sample]
            A new sample (this one with ``inplace=True``) holding the drawn rows with their
            selection columns and its design's ``prob``, ``wgt`` and ``hit`` set; with
            ``n_draws``, a list of new samples.
        """
        return self._run(
            "pps_murphy",
            _pps_murphy,
            n,
            certainty_threshold=certainty_threshold,
            by=by,
            where=where,
            prob_name=prob_name,
            wgt_name=wgt_name,
            hit_name=hit_name,
            rstate=rstate,
            drop_nulls=drop_nulls,
            n_draws=n_draws,
            inplace=inplace,
        )

    @overload
    def pps_rs(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: None = None,
        inplace: bool = False,
    ) -> "Sample": ...

    @overload
    def pps_rs(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int,
        inplace: Literal[False] = False,
    ) -> "list[Sample]": ...

    def pps_rs(
        self,
        n: int | Mapping[Category, int],
        *,
        certainty_threshold: float | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        prob_name: str | None = None,
        wgt_name: str | None = None,
        hit_name: str | None = None,
        rstate: RandomState = None,
        drop_nulls: bool = False,
        n_draws: int | None = None,
        inplace: bool = False,
    ) -> "Sample | list[Sample]":
        """
        Rao-Sampford (rejective) PPS sampling without replacement.

        The size measure is the design's ``mos``.

        Parameters
        ----------
        n : int or mapping
            Units per stratum, or per stratum x ``by`` cell. A mapping may be keyed by cell, by
            ``by`` level or by stratum; every key must be given (0 skips one).
        certainty_threshold : float, optional
            Units whose inclusion probability reaches this, in (0, 1], are taken with certainty,
            and the rest are drawn from what remains. By default none is, and a unit whose
            probability would reach 1 raises.
        by : str or sequence of str, optional
            Columns that subdivide the design's strata; units are drawn in each stratum x ``by`` cell.
        where : expression or mapping, optional
            Draw only from rows where this holds; the other rows stay in the output with null
            selection columns.
        prob_name, wgt_name, hit_name : str, optional
            Names of the probability, weight and hit columns (default ``svy_prob_selection``,
            ``svy_sample_weight``, ``svy_number_of_hits``); a name already in the data raises.
        rstate : int, Generator or SeedSequence, optional
            Seed; a Generator advances with each call.
        drop_nulls : bool, default False
            Drop rows missing a value the draw uses (design and ``by`` columns); otherwise such
            rows raise.
        n_draws : int, optional
            Draw this many samples and return them as a list, also for 1; draw r equals a single
            call with child r of ``SeedSequence(rstate)``.
        inplace : bool, default False
            Put the drawn sample in this one instead of returning a new one; not with ``n_draws``.

        Returns
        -------
        Sample or list[Sample]
            A new sample (this one with ``inplace=True``) holding the drawn rows with their
            selection columns and its design's ``prob``, ``wgt`` and ``hit`` set; with
            ``n_draws``, a list of new samples.
        """
        return self._run(
            "pps_rs",
            _pps_rs,
            n,
            certainty_threshold=certainty_threshold,
            by=by,
            where=where,
            prob_name=prob_name,
            wgt_name=wgt_name,
            hit_name=hit_name,
            rstate=rstate,
            drop_nulls=drop_nulls,
            n_draws=n_draws,
            inplace=inplace,
        )

    # ------------------------------------------------------------------ #
    # Multi-stage
    # ------------------------------------------------------------------ #

    def multistage(
        self,
        stages: Sequence[Stage],
        *,
        rstate: RandomState = None,
        inplace: bool = False,
    ) -> "Sample":
        """
        Draw several stages in one call, each within the units selected at the stage before.

        For a frame with one row per final unit and every stage's id columns (a register).
        Stage 1 is stratified by the design's strata; each later stage draws within every
        selected parent. ``add_stage`` stays the tool when later frames are listed in the field.

        Parameters
        ----------
        stages : sequence of svy.sampling.Stage
            The stages, in order.
        rstate : int, Generator or SeedSequence, optional
            Seed; one stream drives every stage in order.
        inplace : bool, default False
            Put the drawn sample in this one instead of returning a new one.

        Returns
        -------
        Sample
            A new sample (this one with ``inplace=True``) holding the rows of the selected final
            units with ``svy_prob_selection_stage{k}`` / ``svy_sample_weight_stage{k}`` (given the
            stage before) and their products ``svy_prob_selection`` / ``svy_sample_weight``; its
            design gets ``psu`` = the stage-1 unit, ``ssu`` = the stage-2 unit, ``prob`` and
            ``wgt``.

        Examples
        --------
        >>> from svy.sampling import Stage
        >>> sample.sampling.multistage(
        ...     [Stage("district", n=3), Stage("ea", n=2, mos="hh"), Stage(None, n=12)],
        ...     rstate=1,
        ... )
        """
        return self._run("multistage", _multistage, stages, rstate=rstate, inplace=inplace)

    def add_stage(
        self,
        next_stage: "pl.DataFrame | pl.LazyFrame | Sample",
        *,
        prob_name: str | None = None,
        wgt_name: str | None = None,
    ) -> "Sample":
        """Chain a second-stage frame or selected sample onto the current stage."""
        return _add_stage(self._sample, next_stage, prob_name=prob_name, wgt_name=wgt_name)
