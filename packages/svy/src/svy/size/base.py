# src/svy/size/base.py
"""SampleSize: each goal returns a new SampleSize holding its sizes and the inputs it was given."""

from __future__ import annotations

import copy
import logging

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import msgspec
import polars as pl

from svy.core.enumerations import PopParam
from svy.core.types import DomainScalarMap, Number
from svy.size._frames import check_group_labels, sample_size_frame, settings, stratum_label
from svy.size.allocation_goals import AllocationMethod
from svy.size.allocation_goals import allocate as _allocate
from svy.size.comparison_goals import compare_means as _compare_means
from svy.size.comparison_goals import compare_props as _compare_props
from svy.size.estimation_goals import estimate_mean as _estimate_mean
from svy.size.estimation_goals import estimate_prop as _estimate_prop
from svy.size.one_sample_goals import test_mean as _test_mean
from svy.size.one_sample_goals import test_prop as _test_prop
from svy.size.types import (
    Allocation,
    Size,
    Target,
    TargetAllocation,
    TargetMean,
    TargetProp,
    TargetTestMean,
    TargetTestProp,
    TargetTwoMeans,
    TargetTwoProps,
)
from svy.ui.printing import make_panel, render_plain_table, render_rich_to_str, resolve_width
from svy.utils.experimental import experimental


if TYPE_CHECKING:
    from matplotlib.axes import Axes


log = logging.getLogger(__name__)

_GOALS: dict[type, str] = {
    TargetProp: "estimate_prop",
    TargetMean: "estimate_mean",
    TargetTestProp: "test_prop",
    TargetTestMean: "test_mean",
    TargetTwoProps: "compare_props",
    TargetTwoMeans: "compare_means",
}
_STEPS = ("n0", "n1_deff", "n2_fpc", "n")


def _count(x: object) -> int | tuple[int, int]:
    """Sizes are ceilings already; as integers."""
    if isinstance(x, tuple):
        return (int(x[0]), int(x[1]))
    return int(x)  # type: ignore[call-overload]


def _numbers(steps: dict[str, object]) -> dict[str, object]:
    out: dict[str, object] = {f: float(v) for f, v in steps.items() if f != "n"}  # type: ignore[arg-type]
    out["n"] = int(steps["n"])  # type: ignore[call-overload]
    return out


def _fmt_num(x: object) -> str:
    xf = float(x)  # type: ignore[arg-type]
    xi = round(xf)
    return f"{xi:.0f}" if abs(xf - xi) < 1e-9 else f"{xf:.1f}"


class SampleSize:
    """
    Required sample sizes for survey objectives under simple or stratified designs.

    ``SampleSize()`` is an empty start: each goal method takes all its inputs and returns a
    new ``SampleSize``. Stratification is inferred whenever an input is a dict.

    Examples
    --------
    >>> svy.SampleSize().estimate_prop(p=0.8, moe=0.10, deff=1.5, resp_rate=0.90).n
    >>> svy.SampleSize().estimate_prop(
    ...     p={"r1": 0.8, "r2": 0.6}, moe=0.10, pop_size={"r1": 1000, "r2": 2000}, deff=1.5
    ... ).to_polars()
    """

    _PRINT_PANEL: bool = True
    _PANEL_TITLE: str = "Sample Size"
    _PANEL_BORDER: str = "cyan"
    __slots__ = (
        "_param",
        "_target",
        "_size",
        "_group_labels",
        "_allocation",
        "_allocation_target",
    )

    def __init__(self) -> None:
        self._param: PopParam | None = None
        self._target: Target | None = None
        self._size: Size | list[Size] | None = None
        self._group_labels: list[str] | None = None
        self._allocation: list[Allocation] | None = None
        self._allocation_target: TargetAllocation | None = None

    def _sizes(self) -> list[Size]:
        if self._size is None:
            return []
        return [self._size] if isinstance(self._size, Size) else list(self._size)

    def _labels(self) -> list[str]:
        return self._group_labels or ["group1", "group2"]

    # ---------------- frames -------------------

    def _size_rows(self, *, with_settings: bool) -> list[dict[str, object]]:
        sizes = self._sizes()
        stratified = any(s.stratum is not None for s in sizes)
        fields = msgspec.structs.asdict(self._target) if self._target is not None else {}
        goal = _GOALS.get(type(self._target))
        rows: list[dict[str, object]] = []
        for s in sizes:
            ident: dict[str, object] = {"stratum": stratum_label(s.stratum)} if stratified else {}
            extra: dict[str, object] = {}
            if with_settings:
                extra = {"goal": goal, **settings(fields, s.stratum, frozenset())}
            if isinstance(s.n, tuple):
                for i, label in enumerate(self._labels()):
                    steps = {f: getattr(s, f)[i] for f in _STEPS}
                    rows.append({**ident, "group": label, **_numbers(steps), **extra})
            else:
                steps = {f: getattr(s, f) for f in _STEPS}
                rows.append({**ident, **_numbers(steps), **extra})
        return rows

    def _allocation_rows(self, *, with_settings: bool) -> list[dict[str, object]]:
        allocs = self._allocation or []
        neyman = any(a.sigma is not None for a in allocs)
        extra: dict[str, object] = {}
        if with_settings and self._allocation_target is not None:
            fields = msgspec.structs.asdict(self._allocation_target)
            extra = settings(fields, None, frozenset({"n"}))
        rows = []
        for a in allocs:
            row: dict[str, object] = {
                "stratum": stratum_label(a.stratum),
                "pop_size": float(a.pop_size),
            }
            if neyman:
                row["sigma"] = float(a.sigma)  # type: ignore[arg-type]
            rows.append({**row, "n": a.n, **extra})
        return rows

    def to_polars(self, component: Literal["sizes", "allocation"] | None = None) -> pl.DataFrame:
        """The sizes, or the allocation, as a frame, with every input the goal was given.

        ``component`` defaults to ``"allocation"`` after ``allocate()``, else ``"sizes"``.
        Sizes: ``stratum`` (when stratified) and ``group`` (comparisons) identify a row;
        ``n0``, ``n1_deff``, ``n2_fpc`` and ``n`` are the steps; ``goal`` and the goal's
        inputs follow, a per-stratum input as that stratum's value. Allocation: ``stratum``,
        ``pop_size``, ``sigma`` (Neyman) and ``n``, then the allocation's settings.
        """
        allocation = None
        if self._allocation is not None:
            allocation = self._allocation_rows(with_settings=True)
        return sample_size_frame(self._size_rows(with_settings=True), allocation, component)

    @experimental
    def plot(
        self,
        *,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """
        Draw what other sample sizes would give, or the allocation.

        After ``estimate_*``, the margin of error against the sample size; after
        a test or comparison, the power against it, with the target dashed. The
        marker is this result, and a color is a stratum. After ``allocate()``, a
        bar per stratum. Needs matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | None
            Where to draw. None makes a new figure.
        """
        from svy.viz._size import draw_sample_size

        return draw_sample_size(
            self, title=title, xlabel=xlabel, ylabel=ylabel, ax=ax, where="SampleSize.plot"
        )

    # ---------------- printing -------------------

    def _display(self) -> tuple[list[str], list[list[str]]]:
        if self._allocation is not None:
            rows = self._allocation_rows(with_settings=False)
        else:
            rows = self._size_rows(with_settings=False)
        if not rows:
            return [], []
        headers = list(rows[0])
        text = {"stratum", "group"}
        return headers, [
            [str(r[h]) if h in text else _fmt_num(r[h]) for h in headers] for r in rows
        ]

    def __plain_str__(self) -> str:
        headers, rows = self._display()
        if not rows:
            return "Sample Size\n\n  <no sizes computed>"
        return f"Sample Size\n\n{render_plain_table(headers, rows)}"

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))

    def __repr__(self) -> str:
        if self._allocation is not None and self._allocation_target is not None:
            return (
                f"SampleSize(allocation, strata={len(self._allocation)}, "
                f"n={self._allocation_target.n})"
            )
        sizes = self._sizes()
        stratified = any(s.stratum is not None for s in sizes)
        param = getattr(self._param, "name", None) or "uncomputed"
        return f"SampleSize(stratified={stratified}, strata={len(sizes)}, param={param})"

    def __rich_console__(self, console, options):
        from rich import box
        from rich.table import Table
        from rich.text import Text

        headers, rows = self._display()
        if not rows:
            yield Text(self.__plain_str__())
            return
        table = Table(box=box.SIMPLE_HEAVY, header_style="bold", pad_edge=False, show_edge=True)
        for h in headers:
            if h in ("stratum", "group"):
                table.add_column(h, justify="left")
            else:
                table.add_column(h, justify="right", overflow="fold")
        for r in rows:
            table.add_row(*r)
        yield make_panel([table], title="Sample Size", obj=self, kind="size")

    # ---------- properties ----------

    @property
    def target(self) -> Target | None:
        """The inputs of the goal; of the allocation when there is no goal."""
        return self._target if self._target is not None else self._allocation_target

    @property
    def size(self) -> list[Size]:
        """One ``Size`` per stratum (one, stratum None, when unstratified)."""
        return self._sizes()

    @property
    def allocation(self) -> list[Allocation] | None:
        """The strata of an ``allocate()`` result, one row each; None otherwise."""
        return None if self._allocation is None else list(self._allocation)

    @property
    def n(self) -> int | tuple[int, int] | dict[object, int | tuple[int, int]] | None:
        """The sample size to draw: a number, ``(n1, n2)`` for a comparison, or by stratum.

        Pass it as ``n=`` to ``sample.sampling.srs()``, ``pps_sys()``, etc. Stratum keys are
        those given to the goal (tuples for several stratum columns).
        """
        if self._allocation is not None:
            return {a.stratum: a.n for a in self._allocation}
        sizes = self._sizes()
        if not sizes:
            return None
        if len(sizes) == 1 and sizes[0].stratum is None:
            return _count(sizes[0].n)
        return {s.stratum: _count(s.n) for s in sizes}

    @property
    def param(self) -> PopParam | None:
        return copy.copy(self._param)

    # ---------- delegation methods ----------

    def estimate_prop(
        self,
        p: Number | DomainScalarMap,
        moe: Number | DomainScalarMap,
        *,
        pop_size: Number | DomainScalarMap | None = None,
        method: Literal["wald", "fleiss"] = "wald",
        alpha: Number | DomainScalarMap = 0.05,
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
    ) -> "SampleSize":
        return _estimate_prop(
            SampleSize(),
            p,
            moe,
            pop_size=pop_size,
            method=method,
            alpha=alpha,
            deff=deff,
            resp_rate=resp_rate,
        )

    def estimate_mean(
        self,
        sigma: Number | DomainScalarMap,
        moe: Number | DomainScalarMap,
        *,
        pop_size: Number | DomainScalarMap | None = None,
        alpha: Number | DomainScalarMap = 0.05,
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
    ) -> "SampleSize":
        return _estimate_mean(
            SampleSize(),
            sigma,
            moe,
            pop_size=pop_size,
            alpha=alpha,
            deff=deff,
            resp_rate=resp_rate,
        )

    def compare_props(
        self,
        p1: Number | DomainScalarMap,
        p2: Number | DomainScalarMap,
        *,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        alloc_ratio: Number | DomainScalarMap = 1.0,
        alpha: Number | DomainScalarMap = 0.05,
        power: Number | DomainScalarMap = 0.80,
        var_mode: Literal["alt-props", "pooled-prop", "max-var"] = "alt-props",
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
        rho: Number | DomainScalarMap = 0.0,
        overlap: Number | DomainScalarMap = 0.0,
        group_labels: Sequence[str] | None = None,
    ) -> "SampleSize":
        out = SampleSize()
        if group_labels is not None:
            out._group_labels = check_group_labels(group_labels, where="SampleSize.compare_props")
        return _compare_props(
            out,
            p1,
            p2,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            alloc_ratio=alloc_ratio,
            alpha=alpha,
            power=power,
            var_mode=var_mode,
            deff=deff,
            resp_rate=resp_rate,
            rho=rho,
            overlap=overlap,
        )

    def compare_means(
        self,
        mu1: Number | DomainScalarMap,
        mu2: Number | DomainScalarMap,
        sigma1: Number | DomainScalarMap,
        *,
        sigma2: Number | DomainScalarMap | None = None,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        alloc_ratio: Number | DomainScalarMap = 1.0,
        alpha: Number | DomainScalarMap = 0.05,
        power: Number | DomainScalarMap = 0.80,
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
        rho: Number | DomainScalarMap = 0.0,
        overlap: Number | DomainScalarMap = 0.0,
        group_labels: Sequence[str] | None = None,
    ) -> "SampleSize":
        out = SampleSize()
        if group_labels is not None:
            out._group_labels = check_group_labels(group_labels, where="SampleSize.compare_means")
        return _compare_means(
            out,
            mu1,
            mu2,
            sigma1,
            sigma2=sigma2,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            alloc_ratio=alloc_ratio,
            alpha=alpha,
            power=power,
            deff=deff,
            resp_rate=resp_rate,
            rho=rho,
            overlap=overlap,
        )

    def test_mean(
        self,
        mu0: Number | DomainScalarMap,
        mu1: Number | DomainScalarMap,
        sigma: Number | DomainScalarMap,
        *,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        alpha: Number | DomainScalarMap = 0.05,
        power: Number | DomainScalarMap = 0.80,
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
    ) -> "SampleSize":
        return _test_mean(
            SampleSize(),
            mu0,
            mu1,
            sigma,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            alpha=alpha,
            power=power,
            deff=deff,
            resp_rate=resp_rate,
        )

    def test_prop(
        self,
        p0: Number | DomainScalarMap,
        p1: Number | DomainScalarMap,
        *,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        method: Literal["wald", "score", "arcsine"] = "wald",
        alpha: Number | DomainScalarMap = 0.05,
        power: Number | DomainScalarMap = 0.80,
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
    ) -> "SampleSize":
        return _test_prop(
            SampleSize(),
            p0,
            p1,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            method=method,
            alpha=alpha,
            power=power,
            deff=deff,
            resp_rate=resp_rate,
        )

    def allocate(
        self,
        n: int | None = None,
        *,
        pop_size: Mapping[object, Number],
        method: AllocationMethod = "proportional",
        sigma: Number | Mapping[object, Number] | None = None,
        exponent: Number = 1.0,
        min_n: int = 1,
        cap_at_population: bool = True,
    ) -> "SampleSize":
        """
        Split an overall sample size ``n`` across strata, in a new ``SampleSize`` that keeps
        the goal it was called on.

        Parameters
        ----------
        n : int | None
            Overall sample size. Omitted, it is the n of the goal this
            ``SampleSize`` holds, rounded up:
            ``SampleSize().estimate_mean(...).allocate(pop_size=...)``. That
            goal must give one overall n (scalar inputs, not a comparison).
        pop_size : dict
            ``{stratum: N_h}``: unit counts, or any size totals the split
            should follow (households per stratum for a PPS design). Keys are
            any stratum values, tuples for several stratum columns.
        method : {"proportional", "neyman", "equal"}
            ``n_h`` proportional to ``N_h``, to ``N_h * S_h``, or ``n / H``.
        sigma : number | dict | None
            ``S_h``, each stratum's standard deviation of the target variable
            (Neyman only), e.g. from a previous survey.
        exponent : float
            Proportional to ``N_h ** exponent``; 0.5 is square-root allocation.
        min_n : int
            Minimum per non-empty stratum.
        cap_at_population : bool
            Cap ``n_h`` at ``N_h``, redistributing the surplus.

        Every method rounds by largest remainder, so the strata sum to ``n``.
        ``.n`` gives ``{stratum: n_h}`` for ``srs(n=...)``, ``pps_sys(n=...)``.

        Examples
        --------
        >>> ss = svy.SampleSize().allocate(400, pop_size={"North": 52_000, "South": 31_000})
        >>> ss.n
        {'North': 251, 'South': 149}
        >>> svy.SampleSize().allocate(400, pop_size=N_h, method="neyman", sigma=S_h)
        >>> svy.SampleSize().allocate(400, pop_size=households, exponent=0.5)
        >>> svy.SampleSize().estimate_mean(sigma=12, moe=1.5).allocate(pop_size=N_h)
        """
        out = copy.copy(self)
        return _allocate(
            out,
            n,
            pop_size=pop_size,
            method=method,
            sigma=sigma,
            exponent=exponent,
            min_n=min_n,
            cap_at_population=cap_at_population,
        )
