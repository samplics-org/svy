# src/svy/size/power.py
"""
Power given n: the inverse of the SampleSize goals.

Each goal method answers one question in a new Power; the properties read it back.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import polars as pl

from svy.core.types import DomainScalarMap, Number
from svy.size._frames import check_group_labels, frame, settings, stratum_label
from svy.size.mde_goals import mde_mean as _mde_mean
from svy.size.mde_goals import mde_means as _mde_means
from svy.size.mde_goals import mde_prop as _mde_prop
from svy.size.mde_goals import mde_props as _mde_props
from svy.size.power_compare_goals import power_compare_means as _power_compare_means
from svy.size.power_compare_goals import power_compare_props as _power_compare_props
from svy.size.power_goals import power_test_mean as _power_test_mean
from svy.size.power_goals import power_test_prop as _power_test_prop
from svy.size.types import PowerRow, TargetPower
from svy.ui.printing import make_panel, render_plain_table, render_rich_to_str, resolve_width
from svy.utils.experimental import experimental


if TYPE_CHECKING:
    from matplotlib.axes import Axes


_COLUMNS = ("n", "n_eff", "effect", "power")
_NUMBERS = frozenset(_COLUMNS)


def _fmt(x: float) -> str:
    return f"{x:.4g}"


class Power:
    """
    Power of a test at a given sample size, under simple or stratified designs.

    Like ``SampleSize``, ``Power`` holds no configuration at construction: every goal
    method takes all its parameters, and stratification is inferred from any parameter
    given as a dict. Each goal returns a new ``Power``.

    Examples
    --------
    >>> svy.Power().test_mean(mu0=0, mu1=0.5, sigma=1, n=32).power
    0.8074304
    >>> svy.Power().test_prop(p0=0.5, p1=0.6, n=194, deff=1.5).power
    """

    _PANEL_TITLE: str = "Power"
    __slots__ = ("_target", "_rows", "_group_labels")

    def __init__(self) -> None:
        self._target: TargetPower | None = None
        self._rows: list[PowerRow] = []
        self._group_labels: list[str] | None = None

    # ---------- properties ----------

    @property
    def target(self) -> TargetPower | None:
        return self._target

    @property
    def rows(self) -> list[PowerRow]:
        """One row per stratum (one row, stratum None, when unstratified)."""
        return list(self._rows)

    def _by_stratum(self, field: str) -> Any:
        if not self._rows:
            return None
        if len(self._rows) == 1 and self._rows[0].stratum is None:
            return getattr(self._rows[0], field)
        return {r.stratum: getattr(r, field) for r in self._rows}

    @property
    def power(self) -> float | dict[object, float] | None:
        """The power: a number, or ``{stratum: power}`` when stratified."""
        return self._by_stratum("power")

    @property
    def effect(self) -> Number | dict[object, Number] | None:
        """The signed alt - null the power was computed at."""
        return self._by_stratum("effect")

    @property
    def n(self) -> Number | dict[object, Number] | None:
        """The units selected, as given."""
        return self._by_stratum("n")

    # ---------- goals ----------

    def test_mean(
        self,
        mu0: Number | DomainScalarMap,
        mu1: Number | DomainScalarMap,
        sigma: Number | DomainScalarMap,
        n: Number | DomainScalarMap,
        *,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        alpha: Number | DomainScalarMap = 0.05,
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
    ) -> Power:
        """
        Power of the z test of H0: mu = mu0 when the true mean is mu1.

        ``n`` is the number of units selected: the ``Size.n`` that
        ``SampleSize().test_mean`` returns. Every other parameter means what it means
        there; ``deff``, ``resp_rate`` and ``pop_size`` are undone exactly (no rounding)
        to the SRS-equivalent ``n_eff`` the z formula uses.

        Power is returned whatever the effect: an effect on the null side of a one-sided
        ``alternative`` gets at most ``alpha``. ``"two-sided"`` counts both tails;
        ``"equivalence"`` is the power that both one-sided tests against ``delta`` reject.

        Raises
        ------
        SelectionError
            ``POWER_N_EXCEEDS_POPULATION`` when the respondents (``n * resp_rate``)
            outnumber ``pop_size``.
        """
        return _power_test_mean(
            Power(),
            mu0,
            mu1,
            sigma,
            n,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            alpha=alpha,
            deff=deff,
            resp_rate=resp_rate,
        )

    def test_prop(
        self,
        p0: Number | DomainScalarMap,
        p1: Number | DomainScalarMap,
        n: Number | DomainScalarMap,
        *,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        method: Literal["wald", "score", "arcsine"] = "wald",
        alpha: Number | DomainScalarMap = 0.05,
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
    ) -> Power:
        """
        Power of the test of H0: p = p0 when the true proportion is p1.

        ``method`` is ``'wald'`` (variance under the alternative), ``'score'`` (under
        the null) or ``'arcsine'``, as in ``SampleSize().test_prop``; the rest is as in
        ``test_mean``.

        Raises
        ------
        SelectionError
            ``SIZE_METHOD_MARGIN`` for a margin with ``'score'`` or ``'arcsine'``;
            ``POWER_N_EXCEEDS_POPULATION`` as in ``test_mean``.
        """
        return _power_test_prop(
            Power(),
            p0,
            p1,
            n,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            method=method,
            alpha=alpha,
            deff=deff,
            resp_rate=resp_rate,
        )

    def compare_means(
        self,
        mu1: Number | DomainScalarMap,
        mu2: Number | DomainScalarMap,
        sigma1: Number | DomainScalarMap,
        n: Number | tuple[Number, Number] | DomainScalarMap,
        *,
        sigma2: Number | DomainScalarMap | None = None,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        alloc_ratio: Number | DomainScalarMap = 1.0,
        alpha: Number | DomainScalarMap = 0.05,
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
        rho: Number | DomainScalarMap = 0.0,
        overlap: Number | DomainScalarMap = 0.0,
        group_labels: Sequence[str] | None = None,
    ) -> Power:
        """
        Power of the z test comparing two means, ``epsilon = mu2 - mu1``.

        ``n`` is the size of group 1 and group 2 has ``alloc_ratio * n``, or ``n`` is the
        ``(n1, n2)`` pair that ``SampleSize().compare_means`` returns (then leave
        ``alloc_ratio`` at 1). ``deff``, ``resp_rate`` and ``pop_size`` are one number for
        both groups or a ``(group 1, group 2)`` pair. ``sigma2=None`` assumes equal
        variances. ``rho`` and ``overlap`` are as in ``SampleSize.compare_means``. The rest
        is as in ``test_mean``.

        Raises
        ------
        SelectionError
            ``POWER_N_EXCEEDS_POPULATION`` as in ``test_mean``; ``SIZE_NO_VARIANCE`` when
            ``rho`` and ``overlap`` leave the difference no variance.
        UsageError
            ``PARAM_GIVEN_TWICE`` for an ``n`` pair with ``alloc_ratio != 1``.
        """
        out = Power()
        if group_labels is not None:
            out._group_labels = check_group_labels(group_labels, where="Power.compare_means")
        return _power_compare_means(
            out,
            mu1,
            mu2,
            sigma1,
            n,
            sigma2=sigma2,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            alloc_ratio=alloc_ratio,
            alpha=alpha,
            deff=deff,
            resp_rate=resp_rate,
            rho=rho,
            overlap=overlap,
        )

    def compare_props(
        self,
        p1: Number | DomainScalarMap,
        p2: Number | DomainScalarMap,
        n: Number | tuple[Number, Number] | DomainScalarMap,
        *,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        alloc_ratio: Number | DomainScalarMap = 1.0,
        alpha: Number | DomainScalarMap = 0.05,
        var_mode: Literal["alt-props", "pooled-prop", "max-var"] = "alt-props",
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
        rho: Number | DomainScalarMap = 0.0,
        overlap: Number | DomainScalarMap = 0.0,
        group_labels: Sequence[str] | None = None,
    ) -> Power:
        """
        Power of the z test comparing two proportions, ``epsilon = p2 - p1``.

        ``var_mode`` is the variance of the Wald statistic, as in
        ``SampleSize.compare_props``; ``n``, ``deff``, ``resp_rate``, ``pop_size``,
        ``rho`` and ``overlap`` are as in ``compare_means``.
        """
        out = Power()
        if group_labels is not None:
            out._group_labels = check_group_labels(group_labels, where="Power.compare_props")
        return _power_compare_props(
            out,
            p1,
            p2,
            n,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            alloc_ratio=alloc_ratio,
            alpha=alpha,
            var_mode=var_mode,
            deff=deff,
            resp_rate=resp_rate,
            rho=rho,
            overlap=overlap,
        )

    def mde_mean(
        self,
        mu0: Number | DomainScalarMap,
        sigma: Number | DomainScalarMap,
        n: Number | DomainScalarMap,
        *,
        power: Number | DomainScalarMap = 0.80,
        direction: Literal["upper", "lower"] | None = None,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        alpha: Number | DomainScalarMap = 0.05,
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
    ) -> Power:
        """
        Minimum detectable effect of the z test of H0: mu = mu0: the smallest ``mu1 - mu0``
        that ``n`` selected units detect with probability ``power``.

        The result is in ``.effect`` (the alternative is ``mu0 + .effect``). The side follows
        ``alternative`` (``"less"`` gives a negative effect); ``direction`` picks it for a
        two-sided test, where a proportion's two sides differ. Everything else is as in
        ``test_mean``, whose power at ``mu1 = mu0 + .effect`` is ``power``.

        Raises
        ------
        SelectionError
            ``INVALID_RANGE`` unless ``alpha < power < 1`` (with no effect the power is
            ``alpha``); ``INVALID_VALUE`` for ``alternative="equivalence"``, which has no
            minimum detectable effect, and for a ``direction`` against a one-sided
            ``alternative``; ``POWER_UNREACHABLE`` when no effect reaches ``power``.
        """
        return _mde_mean(
            Power(),
            mu0,
            sigma,
            n,
            power=power,
            direction=direction,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            alpha=alpha,
            deff=deff,
            resp_rate=resp_rate,
        )

    def mde_prop(
        self,
        p0: Number | DomainScalarMap,
        n: Number | DomainScalarMap,
        *,
        power: Number | DomainScalarMap = 0.80,
        direction: Literal["upper", "lower"] | None = None,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        method: Literal["wald", "score", "arcsine"] = "wald",
        alpha: Number | DomainScalarMap = 0.05,
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
    ) -> Power:
        """
        Minimum detectable effect of the test of H0: p = p0: the proportion nearest ``p0``,
        on the side ``alternative`` (or ``direction``) picks, that ``n`` selected units detect with probability ``power``.

        The result is in ``.effect`` (the alternative is ``p0 + .effect``). With
        ``method="wald"`` the variance is estimated under the alternative, so near 0 or 1 it
        vanishes and the answer can sit very close to the boundary; ``"score"`` and
        ``"arcsine"`` raise ``POWER_UNREACHABLE`` when ``n`` is too small. Raises as
        ``mde_mean`` does.
        """
        return _mde_prop(
            Power(),
            p0,
            n,
            power=power,
            direction=direction,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            method=method,
            alpha=alpha,
            deff=deff,
            resp_rate=resp_rate,
        )

    def mde_means(
        self,
        mu1: Number | DomainScalarMap,
        sigma1: Number | DomainScalarMap,
        n: Number | tuple[Number, Number] | DomainScalarMap,
        *,
        sigma2: Number | DomainScalarMap | None = None,
        power: Number | DomainScalarMap = 0.80,
        direction: Literal["upper", "lower"] | None = None,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        alloc_ratio: Number | DomainScalarMap = 1.0,
        alpha: Number | DomainScalarMap = 0.05,
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
        rho: Number | DomainScalarMap = 0.0,
        overlap: Number | DomainScalarMap = 0.0,
    ) -> Power:
        """
        Minimum detectable difference ``mu2 - mu1`` between two means, given the groups'
        sizes and ``power``. Sizes, ``deff``, ``rho``, ``overlap`` and the rest are as in
        ``compare_means``; the result is in ``.effect``.
        """
        return _mde_means(
            Power(),
            mu1,
            sigma1,
            n,
            sigma2=sigma2,
            power=power,
            direction=direction,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            alloc_ratio=alloc_ratio,
            alpha=alpha,
            deff=deff,
            resp_rate=resp_rate,
            rho=rho,
            overlap=overlap,
        )

    def mde_props(
        self,
        p1: Number | DomainScalarMap,
        n: Number | tuple[Number, Number] | DomainScalarMap,
        *,
        power: Number | DomainScalarMap = 0.80,
        direction: Literal["upper", "lower"] | None = None,
        pop_size: Number | DomainScalarMap | None = None,
        alternative: Literal["two-sided", "less", "greater", "equivalence"] = "two-sided",
        delta: Number | DomainScalarMap = 0.0,
        alloc_ratio: Number | DomainScalarMap = 1.0,
        alpha: Number | DomainScalarMap = 0.05,
        var_mode: Literal["alt-props", "pooled-prop", "max-var"] = "alt-props",
        deff: Number | DomainScalarMap = 1.0,
        resp_rate: Number | DomainScalarMap = 1.0,
        rho: Number | DomainScalarMap = 0.0,
        overlap: Number | DomainScalarMap = 0.0,
    ) -> Power:
        """
        Minimum detectable difference ``p2 - p1`` between two proportions, given the groups'
        sizes and ``power``. As ``mde_prop`` for the search, and as ``compare_props`` for the
        sizes and ``var_mode``.
        """
        return _mde_props(
            Power(),
            p1,
            n,
            power=power,
            direction=direction,
            pop_size=pop_size,
            alternative=alternative,
            delta=delta,
            alloc_ratio=alloc_ratio,
            alpha=alpha,
            var_mode=var_mode,
            deff=deff,
            resp_rate=resp_rate,
            rho=rho,
            overlap=overlap,
        )

    # ---------- output ----------

    def _row_dicts(self, *, with_settings: bool) -> list[dict[str, Any]]:
        stratified = any(r.stratum is not None for r in self._rows)
        target = self._target
        extra: dict[str, Any] = {}
        rows: list[dict[str, Any]] = []
        for r in self._rows:
            ident: dict[str, Any] = {"stratum": stratum_label(r.stratum)} if stratified else {}
            if with_settings and target is not None:
                extra = {
                    "goal": target.goal,
                    "solve": target.solve,
                    **settings(target.args, r.stratum, _NUMBERS),
                }
            result = {"effect": float(r.effect), "power": float(r.power)}
            if isinstance(r.n, tuple):
                labels = self._group_labels or ["group1", "group2"]
                for i, label in enumerate(labels):
                    n_i, n_eff_i = float(r.n[i]), float(r.n_eff[i])  # type: ignore[index]
                    rows.append(
                        {**ident, "group": label, "n": n_i, "n_eff": n_eff_i, **result, **extra}
                    )
            else:
                n, n_eff = float(r.n), float(r.n_eff)  # type: ignore[arg-type]
                rows.append({**ident, "n": n, "n_eff": n_eff, **result, **extra})
        return rows

    def to_polars(self) -> pl.DataFrame:
        """One row per stratum, and per group in a comparison, with every input the goal got.

        ``stratum`` (when stratified) and ``group`` (comparisons) identify a row; ``n``,
        ``n_eff``, ``effect`` and ``power`` follow, then ``goal``, ``solve`` and the goal's
        inputs, a per-stratum input as that stratum's value.
        """
        return frame(self._row_dicts(with_settings=True), list(_COLUMNS))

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
        Draw the curve this result is a point of.

        After a goal that gives the power, power against the sample size; after
        ``mde_*``, the smallest detectable difference against it. The marker is
        this result, and a color is a stratum. Every other input is held. Needs
        matplotlib: ``pip install "svy[viz]"``.

        Parameters
        ----------
        title, xlabel, ylabel : str | None
            Chart and axis titles. None keeps svy's default; ``""`` removes an axis title.
        ax : Axes | None
            Where to draw. None makes a new figure.
        """
        from svy.viz._size import draw_power

        return draw_power(
            self, title=title, xlabel=xlabel, ylabel=ylabel, ax=ax, where="Power.plot"
        )

    def _table(self) -> tuple[list[str], list[list[str]]]:
        rows = self._row_dicts(with_settings=False)
        headers = list(rows[0])
        text = {"stratum", "group"}
        return headers, [[str(r[h]) if h in text else _fmt(r[h]) for h in headers] for r in rows]

    def __plain_str__(self) -> str:
        if not self._rows:
            return "Power\n\n  <no power computed>"
        headers, rows = self._table()
        return f"Power\n\n{render_plain_table(tuple(headers), rows)}"

    def __str__(self) -> str:
        return render_rich_to_str(self, width=resolve_width(self))

    def __repr__(self) -> str:
        stratified = bool(self._rows) and self._rows[0].stratum is not None
        goal = self._target.goal if self._target is not None else "uncomputed"
        return f"Power(stratified={stratified}, strata={len(self._rows)}, goal={goal})"

    def __rich_console__(self, console, options):
        from rich import box
        from rich.table import Table
        from rich.text import Text

        if not self._rows:
            yield Text(self.__plain_str__())
            return
        headers, rows = self._table()
        table = Table(box=box.SIMPLE_HEAVY, header_style="bold", pad_edge=False, show_edge=True)
        for c in headers:
            if c in ("stratum", "group"):
                table.add_column(c, justify="left")
            else:
                table.add_column(c, justify="right", overflow="fold")
        for r in rows:
            table.add_row(*r)
        yield make_panel([table], title=self._PANEL_TITLE, obj=self, kind="size")
