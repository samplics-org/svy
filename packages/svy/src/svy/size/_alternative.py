# src/svy/size/_alternative.py
"""`alternative=`: the side of a test, its margin, and "less" as "greater" mirrored."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, get_args

from svy.errors import Code, SelectionError


Alternative = Literal["two-sided", "less", "greater", "equivalence"]
_ALTERNATIVES = get_args(Alternative)


def check_alternative(alternative: Any, *, where: str) -> tuple[bool, float]:
    """(two_sides, sign) for the engine; sign -1 tests "less" as "greater" on -effect, -delta."""
    if alternative not in _ALTERNATIVES:
        raise SelectionError.invalid_choice(
            where=where, param="alternative", got=alternative, allowed=list(_ALTERNATIVES)
        )
    return alternative in ("two-sided", "equivalence"), -1.0 if alternative == "less" else 1.0


def check_margin(alternative: Alternative, delta: float, *, where: str) -> None:
    if alternative == "two-sided" and delta != 0.0:
        raise SelectionError.invalid_value(
            where=where,
            param="delta",
            got=delta,
            detail="A two-sided test has no margin; one with a margin is an equivalence test.",
            hint="Use alternative='equivalence' for H1: |epsilon| < delta, or delta=0.",
        )
    if alternative == "equivalence" and not delta > 0.0:
        raise SelectionError.invalid_value(
            where=where,
            param="delta",
            got=delta,
            detail="An equivalence test needs a positive margin: H1 is |epsilon| < delta.",
            hint="Pass delta > 0, e.g. delta=0.05.",
        )


def check_side(alternative: Alternative, effect: float, delta: float, *, where: str) -> None:
    """Sizing only: a one-sided test whose effect is on the null side has no n."""
    if alternative == "greater" and not effect > delta:
        relation, flip = "greater than", "less"
    elif alternative == "less" and not effect < delta:
        relation, flip = "less than", "greater"
    else:
        return
    raise SelectionError.ValueError(
        title="One-sided test cannot be powered",
        detail=(
            f"alternative='{alternative}' has H1: epsilon {relation} delta={delta:g}, but the "
            f"expected difference is epsilon={effect:g}, so no sample size reaches the power."
        ),
        code=Code.INFEASIBLE_DESIGN,
        where=where,
        param="alternative",
        got=alternative,
        hint=f"Use alternative='{flip}' or 'two-sided', or check the sign of the effect.",
    )


def signed(x: Any, sign: float) -> Any:
    """``sign * x`` for a number or a per-stratum mapping."""
    if sign == 1.0 or x is None:
        return x
    if isinstance(x, Mapping):
        return {k: sign * v for k, v in x.items()}
    return sign * x
