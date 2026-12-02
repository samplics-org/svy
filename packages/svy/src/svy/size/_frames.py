# src/svy/size/_frames.py
"""Rows of the size and power frames: identity, numbers, then every setting the goal holds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl

from svy.errors import Code, SelectionError


def stratum_label(stratum: object) -> str:
    """How a stratum key prints: "overall" when unstratified, "N, u" for a tuple."""
    if stratum is None:
        return "overall"
    if isinstance(stratum, tuple):
        return ", ".join(map(str, stratum))
    return str(stratum)


def check_group_labels(labels: object, *, where: str) -> list[str]:
    if isinstance(labels, str) or not isinstance(labels, Sequence):
        raise SelectionError.invalid_type(
            where=where, param="group_labels", got=labels, expected="a sequence of 2 strings"
        )
    if not all(isinstance(x, str) for x in labels):
        raise SelectionError.invalid_type(
            where=where, param="group_labels", got=labels, expected="a sequence of 2 strings"
        )
    if len(labels) != 2:
        raise SelectionError.ValueError(
            title="Wrong number of group labels",
            detail=f"group_labels has {len(labels)} names for 2 groups.",
            code=Code.GROUP_LABELS_LENGTH,
            where=where,
            param="group_labels",
            expected=2,
            got=list(labels),
        )
    return list(labels)


def settings(fields: Mapping[str, Any], stratum: object, skip: frozenset[str]) -> dict[str, Any]:
    """The goal's inputs for one stratum: a per-stratum mapping gives that stratum's value."""
    return {
        k: (v.get(stratum) if isinstance(v, Mapping) else v)
        for k, v in fields.items()
        if k not in skip
    }


def frame(rows: list[dict[str, Any]], columns: list[str]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame({c: [] for c in columns})
    # A setting can be an int in one stratum and a float in another.
    return pl.DataFrame(rows, strict=False, infer_schema_length=None)


_SIZE_STEPS = ["n0", "n1_deff", "n2_fpc", "n"]


def sample_size_frame(
    sizes: list[dict[str, Any]], allocation: list[dict[str, Any]] | None, component: str | None
) -> pl.DataFrame:
    """The sizes or the allocation of a ``SampleSize`` or its saved form, from their rows."""
    if component is None:
        component = "allocation" if allocation is not None else "sizes"
    if component == "sizes":
        return frame(sizes, _SIZE_STEPS)
    if component == "allocation":
        if allocation is None:
            raise SelectionError.not_applicable(
                where="SampleSize.to_polars",
                method="component='allocation'",
                reason="no allocation was computed",
                param="component",
                hint="Call allocate(...) first.",
            )
        return frame(allocation, ["stratum", "pop_size", "n"])
    raise SelectionError.invalid_choice(
        where="SampleSize.to_polars",
        param="component",
        got=component,
        allowed=["sizes", "allocation"],
    )
