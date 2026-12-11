# src/svy/glm/_terms.py
"""Engineered feature columns of a fitted GLM, rebuilt over new rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence, cast

import numpy as np
import polars as pl

from svy.errors import Code
from svy.errors._model import ModelError


if TYPE_CHECKING:
    from svy.glm.glm import GLMFit


def _dummy_expr(var: str, level: Any) -> pl.Expr:
    """
    The indicator expression for one level of a categorical column.

    Used both when the fit engineers its dummies and when prediction rebuilds
    them, so the two are consistent by construction whatever the column's
    dtype.
    """
    return (pl.col(var) == pl.lit(level)).cast(pl.Float64)


def _term_expr(
    name: str,
    term_info: dict,
    dummy_map: dict[str, tuple[str, Any]],
    columns: set[str],
    missing: set[str],
) -> pl.Expr:
    """The polars expression rebuilding one engineered feature column."""
    if name == "_intercept_":
        # pl.repeat, not pl.lit: an intercept-only model would otherwise
        # select a single broadcast row instead of one per observation.
        return pl.repeat(1.0, pl.len(), dtype=pl.Float64)

    if ":" in name:
        expr = None
        for part in name.split(":"):
            part_expr = _term_expr(part, term_info, dummy_map, columns, missing)
            expr = part_expr if expr is None else expr * part_expr
        return cast(pl.Expr, expr)

    dummy = dummy_map.get(name)
    if dummy is not None:
        var, level = dummy
        if var not in columns:
            missing.add(var)
            return pl.repeat(0.0, pl.len(), dtype=pl.Float64)
        return _dummy_expr(var, level)

    if name not in columns:
        missing.add(name)
        return pl.repeat(0.0, pl.len(), dtype=pl.Float64)
    return pl.col(name).cast(pl.Float64)


def term_matrix(
    new_data: pl.DataFrame,
    fit: GLMFit,
    names: Sequence[str],
) -> np.ndarray:
    """
    Build the n x len(names) matrix of engineered feature columns for
    `new_data`, evaluating every term as one polars select.
    """
    term_info = fit._term_info or {}
    dummy_map: dict[str, tuple[str, Any]] = {}
    for var, info in term_info.items():
        if info.get("type") != "categorical":
            continue
        for dummy_name, level in info.get("dummies") or []:
            dummy_map[dummy_name] = (var, level)

    columns = set(new_data.columns)
    missing: set[str] = set()
    exprs = [
        _term_expr(name, term_info, dummy_map, columns, missing).alias(f"__f{j}__")
        for j, name in enumerate(names)
    ]
    if missing:
        raise ModelError.KeyError(
            title="Column missing from prediction data",
            detail=(
                "The model was fitted on columns that are absent from the "
                f"data given here: {sorted(missing)!r}."
            ),
            code=Code.PRED_COLUMN_MISSING,
            where="GLM.predict",
            expected=sorted(missing),
            got=sorted(columns),
            hint="Provide every predictor the model was fitted on.",
        )

    _validate_prediction_levels(new_data, term_info, dummy_map, names)

    if not exprs:
        return np.zeros((new_data.height, 0))
    return new_data.select(exprs).to_numpy()


def _validate_prediction_levels(
    new_data: pl.DataFrame,
    term_info: dict,
    dummy_map: dict[str, tuple[str, Any]],
    names: Sequence[str],
) -> None:
    """
    Refuse levels the fit never saw (and nulls) in a categorical column.

    Silently coding them as the reference level would change the meaning
    of the prediction without saying so.
    """
    used: set[str] = set()
    for name in names:
        for part in name.split(":"):
            dummy = dummy_map.get(part)
            if dummy is not None:
                used.add(dummy[0])

    for var in sorted(used):
        levels = list((term_info.get(var) or {}).get("levels") or [])
        col = new_data.get_column(var)
        try:
            wanted = pl.Series(var, levels, dtype=col.dtype)
        except Exception:
            # The column's dtype cannot even hold the fitted levels, so
            # every value in it is unknown; report them rather than the
            # polars construction error.
            wanted = None
        if wanted is not None:
            unseen = pl.col(var).is_null() | ~pl.col(var).is_in(wanted.implode())
            bad = new_data.filter(unseen).get_column(var).unique().sort().to_list()
        else:
            bad = [v for v in col.unique().sort().to_list() if v not in levels]
        if bad:
            raise ModelError.ValueError(
                title="Unknown level in prediction data",
                detail=(
                    f"Column {var!r} holds {bad!r}, which the fit never saw. "
                    "Coding them as the reference level would silently change "
                    "the prediction."
                ),
                code=Code.PRED_UNKNOWN_LEVEL,
                where="GLM.predict",
                param=var,
                got=bad,
                expected=levels,
                hint="Drop those rows, or refit with the level present.",
            )


def design_terms(fit: Any) -> list[str]:
    """The design matrix's column terms; a multinomial fit's equations share one design."""
    coefs = fit.coefs
    if isinstance(coefs, dict):  # outcome -> its equation's coefficients
        coefs = next(iter(coefs.values()))
    return [c.term for c in coefs]


def prediction_matrix(
    new_data: pl.DataFrame,
    fit: GLMFit,
) -> np.ndarray:
    """Build design matrix for prediction."""
    return term_matrix(new_data, fit, design_terms(fit))
