"""Stepwise covariate selection for the Fay-Herriot model by an information criterion."""

from __future__ import annotations

from typing import Literal, cast

import jax.numpy as jnp
import msgspec
import numpy as np
import polars as pl

from polars.exceptions import ColumnNotFoundError

from svy.errors import ModelError, UsageError
from svy_sae._common.neighbors import neighbour_matrix
from svy_sae._common.utils import (
    check_control_params,
    optimization_failed,
    resolve_model_features,
)
from svy_sae.area._data import _assemble_frames, _raw_columns
from svy_sae.area._diagnostics import _vif
from svy_sae.area._scale import _to_model_scale
from svy_sae.area._spatial import neighbour_pairs
from svy_sae.kernels.area.fit import fit_fay_herriot_ml
from svy_sae.kernels.area.spatial import fit_sar, prepare_sar_W
from svy_sae.results import Candidate, Stepwise
from svy_sae.specs import SAR, Independent, resolve_fh_transform


_CRITERIA = ("aic", "bic", "kic")
_DIRECTIONS = ("both", "forward", "backward")


def stepwise(
    df_lazy,
    *,
    y,
    x,
    area,
    variance,
    pop_data,
    transformation,
    random,
    direction,
    criterion,
    start,
    vif_max,
    drop_nulls,
    tol,
    max_iter,
    max_steps,
) -> Stepwise:
    direction = _choice(direction, _DIRECTIONS, "direction")
    criterion = _choice(criterion, _CRITERIA, "criterion")
    check_control_params(tol=tol, max_iter=max_iter)
    if not isinstance(random, (Independent, SAR)):
        raise UsageError(
            title="Stepwise selection takes independent or SAR area effects",
            detail=f"Got random={type(random).__name__}.",
            param="random",
            expected=["Independent()", "SAR(...)"],
        )
    terms = [x] if isinstance(x, str) or not isinstance(x, (list, tuple)) else list(x)
    labels = [_label(t) for t in terms]
    if len(set(labels)) < len(labels):
        raise UsageError(title="Repeated covariates", detail=f"x has {labels}.", param="x")
    if start is None:
        start = [] if direction == "forward" else labels
    if vif_max is not None and vif_max < 1:
        raise UsageError(
            title="VIF cap below 1",
            detail=f"vif_max={vif_max}; a variance inflation factor is at least 1.",
            param="vif_max",
        )
    start = [_label(t) for t in ([start] if isinstance(start, str) else start)]
    unknown = [s for s in start if s not in labels]
    if unknown:
        raise UsageError(
            title="Start terms outside the candidates",
            detail=f"{unknown} are not in x.",
            param="start",
            hint="The search moves among the terms of x; add them there.",
        )

    area_col = area.name if hasattr(area, "name") else str(area)
    spec = resolve_fh_transform(transformation)
    eff_cols = [spec.eff_size] if getattr(spec, "eff_size", None) else []
    raw_cols = _raw_columns(terms)
    try:
        df_in, _, _ = _assemble_frames(
            df_lazy, pop_data, [area_col], [y, variance] + eff_cols, raw_cols, drop_nulls
        )
    except ColumnNotFoundError as e:
        raise ModelError(title="Missing columns", detail=str(e), code="MISSING_COLUMN")

    columns, exprs = {}, []
    for term, label in zip(terms, labels):
        term_exprs, names = resolve_model_features(term, df_in.select(raw_cols).lazy())
        columns[label] = names
        exprs += term_exprs
    frame = df_in.select(area_col, y, variance, *eff_cols, *exprs)
    # Every candidate model is fitted on the same areas, or the criteria do not compare.
    if drop_nulls:
        frame = frame.drop_nulls()
    elif frame.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ModelError(
            title="Nulls in the candidate covariates",
            detail="Some areas have a null outcome, variance or candidate covariate.",
            hint="Fill them, or pass drop_nulls=True to leave those areas out of every model.",
        )
    y_vec = frame[y].to_numpy().astype(float, copy=False)
    D_vec = frame[variance].to_numpy().astype(float, copy=False)
    if not (np.isfinite(y_vec).all() and np.isfinite(D_vec).all()):
        raise ModelError(
            title="Non-finite outcome or variance",
            detail=f"{y!r} and {variance!r} must be finite for every sampled area.",
        )
    if (D_vec < 0).any():
        raise ModelError(
            title="Negative sampling variance",
            detail=f"{variance!r} must be non-negative for every sampled area.",
        )
    if spec is not None:
        eff_vec = frame[eff_cols[0]].to_numpy() if eff_cols else None
        y_vec, D_vec = _to_model_scale(spec, y_vec, D_vec, eff_vec, frame[area_col].to_list())
    W = prepared_W = None
    if isinstance(random, SAR):
        if (D_vec <= 0).any():
            raise ModelError(
                title="Non-positive sampling variance",
                detail="Spatial Fay-Herriot requires strictly positive sampling variances.",
            )
        fitted = df_lazy.join(frame.lazy().select(area_col), on=area_col, how="semi")
        pairs = neighbour_pairs(random.proximity, fitted, area_col)
        W = neighbour_matrix(pairs, frame[area_col].to_list(), frame.schema[area_col])
        prepared_W = prepare_sar_W(W)

    def design(selected: list[str]) -> np.ndarray:
        cols = [c for label in labels if label in selected for c in columns[label]]
        return np.column_stack([np.ones(frame.height), *(frame[c].to_numpy() for c in cols)])

    def admissible(selected: list[str]) -> bool:
        if vif_max is None:
            return True
        mv = _max_vif(design(selected))
        return mv is None or mv <= vif_max

    cache: dict[frozenset[str], Candidate] = {}
    evaluated: list[tuple[frozenset[str], Candidate]] = []
    m = frame.height

    def evaluate(selected: list[str]) -> Candidate:
        key = frozenset(selected)
        if key in cache:
            return cache[key]
        X = design(selected)
        mv = _max_vif(X)
        if W is None:
            loglik, sigma_u2 = _ml_fit(X, y_vec, D_vec, tol, max_iter)
            rho, k = None, X.shape[1] + 1
        else:
            loglik, sigma_u2, rho = _sar_ml_fit(X, y_vec, D_vec, W, prepared_W, tol, max_iter)
            k = X.shape[1] + 2
        cand = Candidate(
            id=f"m{len(evaluated)}",
            y=y,
            terms=[t for t, label in zip(terms, labels) if label in key],
            n_params=k,
            log_likelihood=loglik,
            aic=float(-2 * loglik + 2 * k),
            bic=float(-2 * loglik + k * np.log(m)),
            kic=float(-2 * loglik + 3 * k),
            sigma_u2=sigma_u2,
            rho=rho,
            max_vif=mv,
        )
        cache[key] = cand
        evaluated.append((key, cand))
        return cand

    current = [label for label in labels if label in set(start)]
    value = float(getattr(evaluate(current), criterion))
    path_info: dict[frozenset[str], tuple[int, str]] = {frozenset(current): (0, "")}
    backward, forward = direction != "forward", direction != "backward"
    for step in range(1, max_steps + 1):
        moves = [("-", t) for t in current] if backward else []
        # Only additions are capped: dropping a term never raises another's VIF.
        if forward:
            moves += [
                ("+", t)
                for t in labels
                if t not in current and admissible(_apply(current, ("+", t), labels))
            ]
        scored = [
            (float(getattr(evaluate(_apply(current, move, labels)), criterion)), move)
            for move in moves
        ]
        if not scored:
            break
        best, move = min(scored, key=lambda s: s[0])
        # A tie keeps the current model.
        if best >= value:
            break
        current, value = _apply(current, move, labels), best
        path_info[frozenset(current)] = (step, "".join(move))

    models = [
        msgspec.structs.replace(c, step=path_info[key][0], change=path_info[key][1])
        if key in path_info
        else c
        for key, c in evaluated
    ]
    return Stepwise(
        y=y,
        criterion=cast(Literal["aic", "bic", "kic"], criterion),
        direction=cast(Literal["both", "forward", "backward"], direction),
        start=start,
        n_areas=m,
        n_obs=m,
        models=models,
    )


def _max_vif(X: np.ndarray) -> float | None:
    if X.shape[1] <= 1:
        return None
    vifs = [t.statistic for t in _vif(X, [(j, "") for j in range(1, X.shape[1])])]
    present = [float(v) for v in vifs if v is not None]
    return max(present) if present else None


def _apply(current: list[str], move: tuple[str, str], labels: list[str]) -> list[str]:
    sign, term = move
    kept = set(current) - {term} if sign == "-" else set(current) | {term}
    return [t for t in labels if t in kept]


def _ml_fit(X, y, D, tol, max_iter) -> tuple[float, float]:
    """ML log-likelihood and sigma_u^2 of Fay-Herriot, scaled for the optimizer as in fh."""
    y_scale = float(np.std(y)) or 1.0
    X_scales = np.ones(X.shape[1])
    X_scales[1:] = np.where(X[:, 1:].std(axis=0) > 1e-8, X[:, 1:].std(axis=0), 1.0)
    opt = fit_fay_herriot_ml(
        jnp.zeros(X.shape[1] + 1),
        jnp.array(X / X_scales),
        jnp.array(y / y_scale),
        jnp.array(D / y_scale**2),
        tol=tol,
        max_iter=max_iter,
    )
    if not opt.success:
        raise optimization_failed()
    beta = np.asarray(opt.params[:-1]) / X_scales * y_scale
    sigma_u2 = (float(np.exp(opt.params[-1])) * y_scale) ** 2
    V = sigma_u2 + D
    r = y - X @ beta
    return float(-0.5 * np.sum(np.log(2 * np.pi * V) + r**2 / V)), float(sigma_u2)


def _sar_ml_fit(X, y, D, W, prepared_W, tol, max_iter) -> tuple[float, float, float]:
    """ML log-likelihood, sigma_u^2 and rho with SAR area effects, scaled as in fh."""
    y_scale = float(np.std(y)) or 1.0
    X_scales = np.ones(X.shape[1])
    X_scales[1:] = np.where(X[:, 1:].std(axis=0) > 1e-8, X[:, 1:].std(axis=0), 1.0)
    fit = fit_sar(
        X / X_scales,
        y / y_scale,
        D / y_scale**2,
        W,
        "ML",
        tol=tol,
        max_iter=max_iter,
        prepared_W=prepared_W,
    )
    if not fit["converged"]:
        raise optimization_failed()
    loglik = float(fit["ml_loglik"] - len(y) * np.log(y_scale))
    sigma_u2 = float(fit["sigma_u2"] * y_scale**2)
    return loglik, sigma_u2, float(fit["rho"])


def _label(term) -> str:
    return term if isinstance(term, str) else getattr(term, "name", str(term))


def _choice(value: str, allowed: tuple[str, ...], param: str) -> str:
    v = str(value).strip().lower()
    if v not in allowed:
        raise UsageError(
            title=f"Unknown {param}",
            detail=f"{param}={value!r}.",
            param=param,
            expected=list(allowed),
        )
    return v
