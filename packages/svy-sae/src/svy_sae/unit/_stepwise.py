"""Stepwise covariate selection for unit-level nested-error models by ML."""

from __future__ import annotations

import math

from typing import Literal, cast

import jax.numpy as jnp
import msgspec
import numpy as np
import polars as pl

from polars.exceptions import ColumnNotFoundError

from svy.errors import ModelError, UsageError
from svy_sae._common.utils import (
    check_control_params,
    check_identified,
    optimization_failed,
    resolve_model_features,
)
from svy_sae.area._diagnostics import _vif
from svy_sae.kernels._shapes import bucket, pad
from svy_sae.kernels.unit.lmm import (
    _MIN_AREAS,
    _MIN_COVARIATES,
    _fit_from_stats,
    lmm_loss_ml,
)
from svy_sae.results import Candidate, Stepwise


_CRITERIA = ("aic", "bic", "kic")
_DIRECTIONS = ("both", "forward", "backward")
_TRANSFORMS = ("none", "log", "boxcox")


def stepwise(
    df_lazy,
    *,
    y,
    x,
    area,
    transformation,
    boxcox_param,
    transform_shift,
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
    transformation = _choice(transformation, _TRANSFORMS, "transformation")
    check_control_params(tol=tol, max_iter=max_iter)
    _check_transform_params(transformation, boxcox_param, transform_shift)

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

    from svy_sae.unit._model import _standardize_area_col

    area_col = area.name if hasattr(area, "name") else str(area)
    columns: dict[str, list[str]] = {}
    exprs: list[pl.Expr] = []
    try:
        for term, label in zip(terms, labels):
            term_exprs, names = resolve_model_features(term, df_lazy)
            columns[label] = names
            exprs += term_exprs
        lf = _standardize_area_col(df_lazy.select(pl.col(area_col), pl.col(y), *exprs), area_col)
        # Every candidate model is fitted on the same units, or the criteria do not compare.
        if drop_nulls:
            lf = lf.drop_nulls()
        frame = cast(pl.DataFrame, lf.sort(area_col).collect())
    except ColumnNotFoundError as e:
        raise ModelError(title="Missing columns", detail=str(e), code="MISSING_COLUMN")

    if not drop_nulls and frame.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ModelError(
            title="Nulls in the candidate covariates",
            detail="Some units have a null outcome, area or candidate covariate.",
            hint="Fill them, or pass drop_nulls=True to leave those units out of every model.",
        )
    if frame.height == 0:
        raise ModelError(title="Empty dataset", detail="Dataset empty after dropping nulls.")

    y_vec = frame[y].to_numpy().astype(float, copy=False)
    if not np.isfinite(y_vec).all():
        raise ModelError(
            title="Non-finite outcome",
            detail=f"{y!r} must be finite for every sampled unit.",
        )

    all_cols = [c for label in labels for c in columns[label]]
    X_raw_list = [frame[c].to_numpy().astype(float, copy=False) for c in all_cols]
    if X_raw_list and not all(np.isfinite(col).all() for col in X_raw_list):
        raise ModelError(
            title="Non-finite covariates",
            detail="Candidate covariates must be finite for every sampled unit.",
        )

    y_trans = _transform_y(y_vec, y, transformation, boxcox_param, transform_shift)
    n_obs = frame.height
    area_vec = frame[area_col].to_numpy()
    unique_areas = np.unique(area_vec)
    n_areas = len(unique_areas)
    area_indices = np.searchsorted(unique_areas, area_vec)

    yt_mean = float(np.mean(y_trans))
    yt_std = float(np.std(y_trans)) or 1.0
    y_fit = (y_trans - yt_mean) / yt_std

    # Column 0 is the intercept; candidate columns are z-scored once for the LMM solver.
    X_cols = [np.ones(n_obs)]
    col_idx: dict[str, list[int]] = {}
    cursor = 1
    for label in labels:
        idxs = []
        for c in columns[label]:
            arr = frame[c].to_numpy().astype(float, copy=False)
            std = float(np.std(arr))
            X_cols.append((arr - float(np.mean(arr))) / (std if std > 0 else 1.0))
            idxs.append(cursor)
            cursor += 1
        col_idx[label] = idxs
    X_full = np.column_stack(X_cols)
    all_names = ["Intercept", *all_cols]

    mb = bucket(n_areas, _MIN_AREAS)
    ni_pad = pad(np.bincount(area_indices, minlength=n_areas).astype(np.float64), (mb,))
    yi_pad = pad(np.bincount(area_indices, weights=y_fit, minlength=n_areas), (mb,))
    y_sq_sum = float(np.dot(y_fit, y_fit))
    Xi_sum_full = np.column_stack(
        [
            np.bincount(area_indices, weights=X_full[:, j], minlength=n_areas)
            for j in range(X_full.shape[1])
        ]
    )
    XtX_full = X_full.T @ X_full
    Xty_full = X_full.T @ y_fit
    init_params = jnp.array([-0.5, -0.5])
    ll_const = 2.0 * n_obs * np.log(yt_std) + n_obs * np.log(2.0 * np.pi)

    def indices_for(selected: list[str]) -> list[int]:
        kept = set(selected)
        return [0] + [j for label in labels if label in kept for j in col_idx[label]]

    def admissible(selected: list[str]) -> bool:
        if vif_max is None:
            return True
        mv = _max_vif(X_full[:, indices_for(selected)])
        return mv is None or mv <= vif_max

    cache: dict[frozenset[str], Candidate] = {}
    evaluated: list[tuple[frozenset[str], Candidate]] = []

    def evaluate(selected: list[str]) -> Candidate:
        key = frozenset(selected)
        if key in cache:
            return cache[key]
        idx = indices_for(selected)
        X_sub = X_full[:, idx]
        check_identified(X_sub, [all_names[j] for j in idx])
        mv = _max_vif(X_sub)
        p = len(idx)
        pb = bucket(p, _MIN_COVARIATES)
        stats = dict(
            ni=ni_pad,
            yi_sum=yi_pad,
            Xi_sum=pad(Xi_sum_full[:, idx], (mb, pb)),
            XtX=pad(XtX_full[np.ix_(idx, idx)], (pb, pb)),
            Xty=pad(Xty_full[idx], (pb,)),
            y_sq_sum=y_sq_sum,
            cmask=np.arange(pb) < p,
        )
        opt = _fit_from_stats(
            init_params,
            stats,
            n_obs,
            p,
            pb,
            lmm_loss_ml,
            tol,
            max_iter,
            "ML",
            compute_hessian=False,
        )
        if not opt.success or not np.isfinite(float(opt.fun)):
            raise optimization_failed()
        sigma_e2 = float((np.exp(opt.params[-2]) * yt_std) ** 2)
        sigma_u2 = float((np.exp(opt.params[-1]) * yt_std) ** 2)
        neg_2_ll = float(opt.fun) + ll_const
        loglik = float(-0.5 * neg_2_ll)
        k = p + 2
        cand = Candidate(
            id=f"m{len(evaluated)}",
            y=y,
            terms=[t for t, label in zip(terms, labels) if label in key],
            n_params=k,
            log_likelihood=loglik,
            aic=float(neg_2_ll + 2 * k),
            bic=float(neg_2_ll + k * np.log(n_obs)),
            kic=float(neg_2_ll + 3 * k),
            sigma_u2=sigma_u2,
            sigma_e2=sigma_e2,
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
        n_areas=n_areas,
        n_obs=n_obs,
        models=models,
    )


def _check_transform_params(transformation: str, boxcox_param, transform_shift) -> None:
    if (
        isinstance(transform_shift, bool)
        or not isinstance(transform_shift, (int, float))
        or not math.isfinite(transform_shift)
    ):
        raise UsageError(
            title="transform_shift must be a finite number",
            detail=f"Got transform_shift={transform_shift!r}.",
            param="transform_shift",
            got=transform_shift,
        )
    if transformation == "boxcox":
        if (
            boxcox_param is None
            or isinstance(boxcox_param, bool)
            or not isinstance(boxcox_param, (int, float))
            or not math.isfinite(boxcox_param)
        ):
            raise UsageError(
                title="Box-Cox stepwise needs a fixed boxcox_param",
                detail=(
                    "Under Box-Cox, ML likelihoods are only comparable across covariates "
                    "at the same lambda."
                ),
                param="boxcox_param",
                got=boxcox_param,
                hint="Pass a finite boxcox_param=, or use transformation='log' or 'none'.",
            )
    elif boxcox_param is not None:
        raise UsageError(
            title="boxcox_param requires transformation='boxcox'",
            detail=f"Got transformation={transformation!r} with boxcox_param={boxcox_param!r}.",
            param="boxcox_param",
            got=boxcox_param,
        )


def _transform_y(
    y_vec: np.ndarray,
    y_name: str,
    transformation: str,
    boxcox_param: float | None,
    transform_shift: float,
) -> np.ndarray:
    if transformation == "none":
        return y_vec
    y_shifted = y_vec + transform_shift
    if np.any(y_shifted <= 0):
        n_bad = int(np.sum(y_shifted <= 0))
        raise ModelError(
            title="Non-positive outcome under log/Box-Cox",
            detail=(
                f"{n_bad} value(s) of '{y_name}' are <= 0 after "
                f"transform_shift={transform_shift}. The '{transformation}' "
                "transformation needs a strictly positive outcome; raise "
                "transform_shift or use transformation='none'."
            ),
        )
    if transformation == "log":
        return np.log(y_shifted)
    assert boxcox_param is not None
    lmbda = float(boxcox_param)
    # Match boxcox_transform's near-zero threshold so ML fits agree with ebp().
    if abs(lmbda) < 1e-4:
        return np.log(y_shifted)
    return (np.power(y_shifted, lmbda) - 1.0) / lmbda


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
