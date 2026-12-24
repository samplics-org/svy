"""Rao-Yu and dynamic Fay-Herriot (AR(1) area-by-time effects) on the shared assembly."""

import logging
import warnings

from pathlib import Path

import numpy as np

from svy.errors import ModelError, ModelWarning, UsageError
from svy_sae._common.utils import optimization_failed
from svy_sae.area import _results
from svy_sae.kernels.area.temporal import effects, fit_temporal, mse_temporal
from svy_sae.results import SAEResults, SAEStats, VarianceComponent
from svy_sae.specs import Dynamic


log = logging.getLogger(__name__)

_PACKAGE_DIR = str(Path(__file__).parents[1])


def _names(random) -> tuple[str, str]:
    return ("Dynamic", "dynamic") if isinstance(random, Dynamic) else ("AR1", "Rao-Yu")


def check_options(random, time, spec, benchmark, mse) -> None:
    cls, model = _names(random)
    if time is None:
        raise UsageError(
            title=f"random={cls}() needs time=",
            detail=f"The {model} model is fitted on a panel; name the period column.",
            param="time",
            hint="Pass time='year' (one row per area and period).",
        )
    for given, name in ((spec, "transformation"), (benchmark, "benchmark")):
        if given is not None:
            raise UsageError(
                title=f"{name} is not available with random={cls}() yet",
                detail=f"The {model} model is built without {name}.",
                param=name,
            )
    if mse != "analytical":
        raise UsageError(
            title=f"No bootstrap MSE with random={cls}() yet",
            detail=f"The {model} MSE is the Prasad-Rao approximation.",
            param="mse",
            got=mse,
            expected="analytical",
        )


def _layout(area_ids, periods, random):
    """Area and period index of each row; the panel must be balanced."""
    cls, model = _names(random)
    # The dynamic model's covariance is not stationary, so two periods already have three
    # distinct moments for its three parameters.
    needed = 2 if cls == "Dynamic" else 3
    areas = sorted(set(area_ids), key=_order)
    times = sorted(set(periods), key=_order)
    if len(times) < needed:
        raise ModelError(
            title="Too few periods",
            detail=(
                f"The panel has {len(times)} period{'s' if len(times) > 1 else ''}; the "
                f"{model} model needs at least {needed} to tell the area variance, the AR(1) "
                "variance and rho apart."
            ),
            hint=f"Fit each period with the standard model: drop time= and random={cls}().",
        )
    a_index = {a: i for i, a in enumerate(areas)}
    t_index = {t: i for i, t in enumerate(times)}
    ia = np.array([a_index[a] for a in area_ids])
    it = np.array([t_index[t] for t in periods])
    counts = np.zeros((len(areas), len(times)), dtype=int)
    np.add.at(counts, (ia, it), 1)
    if (counts > 1).any():
        dup = [(areas[i], times[j]) for i, j in zip(*np.nonzero(counts > 1))]
        raise ModelError(
            title="Repeated area and period",
            detail=f"{dup[:5]} appear more than once; the panel needs one row per pair.",
        )
    if (counts == 0).any():
        gaps = [areas[i] for i in np.nonzero((counts == 0).any(axis=1))[0]]
        raise ModelError(
            title="Unbalanced panel",
            detail=(
                f"Areas {gaps[:5]}{' ...' if len(gaps) > 5 else ''} lack some of the "
                f"{len(times)} periods; the {model} model needs every area in every period."
            ),
        )
    return areas, times, ia, it


def _order(v):
    return (0, v, "") if isinstance(v, (int, float)) else (1, 0, str(v))


def _warn_rho_above_one(rho: float, se: float) -> None:
    # Not on the estimate alone: when rho is 1, it is above 1 half of the time.
    low, high = rho - 1.96 * se, rho + 1.96 * se
    if low <= 1:
        return
    warnings.warn(
        ModelWarning(
            title="rho is above 1: areas move apart over time",
            detail=(
                f"rho is {rho:.3f} (95% interval {low:.3f} to {high:.3f}). An area's gap from "
                f"its regression prediction grows by about {rho - 1:.1%} each period. "
                "If y grows in proportion to its level, fit log(y) with variance D / y**2. "
                "Otherwise look for a missing covariate."
            ),
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )


def fit(
    random,
    *,
    y,
    area_ids,
    periods,
    area_dtype,
    n_out_of_sample,
    area_match,
    y_vec,
    D_vec,
    X_mat,
    names,
    method,
    tol,
    max_iter,
) -> SAEResults:
    if n_out_of_sample:
        raise UsageError(
            title=f"No out-of-sample areas with random={_names(random)[0]}() yet",
            detail=f"pop_data adds {n_out_of_sample} area-periods without direct estimates.",
            param="pop_data",
        )
    dynamic = isinstance(random, Dynamic)
    fixed_rho = float(random.rho) if dynamic and random.rho is not None else None
    areas, times, ia, it = _layout(area_ids, periods, random)
    m, T, p = len(areas), len(times), X_mat.shape[1]
    X, y_p, D = np.zeros((m, T, p)), np.zeros((m, T)), np.zeros((m, T))
    X[ia, it], y_p[ia, it], D[ia, it] = X_mat, y_vec, D_vec

    # Scaled for the optimizer as in the other area-level models.
    y_scale = float(np.std(y_vec)) or 1.0
    X_scales = np.ones(p)
    X_scales[1:] = np.where(X_mat[:, 1:].std(axis=0) > 1e-8, X_mat[:, 1:].std(axis=0), 1.0)
    fit_s = fit_temporal(
        X / X_scales, y_p / y_scale, D / y_scale**2, method, tol, max_iter, dynamic, fixed_rho
    )
    if not fit_s["converged"]:
        raise optimization_failed()
    s2u, s2v, rho = fit_s["sigma_u2"] * y_scale**2, fit_s["sigma_v2"] * y_scale**2, fit_s["rho"]
    beta = y_scale * fit_s["beta"] / X_scales
    pred = fit_s["pred"] * y_scale

    mse, beta_cov, info_inv = mse_temporal(
        X, D, s2u, s2v, rho, method, dynamic, rho_fixed=fixed_rho is not None
    )
    se = np.sqrt(np.clip(np.diag(info_inv), 0, None))
    components = [
        VarianceComponent(name="area", kind="variance", est=s2v, se=float(se[1])),
        VarianceComponent(name="area_time", kind="variance", est=s2u, se=float(se[0])),
    ]
    if fixed_rho is None:
        components.append(
            VarianceComponent(name="rho_time", kind="correlation", est=rho, se=float(se[2]))
        )
        if dynamic:
            _warn_rho_above_one(rho, float(se[2]))

    C, S = effects(T, s2u, s2v, rho, dynamic)
    V = S + (C * D[:, None, :]) @ C.T
    r = (y_p - X @ beta) @ C.T
    loglik = -0.5 * (
        m * T * np.log(2 * np.pi)
        + np.linalg.slogdet(V)[1].sum()
        + np.einsum("dt,dt->", r, np.linalg.solve(V, r[:, :, None])[:, :, 0])
    )
    n, k = m * T, p + len(components)

    label = "Dynamic Fay-Herriot" if dynamic else "Rao-Yu Fay-Herriot, AR(1)"
    if fixed_rho is not None:
        label += f", rho={fixed_rho:g}"
    rows = [(areas[i], pred[i, j], mse[i, j], True, times[j]) for i in range(m) for j in range(T)]
    log.info(f"{_names(random)[1]}: rho={rho:.3f}, sigma_v^2={s2v:.4g}, sigma_u^2={s2u:.4g}")
    return SAEResults(
        level="Area Level",
        y=y,
        model_type=f"{label} (MSE: Prasad-Rao)",
        stats=SAEStats(
            method=method,
            n_obs=n,
            n_areas=m,
            log_likelihood=float(loglik),
            aic=float(-2 * loglik + 2 * k),
            bic=float(-2 * loglik + k * np.log(n)),
            kic=float(-2 * loglik + 3 * k),
        ),
        fixed_effects=_results.fixed_effects(names, beta, np.sqrt(np.diag(beta_cov))),
        variance_components=components,
        prediction=_results.predictions(rows),
        area_match=area_match,
        _area_dtype=area_dtype,
    )
