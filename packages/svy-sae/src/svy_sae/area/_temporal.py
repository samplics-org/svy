"""Rao-Yu Fay-Herriot (AR(1) area-by-time effects) on top of the shared area-level assembly."""

import logging

import numpy as np

from svy.errors import ModelError, UsageError
from svy_sae._common.utils import optimization_failed
from svy_sae.area import _results
from svy_sae.kernels.area.temporal import fit_rao_yu, mse_rao_yu
from svy_sae.results import SAEResults, SAEStats, VarianceComponent


log = logging.getLogger(__name__)


def check_options(time, spec, benchmark, mse) -> None:
    if time is None:
        raise UsageError(
            title="random=AR1() needs time=",
            detail="The Rao-Yu model is fitted on a panel; name the period column.",
            param="time",
            hint="Pass time='year' (one row per area and period).",
        )
    for given, name in ((spec, "transformation"), (benchmark, "benchmark")):
        if given is not None:
            raise UsageError(
                title=f"{name} is not available with random=AR1() yet",
                detail=f"The Rao-Yu model is built without {name}.",
                param=name,
            )
    if mse != "analytical":
        raise UsageError(
            title="No bootstrap MSE with random=AR1() yet",
            detail="The Rao-Yu MSE is the Prasad-Rao approximation.",
            param="mse",
            got=mse,
            expected="analytical",
        )


def _layout(area_ids, periods):
    """Area and period index of each row; the panel must be balanced."""
    areas = sorted(set(area_ids), key=_order)
    times = sorted(set(periods), key=_order)
    if len(times) < 3:
        raise ModelError(
            title="Too few periods",
            detail=(
                f"The panel has {len(times)} period{'s' if len(times) > 1 else ''}; the "
                "Rao-Yu model needs at least 3 to tell the area variance, the AR(1) "
                "variance and rho apart."
            ),
            hint="Fit each period with the standard model: drop time= and random=AR1().",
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
                f"{len(times)} periods; the Rao-Yu model needs every area in every period."
            ),
        )
    return areas, times, ia, it


def _order(v):
    return (0, v, "") if isinstance(v, (int, float)) else (1, 0, str(v))


def fit(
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
            title="No out-of-sample areas with random=AR1() yet",
            detail=f"pop_data adds {n_out_of_sample} area-periods without direct estimates.",
            param="pop_data",
        )
    areas, times, ia, it = _layout(area_ids, periods)
    m, T, p = len(areas), len(times), X_mat.shape[1]
    X, y_p, D = np.zeros((m, T, p)), np.zeros((m, T)), np.zeros((m, T))
    X[ia, it], y_p[ia, it], D[ia, it] = X_mat, y_vec, D_vec

    # Scaled for the optimizer as in the other area-level models.
    y_scale = float(np.std(y_vec)) or 1.0
    X_scales = np.ones(p)
    X_scales[1:] = np.where(X_mat[:, 1:].std(axis=0) > 1e-8, X_mat[:, 1:].std(axis=0), 1.0)
    fit_s = fit_rao_yu(X / X_scales, y_p / y_scale, D / y_scale**2, method, tol, max_iter)
    if not fit_s["converged"]:
        raise optimization_failed()
    s2u, s2v, rho = fit_s["sigma_u2"] * y_scale**2, fit_s["sigma_v2"] * y_scale**2, fit_s["rho"]
    beta = y_scale * fit_s["beta"] / X_scales
    pred = fit_s["pred"] * y_scale

    mse, beta_cov, info_inv = mse_rao_yu(X, D, s2u, s2v, rho, method)
    se = np.sqrt(np.clip(np.diag(info_inv), 0, None))
    components = [
        VarianceComponent(name="area", kind="variance", est=s2v, se=float(se[1])),
        VarianceComponent(name="area_time", kind="variance", est=s2u, se=float(se[0])),
        VarianceComponent(name="rho_time", kind="correlation", est=rho, se=float(se[2])),
    ]

    lag = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    V = s2u * rho**lag / (1 - rho**2) + s2v + D[:, :, None] * np.eye(T)
    r = y_p - X @ beta
    loglik = -0.5 * (
        m * T * np.log(2 * np.pi)
        + np.linalg.slogdet(V)[1].sum()
        + np.einsum("dt,dt->", r, np.linalg.solve(V, r[:, :, None])[:, :, 0])
    )
    n, k = m * T, p + 3

    rows = [(areas[i], pred[i, j], mse[i, j], True, times[j]) for i in range(m) for j in range(T)]
    log.info(f"Rao-Yu: rho={rho:.3f}, sigma_v^2={s2v:.4g}, sigma_u^2={s2u:.4g}")
    return SAEResults(
        level="Area Level",
        y=y,
        model_type="Rao-Yu Fay-Herriot, AR(1) (MSE: Prasad-Rao)",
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
