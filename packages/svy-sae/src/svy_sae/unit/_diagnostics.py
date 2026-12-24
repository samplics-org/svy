"""Unit-level diagnostics computed at fit time, and the rules that turn them into findings."""

from __future__ import annotations

import numpy as np

from svy_sae.area._diagnostics import _collinearity, _corr_test, _head, _normality, _vif
from svy_sae.results import Diagnostics, DiagTest, Finding, FitSettings


def unit_diagnostics(
    *,
    y: np.ndarray,
    X: np.ndarray,
    area_index: np.ndarray,
    rows: np.ndarray,
    unit_areas: list,
    areas: list,
    sampled: np.ndarray,
    names: list[str],
    beta: np.ndarray,
    sigma_e2: float,
    sigma_u2: float,
    settings: FitSettings,
    extra_tests: list[DiagTest] = (),
) -> Diagnostics:
    """Per-unit and per-area tables and model-level tests on the model (transformed) scale.

    `area_index` maps units to sampled areas 0..m-1; `sampled[k]` is that index for
    `areas[k]`, or -1 for an area without sample. `names` label the columns of X.
    """
    N, p = X.shape
    m = int(area_index.max()) + 1
    n = np.bincount(area_index, minlength=m).astype(float)
    # V_i^-1 = (I - w_i 11') / sigma_e^2 for the random-intercept model.
    w = sigma_u2 / (sigma_e2 + n * sigma_u2)
    wu = w[area_index]

    xb = X @ beta
    r = y - xb
    r_sum = np.bincount(area_index, weights=r, minlength=m)
    u_hat = w * r_sum  # = gamma_i * mean residual
    Qr = (r - wu * r_sum[area_index]) / sigma_e2
    S = np.column_stack([np.bincount(area_index, weights=X[:, j], minlength=m) for j in range(p)])
    QX = (X - wu[:, None] * S[area_index]) / sigma_e2
    A = (X.T @ X - (S.T * w) @ S) / sigma_e2
    A_inv = np.linalg.inv(A)

    # Case deletion at fixed variance parameters, by the mean-shift outlier identity:
    # deleting a set of units shifts beta by A^-1 (QX)_s' P_ss^-1 (Py)_s, with Py = Qr.
    h = np.sum((QX @ A_inv) * QX, axis=1)
    P_jj = (1 - wu) / sigma_e2 - h
    with np.errstate(divide="ignore", invalid="ignore"):
        cooks_unit = Qr**2 * h / (p * P_jj**2)
    # A whole area by its information, X_i' V_i^-1 X_i: P_ss above would be n_i x n_i.
    cooks_area = np.full(m, np.nan)
    if m > 1:
        is_sorted = bool(np.all(area_index[:-1] <= area_index[1:]))
        order = None if is_sorted else np.argsort(area_index, kind="stable")
        n_int = n.astype(int)
        stops = np.cumsum(n_int)
        for i, (lo, hi) in enumerate(zip(stops - n_int, stops)):
            s = slice(lo, hi) if is_sorted else order[lo:hi]
            shift = np.linalg.solve(A - X[s].T @ QX[s], X[s].T @ Qr[s])
            cooks_area[i] = shift @ A @ shift / p

    fitted = xb + u_hat[area_index]
    resid = r - u_hat[area_index]
    # The checks use conditional residuals, as sae does: marginal ones still carry u_i.
    resid_std = resid / np.sqrt(sigma_e2)
    units: dict[str, list] = {
        "row": [int(v) for v in rows],
        "area": list(unit_areas),
        "y": _floats(y),
        "fitted_marginal": _floats(xb),
        "fitted_conditional": _floats(fitted),
        "resid_marginal": _floats(r),
        "resid_conditional": _floats(resid),
        "resid_pearson": _floats(r / np.sqrt(sigma_e2)),
        "resid_std": _floats(resid_std),
        "cooks_d": _floats(cooks_unit),
    }
    covariates = [(j, name) for j, name in enumerate(names) if name != "Intercept"]
    for j, name in covariates:
        units[f"x_{name}"] = _floats(X[:, j])

    u_std = (u_hat - u_hat.mean()) / u_hat.std(ddof=1) if m > 1 else np.full(m, np.nan)

    def take(v):
        return [None if k < 0 or not np.isfinite(v[k]) else float(v[k]) for k in sampled]

    table = {
        "area": list(areas),
        "in_sample": [bool(k >= 0) for k in sampled],
        "n": [int(n[k]) if k >= 0 else 0 for k in sampled],
        "u_hat": take(u_hat),
        "u_std": take(u_std),
        "cooks_d": take(cooks_area),
    }

    var_fixed = float(np.var(xb, ddof=1))
    total = var_fixed + sigma_u2 + sigma_e2
    tests = _normality("residuals", resid_std) + _normality("area_effects", u_hat)
    tests += [
        DiagTest("r2_marginal", "model", var_fixed / total),
        DiagTest("r2_conditional", "model", (var_fixed + sigma_u2) / total),
        DiagTest("icc", "model", sigma_u2 / (sigma_u2 + sigma_e2)),
        # Not against each covariate: the GLS equations make that correlation exactly 0.
        _corr_test("resid_vs_fitted", resid_std, fitted),
    ]
    tests += _vif(X, covariates)
    tests += list(extra_tests)

    return Diagnostics(
        table=table, tests=tests, settings=settings, n_params=p, units=units, level="unit"
    )


def _floats(v) -> list:
    return [None if not np.isfinite(x) else float(x) for x in np.asarray(v, dtype=float)]


def apply_unit_rules(
    d: Diagnostics,
    *,
    alpha: float,
    cooks_max: float | None,
    boundary_tol: float,
    vif_max: float,
) -> list[Finding]:
    found: list[Finding] = _collinearity(d, vif_max)
    t = {x.name: x for x in d.tests}
    icc = t["icc"].statistic
    if icc is not None and icc < boundary_tol:
        found.append(
            Finding(
                "SAE_SIGMA_U_BOUNDARY",
                "warning",
                "Area variance at the boundary",
                f"The intra-area correlation is {icc:.2g}, so the estimates are close to synthetic.",
                "Check the covariates; the MSE ignores the uncertainty of a boundary estimate.",
            )
        )
    for applies_to, label in (("residuals", "Unit residuals"), ("area_effects", "Area effects")):
        sw = t.get(f"shapiro_{applies_to}")
        if sw is not None and sw.p_value < alpha:
            found.append(
                Finding(
                    f"SAE_NONNORMAL_{applies_to.upper()}",
                    "warning",
                    f"{label} not normal",
                    f"Shapiro-Wilk W = {sw.statistic:.3f}, p = {sw.p_value:.3g} < {alpha}.",
                    "Check to_polars('units') and to_polars('diagnostics'); a transformation "
                    "may help.",
                )
            )
    sampled = [i for i, s in enumerate(d.table["in_sample"]) if s]
    limit = 4 / len(sampled) if cooks_max is None else cooks_max
    influential = [d.table["area"][i] for i in sampled if (d.table["cooks_d"][i] or 0) > limit]
    if influential:
        found.append(
            Finding(
                "SAE_INFLUENTIAL_AREAS",
                "warning",
                f"{len(influential)} influential areas",
                f"Cook's distance above {limit:.3g}: {_head(influential)}.",
                "Refit without them to see how much the estimates move.",
            )
        )
    return found
