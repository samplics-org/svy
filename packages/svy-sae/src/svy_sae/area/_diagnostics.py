"""Area-level diagnostics computed at fit time, and the rules that turn them into findings."""

from __future__ import annotations

import numpy as np

from svy_sae.results import Diagnostics, DiagTest, Finding, FitSettings


def area_diagnostics(
    *,
    areas: list,
    order: list[int],
    n_in: int,
    y_t: np.ndarray,
    D_t: np.ndarray,
    est_t: np.ndarray,
    X: np.ndarray,
    X_out: np.ndarray,
    names: list[str],
    beta: np.ndarray,
    sigma_u2: float,
    pred: np.ndarray,
    mse: np.ndarray,
    y: np.ndarray,
    D: np.ndarray,
    transformed: bool,
    pred_unbenchmarked: np.ndarray | None,
    settings: FitSettings,
    benchmark=None,
) -> Diagnostics:
    """Per-area table and model-level tests; arrays are sampled areas first, then the rest.

    Model-scale quantities (y_t, D_t, est_t) equal the original ones without a transformation.
    """
    from scipy import stats

    n_out = len(X_out)
    m, p = X.shape
    synthetic_in = X @ beta
    gamma = sigma_u2 / (sigma_u2 + D_t)
    u_hat = gamma * (y_t - synthetic_in)
    resid = (y_t - est_t) / np.sqrt(D_t)
    u_std = (u_hat - u_hat.mean()) / u_hat.std(ddof=1) if m > 1 else np.full(m, np.nan)

    cooks = _cooks_distance(X, y_t, D_t, beta, sigma_u2)

    def full(in_vals, out_vals=None):
        tail = [None] * n_out if out_vals is None else list(out_vals)
        vals = list(np.asarray(in_vals, dtype=float)) + tail
        return [
            None if v is None or not np.isfinite(v) else float(v) for v in (vals[i] for i in order)
        ]

    with np.errstate(divide="ignore", invalid="ignore"):  # an estimate of 0 has no CV
        cv = np.sqrt(mse) / pred
        direct_cv = np.sqrt(D) / np.abs(y)

    table: dict[str, list] = {
        "area": [areas[i] for i in order],
        "in_sample": [i < n_in for i in order],
        "pred": full(pred[:n_in], pred[n_in:]),
        "mse": full(mse[:n_in], mse[n_in:]),
        "cv": full(cv[:n_in], cv[n_in:]),
    }
    if pred_unbenchmarked is not None:
        table["pred_unbenchmarked"] = full(pred_unbenchmarked[:n_in], pred_unbenchmarked[n_in:])
    table["direct"] = full(y)
    table["direct_var"] = full(D)
    table["direct_cv"] = full(direct_cv)
    if transformed:
        table["direct_t"] = full(y_t)
        table["direct_var_t"] = full(D_t)
    table["synthetic"] = full(synthetic_in, X_out @ beta)
    table["fitted"] = full(est_t, X_out @ beta)  # model scale, before benchmarking
    table["gamma"] = full(gamma, np.zeros(n_out))
    table["u_hat"] = full(u_hat)
    table["u_std"] = full(u_std)
    table["resid_std"] = full(resid)
    table["cooks_d"] = full(cooks)
    for j, name in enumerate(names, start=1):
        table[f"x_{name}"] = full(X[:, j], X_out[:, j])

    tests = _normality("residuals", resid) + _normality("area_effects", u_hat)
    tests += _r_squared(y_t, D_t, X)
    brown = np.sum((y - pred[:n_in]) ** 2 / (D + mse[:n_in]))
    tests.append(
        DiagTest("brown", "model", float(brown), float(n_in), float(stats.chi2.sf(brown, n_in)))
    )
    tests.append(DiagTest("synthetic_direct_correlation", "model", _corr(synthetic_in, y_t)))
    tests.append(DiagTest("sigma_u2_to_median_d", "model", float(sigma_u2 / np.median(D_t))))
    # Against x'b, not the EBLUP: the EBLUP contains the residual itself.
    tests.append(_corr_test("resid_vs_synthetic", resid, synthetic_in))
    for j, name in enumerate(names, start=1):
        tests.append(_corr_test(f"resid_vs_{name}", resid, X[:, j]))
    tests += _vif(X, list(enumerate(names, start=1)))

    return Diagnostics(
        table=table, tests=tests, settings=settings, n_params=p, benchmark=benchmark
    )


def _cooks_distance(X, y_t, D_t, beta, sigma_u2) -> np.ndarray:
    """Case deletion for GLS with sigma_u^2 held at its estimate: closed form, no refits."""
    m, p = X.shape
    # Without residual degrees of freedom (m <= p) deleting an area is undefined.
    if m <= p:
        return np.full(m, np.nan)
    Vi = 1.0 / (sigma_u2 + D_t)
    A_inv = np.linalg.pinv((X.T * Vi) @ X)
    h = Vi * np.sum((X @ A_inv) * X, axis=1)
    r = y_t - X @ beta
    with np.errstate(divide="ignore", invalid="ignore"):
        cooks = (r**2 * Vi) * h / (p * (1 - h) ** 2)
    # Leverage 1 (the area alone fixes a coefficient): r and 1 - h are both rounding error.
    return np.where(1 - h > np.sqrt(np.finfo(float).eps), cooks, np.nan)


def _normality(applies_to: str, values: np.ndarray) -> list[DiagTest]:
    from scipy import stats

    # Biased moments, kurtosis not in excess (normal = 3).
    out = [
        DiagTest(f"skewness_{applies_to}", applies_to, float(stats.skew(values, bias=True))),
        DiagTest(
            f"kurtosis_{applies_to}",
            applies_to,
            float(stats.kurtosis(values, fisher=False, bias=True)),
        ),
    ]
    # Shapiro-Wilk is defined for 3 to 5000 values; scipy's p is unreliable past it.
    if 3 <= len(values) <= 5000 and np.ptp(values) > 0:
        w, pv = stats.shapiro(values)
        out.insert(0, DiagTest(f"shapiro_{applies_to}", applies_to, float(w), None, float(pv)))
    return out


def _r_squared(y: np.ndarray, D: np.ndarray, X: np.ndarray) -> list[DiagTest]:
    """Adjusted R^2 of OLS on X, and the FH R^2 of Lahiri and Suntornchost (2015)."""
    from scipy import special

    m, p = X.shape
    if m <= p:
        return []
    XtX_inv = np.linalg.inv(X.T @ X)
    resid = y - X @ (XtX_inv @ (X.T @ y))
    mse = resid @ resid / (m - p)
    mst = np.sum((y - y.mean()) ** 2) / (m - 1)
    h = np.sum((X @ XtX_inv) * X, axis=1)
    d_w = np.sum((1 - h) * D) / (m - p)

    if not (mse > 0 and mst > 0):
        return []

    # log of hxb(M, d) = 2M / (1 + exp(2d / M)); exp overflows once d >> M.
    def log_hxb(mean_sq, d):
        return np.log(2 * mean_sq) + special.log_expit(-2 * d / mean_sq)

    adj_r2 = 1 - mse / mst
    fh_r2 = 1 - np.exp(log_hxb(mse, d_w) - log_hxb(mst, D.mean()))
    if p == 1:  # x'b is the mean, so both are 0 but the subtractions leave rounding noise
        adj_r2 = fh_r2 = 0.0
    return [
        DiagTest("adj_r2", "model", float(adj_r2)),
        DiagTest("fh_r2", "model", float(fh_r2)),
    ]


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _corr_test(name: str, resid: np.ndarray, other: np.ndarray) -> DiagTest:
    from scipy import stats

    if len(resid) < 3 or np.ptp(resid) == 0 or np.ptp(other) == 0:
        return DiagTest(name, "residuals", None)
    res = stats.pearsonr(resid, other)
    return DiagTest(name, "residuals", float(res.statistic), None, float(res.pvalue))


def _vif(X: np.ndarray, covariates: list[tuple[int, str]]) -> list[DiagTest]:
    """Variance inflation factor 1 / (1 - R^2) of each covariate on the others."""
    if not covariates:
        return []
    cols = [j for j, _ in covariates]
    sub = X[:, cols]
    varying = np.ptp(sub, axis=0) > 0
    k = int(varying.sum())
    vifs = np.full(len(covariates), np.nan)
    if k == 1:
        vifs[varying] = 1.0
    elif k > 1:
        Xc = sub[:, varying]
        Xc = Xc - Xc.mean(axis=0)
        norms = np.linalg.norm(Xc, axis=0)
        corr = (Xc / norms).T @ (Xc / norms)
        # Inverse correlation matrix gives all VIFs in O(N p^2 + p^3); fall back to
        # per-column lstsq only when near-singular so collinearity reports exact inf.
        if np.linalg.cond(corr) < 1e10:
            vifs[varying] = np.diag(np.linalg.inv(corr))
        else:
            var_idx = np.flatnonzero(varying)
            ones = np.ones((X.shape[0], 1))
            for idx in var_idx:
                j = cols[idx]
                x = X[:, j]
                others = np.hstack([ones, X[:, [c for c in cols if c != j]]])
                resid = x - others @ np.linalg.lstsq(others, x, rcond=None)[0]
                unexplained = (resid @ resid) / ((x - x.mean()) ** 2).sum()
                vifs[idx] = 1 / unexplained if unexplained > 1e-12 else float("inf")
    return [
        DiagTest(f"vif_{name}", "covariates", None if not varying[i] else float(vifs[i]))
        for i, (_, name) in enumerate(covariates)
    ]


def _collinearity(d: Diagnostics, vif_max: float) -> list[Finding]:
    high = [
        x.name.removeprefix("vif_")
        for x in d.tests
        if x.name.startswith("vif_") and x.statistic is not None and x.statistic > vif_max
    ]
    if not high:
        return []
    return [
        Finding(
            "SAE_COLLINEARITY",
            "warning",
            f"{len(high)} collinear covariates",
            f"Variance inflation factor above {vif_max:g}: {_head(high)}.",
            "Drop or combine covariates that measure the same thing: their coefficients "
            "and standard errors are unstable.",
        )
    ]


def calibration(d: Diagnostics, *, targets, sizes, area, size, group, target):
    import polars as pl

    from svy_sae._common.benchmark import resolve_benchmark
    from svy_sae.specs import Benchmark

    # The Benchmark spec is reused for its checks and alignment; its method plays no part.
    spec = Benchmark(
        method="ratio",
        targets=targets,
        sizes=sizes,
        area=area,
        size=size,
        group=group,
        target=target,
    )
    areas = d.table["area"]
    r = resolve_benchmark(spec, areas, pl.Series(areas).dtype)
    pred = np.asarray(d.table["pred"], dtype=float)
    aggregate = np.bincount(r.group_index, weights=r.weights * pred, minlength=len(r.targets))
    return pl.DataFrame(
        {group or "group": r.labels, "target": r.targets, "aggregate": aggregate}
    ).with_columns(difference=pl.col("aggregate") / pl.col("target") - 1)


def apply_rules(
    d: Diagnostics,
    *,
    alpha: float,
    cv_max: float,
    boundary_tol: float,
    cooks_max: float | None,
    shift_max: float,
    vif_max: float,
) -> list[Finding]:
    found: list[Finding] = _collinearity(d, vif_max)
    t = {x.name: x for x in d.tests}
    rows = list(zip(*d.table.values()))
    col = {k: i for i, k in enumerate(d.table)}
    sampled = [r for r in rows if r[col["in_sample"]]]

    ratio = t["sigma_u2_to_median_d"].statistic
    if ratio is not None and ratio < boundary_tol:
        found.append(
            Finding(
                "SAE_SIGMA_U_BOUNDARY",
                "warning",
                "Area variance at the boundary",
                f"sigma_u^2 is {ratio:.2g} of the median sampling variance, so the "
                "estimates are close to synthetic.",
                "Check the covariates and the sampling variances; the MSE ignores the "
                "uncertainty of a boundary estimate.",
            )
        )
    for applies_to, label in (("residuals", "Residuals"), ("area_effects", "Area effects")):
        sw = t.get(f"shapiro_{applies_to}")
        if sw is not None and sw.p_value < alpha:
            found.append(
                Finding(
                    f"SAE_NONNORMAL_{applies_to.upper()}",
                    "warning",
                    f"{label} not normal",
                    f"Shapiro-Wilk W = {sw.statistic:.3f}, p = {sw.p_value:.3g} < {alpha}.",
                    "Check u_std and resid_std in to_polars('diagnostics'); a transformation may help.",
                )
            )
    limit = 4 / len(sampled) if cooks_max is None else cooks_max
    influential = [
        r[col["area"]]
        for r in sampled
        if r[col["cooks_d"]] is not None and r[col["cooks_d"]] > limit
    ]
    if influential:
        found.append(
            Finding(
                "SAE_INFLUENTIAL_AREAS",
                "warning",
                f"{len(influential)} influential areas",
                f"Cook's distance above {limit:.3g}: {_head(influential)}.",
                "AreaLevel.influence() refits without each to see how much the estimates move.",
            )
        )
    brown = t["brown"]
    if brown.p_value is not None and brown.p_value < alpha:
        found.append(
            Finding(
                "SAE_BIAS_VS_DIRECT",
                "warning",
                "Estimates depart from the direct estimates",
                f"Brown W = {brown.statistic:.4g} on {brown.df:.0f} df, p = {brown.p_value:.3g}.",
                "Compare pred with direct in to_polars('diagnostics').",
            )
        )
    high = [
        r[col["area"]] for r in rows if r[col["cv"]] is not None and abs(r[col["cv"]]) > cv_max
    ]
    if high:
        found.append(
            Finding(
                "SAE_HIGH_CV",
                "info",
                f"{len(high)} of {len(rows)} areas with CV above {cv_max}",
                f"Areas: {_head(high)}.",
            )
        )
    worse = [
        r[col["area"]]
        for r in sampled
        if None not in (r[col["cv"]], r[col["direct_cv"]])
        and abs(r[col["cv"]]) >= r[col["direct_cv"]]
    ]
    if worse:
        found.append(
            Finding(
                "SAE_NO_CV_GAIN",
                "warning",
                f"{len(worse)} sampled areas without a precision gain",
                f"Model CV at or above the direct CV: {_head(worse)}.",
            )
        )
    pattern = [
        x.name.removeprefix("resid_vs_")
        for x in d.tests
        if x.name.startswith("resid_vs_") and x.p_value is not None and x.p_value < alpha
    ]
    if pattern:
        found.append(
            Finding(
                "SAE_RESIDUAL_PATTERN",
                "warning",
                "Residuals correlate with the fit",
                f"Correlation with {pattern} at p < {alpha}.",
                "A covariate may be missing or mis-specified.",
            )
        )
    if d.benchmark is not None:
        b = d.benchmark
        moved = [
            g
            for g, tg, bf in zip(b.groups, b.targets, b.before)
            if bf and abs(tg / bf - 1) > shift_max
        ]
        if moved:
            found.append(
                Finding(
                    "SAE_BENCHMARK_LARGE",
                    "info",
                    f"Benchmarking moved {len(moved)} groups by more than {shift_max:.0%}",
                    f"Groups: {_head(moved)}.",
                )
            )
    return found


def _head(values: list, limit: int = 5) -> str:
    more = f" and {len(values) - limit} more" if len(values) > limit else ""
    return f"{values[:limit]}{more}"
