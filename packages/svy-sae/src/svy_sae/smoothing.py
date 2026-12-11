"""Generalized variance functions: smooth direct sampling variances before an area-level fit."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
import polars as pl

from svy.errors import ModelError, UsageError
from svy_sae._common import options


_RESPONSE = "_svy_sae_v"
_WEIGHT = "_svy_sae_w"
_ROW = "_svy_sae_row"


def smooth_variance(
    data: pl.DataFrame,
    *,
    x: str | Sequence[str],
    variance: str | None = None,
    se: str | None = None,
    df: str | None = None,
    method: Literal["gamma", "loglinear", "loglinear_ratio"] = "gamma",
    name: str = "variance_smoothed",
    diagnostics: bool = False,
) -> pl.DataFrame:
    """Return `data` with a column of smoothed variances, one row per domain.

    Domains with a zero or missing variance are predicted, not fitted.

    Parameters
    ----------
    data
        One row per domain, with the direct variance or standard error and the
        covariates of the variance model.
    x
        Covariates of the variance model.
    variance, se
        Column of direct variances, or of standard errors; give exactly one.
    df
        Column of degrees of freedom, used as precision weights. Pass it when some
        domains have df = 0: they are then left out of the fit, while their
        variance, ~1e-25 rather than 0, would otherwise be fitted.
    method
        "gamma", a Gamma GLM with log link, so E[v] = exp(z'a) needs no correction;
        "loglinear", OLS on log v back-transformed as exp(z'a), the median;
        "loglinear_ratio" scales that by sum(v) / sum(exp(z'a)) (Rivest and
        Belmonte 2000).
    name
        Name of the new column.
    diagnostics
        Also return `name`_leverage, each domain's hat value, and `name`_loo, its
        smoothed variance refitted without it: one refit per fitted domain.
    """
    if (variance is None) == (se is None):
        raise UsageError(
            title="Give the variance or the standard error",
            detail="Exactly one of variance= and se= names the column to smooth.",
            param="variance / se",
            got={"variance": variance, "se": se},
            hint="Pass se='se' for svy's estimation output.",
        )
    method = options.normalize(method, options.SMOOTHING, "method")
    x = [x] if isinstance(x, str) else list(x)

    v = pl.col(variance) if variance is not None else pl.col(se) ** 2
    w = pl.col(df).cast(pl.Float64) if df is not None else pl.lit(1.0)
    frame = data.with_columns(
        v.cast(pl.Float64).alias(_RESPONSE), w.alias(_WEIGHT)
    ).with_row_index(_ROW)

    if frame.select(pl.any_horizontal(pl.col(x).is_null()).any()).item():
        raise ModelError(
            title="Null covariates",
            detail=f"Covariates {x} have nulls, so those domains cannot be smoothed.",
        )
    # A zero variance (p = 0 or 1) or a missing one carries no information on its size;
    # those domains are predicted, not fitted.
    usable = pl.col(_RESPONSE).is_not_null() & (pl.col(_RESPONSE) > 0) & (pl.col(_WEIGHT) > 0)
    fit = frame.filter(usable)
    if fit.height <= len(x) + 1:
        raise ModelError(
            title="Too few domains to smooth",
            detail=(
                f"{fit.height} domains have a positive variance, not enough for "
                f"{len(x) + 1} coefficients."
            ),
        )

    smoothed = _predict(fit, frame, x, method)
    out = data.with_columns(pl.Series(name, smoothed))
    if not diagnostics:
        return out

    rows = fit[_ROW].to_numpy()
    leverage = np.full(frame.height, np.nan)
    leverage[rows] = _leverage(fit, x)
    loo = smoothed.copy()
    for i, row in enumerate(rows):
        keep = np.arange(fit.height) != i
        loo[row] = _predict(fit.filter(pl.Series(keep)), fit[i], x, method)[0]
    return out.with_columns(
        pl.Series(f"{name}_leverage", leverage).fill_nan(None),
        pl.Series(f"{name}_loo", loo),
    )


def _predict(fit: pl.DataFrame, rows: pl.DataFrame, x: list[str], method: str) -> np.ndarray:
    """Smoothed variances of `rows` from a model fitted on `fit`."""
    if method == "gamma":
        model = _glm(fit, x, _RESPONSE, family="gamma", link="log")
        return np.asarray(model.predict(rows).est, dtype=float)
    model = _glm(fit.with_columns(pl.col(_RESPONSE).log()), x, _RESPONSE, family="gaussian")
    smoothed = np.exp(np.asarray(model.predict(rows).est, dtype=float))
    if method == "loglinear_ratio":
        smoothed *= fit[_RESPONSE].sum() / np.exp(model.predict(fit).est).sum()
    return smoothed


def _leverage(fit: pl.DataFrame, x: list[str]) -> np.ndarray:
    """Diagonal of the weighted hat matrix; a log-link Gamma's working weights are the priors."""
    Z = np.column_stack([np.ones(fit.height), *(fit[c].to_numpy() for c in x)])
    q, _ = np.linalg.qr(Z * np.sqrt(fit[_WEIGHT].to_numpy())[:, None])
    return (q**2).sum(axis=1)


def _glm(fit: pl.DataFrame, x: list[str], y: str, **kw):
    import svy

    sample = svy.Sample(data=fit, design=svy.Design(wgt=_WEIGHT))
    # The default tol stops 1e-5 short on variances of order 1e-4.
    return sample.glm.continuous(y, x=x, tol=1e-12, max_iter=200, **kw)
