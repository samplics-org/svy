# src/svy/glm/_imputed.py
"""Models that use an imputed variable.

* With several imputations: fitted once per imputation, combined with Rubin's rules.
* Imputed once by svy: refitted under each replicate weight on values imputed again.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import math

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import msgspec
import numpy as np
import polars as pl

from svy.core.containers import FDist, TDist
from svy.core.data_prep import extract_where_cols
from svy.core.result_list import ResultList
from svy.core.variance_method import normalize_variance_method, resolve_variance_method
from svy.errors import Code, DataError, ModelError
from svy.errors._findings import merge_findings
from svy.glm.glm import GLMCoef, GLMFit, GLMStats
from svy.imputation._reimpute import Replicates
from svy.imputation._rubin import Pooled, joint_wald, pool, pool_rows, pooled_df
from svy.imputation._runs import Held, check_counts, under_version, views
from svy.metadata import MetadataStore


if TYPE_CHECKING:
    from svy.core.imputed import Imputed
    from svy.glm.base import GLM
    from svy.glm.multinomial import MultinomialFit
    from svy.glm.ordinal import OrdinalFit

    Fit = GLMFit | OrdinalFit | MultinomialFit

_F = TypeVar("_F", bound=Callable[..., Any])
_INTERCEPT = "_intercept_"


def accounts_for_imputation(fit: _F) -> _F:
    """Fit the model on each imputation when its call names an imputed variable."""

    @functools.wraps(fit)
    def wrapper(glm: GLM, y: Any, *, caller: str, x: Any = None, **given: Any) -> Any:
        records = glm._sample._imputation
        if not records:
            return fit(glm, y, caller=caller, x=x, **given)
        # Read here and by every fit, so an iterator is kept.
        x = list(x) if x else x
        names = {getattr(y, "name", y) if isinstance(y, (str, msgspec.Struct)) else None}
        names |= set(glm._collect_feature_cols(x or [], caller=caller))
        names |= set(extract_where_cols(given.get("where")))
        if isinstance(given.get("offset"), str):
            names.add(given["offset"])
        used = [r for r in records if r.y in names]
        if not used:
            return fit(glm, y, caller=caller, x=x, **given)
        check_counts(used, where=caller)
        given = {"y": y, "x": x, "caller": caller, **given}
        if used[0]._repeatable:
            return _reimputed(glm, fit, given, used, names)
        sample, held = glm._sample, Held()
        batched = _fit_mi_batched(glm, fit, given, used, held)
        fits = (
            batched
            if batched is not None
            else [fit(type(glm)(view), **given) for view in views(sample, used, held)]
        )
        return _reported(_combine(fits, caller=caller), sample, held, fits)

    return wrapper  # type: ignore[return-value]


def _fit_mi_batched(
    glm: GLM,
    fit: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Imputed],
    held: Held,
) -> list[GLMFit] | None:
    """Run all M GLM imputations in one parallel Rust ``fit_glm_batch_rs`` call when eligible."""
    if fit.__name__ != "_fit" or given.get("drop_nulls"):
        return None
    from svy.core.terms import Cat, Cross, Ord

    sample = glm._sample
    by_name = {r.y: r for r in used}
    imp_names = set(by_name)
    if set(extract_where_cols(given.get("where"))) & imp_names:
        return None

    x_specs = list(given.get("x") or ())
    cat_or_cross: set[str] = set()
    for feat in x_specs:
        if isinstance(feat, (Cat, Ord)):
            cat_or_cross.add(feat.name)
        elif isinstance(feat, Cross):
            cat_or_cross.update(glm._collect_feature_cols([feat], caller=given["caller"]))
    if cat_or_cross & imp_names:
        return None

    all_imp_cols = [c for r in used for c in r.y_imputed]
    if any(
        sample._data.get_column(c).null_count() > 0
        or not (sample._data.schema[c].is_numeric() or sample._data.schema[c] == pl.Boolean)
        for c in all_imp_cols
    ):
        return None

    # First view syncs parts, validates records, and aliases imputation 0.
    view = next(views(sample, used, held))
    return type(glm)(view)._fit_batch(used=used, **given)


def _reimputed(
    glm: GLM,
    fit: Callable[..., Fit],
    given: dict[str, Any],
    used: Sequence[Imputed],
    names: set[str],
) -> Fit:
    """The ordinary replicate fit, each replicate's refit on the values imputed again under it."""
    sample, held, where = glm._sample, Held(), given["caller"]
    method = given.get("method", "taylor")
    if normalize_variance_method(method) == "taylor":
        from svy.glm._linearized import linearized

        return linearized(glm, fit, given, used, names)
    resolve_variance_method(sample, method, where=where)
    (view,) = views(sample, used, held)
    # A saved fit keeps this, and leaves the other columns behind.
    rows = copy.copy(view)
    rows._data = view._data.select(c for c in view._data.columns if c in names)
    rows._metadata = MetadataStore()
    run = type(glm)(view)
    run._replicates = replicates = Replicates(
        sample, rows, used, linear=_linear_in(given), where=where, error=DataError
    )
    result = fit(run, **given)
    replicates.report(sample)
    result = msgspec.structs.replace(result, variance=f"{result.variance} + imputation")
    return _reported(result, sample, held, [result])


def _linear_in(given: dict[str, Any]) -> set[str]:
    """The outcome, if the coefficients are linear in it and nothing else uses it."""
    from svy.glm.base import _normalize_family

    family = given.get("family")
    if family is None or _normalize_family(family, caller=given["caller"]) != "gaussian":
        return set()
    return {given["y"]} - {given.get("offset"), *extract_where_cols(given.get("where"))}


def _reported(fit: Any, sample: Any, held: Held, fits: Sequence[Fit]) -> Any:
    """``fit`` with the findings of ``fits``, which ran on views of ``sample``."""
    for w in held:
        sample.warn(w)
    found = under_version((w for f in fits for w in f.findings), sample._data_version)
    changes: dict[str, Any] = {"findings": merge_findings((), found)}
    if (inputs := getattr(fit, "_parallel", None)) is not None:
        # The fits' own samples are gone by the time parallel_test() reports to one.
        changes["_parallel"] = dataclasses.replace(inputs, sample=type(inputs.sample)(sample))
    return msgspec.structs.replace(fit, **changes)


def pooled_of(fit: Fit) -> Pooled | None:
    """The coefficients of a combined fit under Rubin's rules; None for one fit."""
    if not fit._fits:
        return None
    est = np.array([[c.est for c in f._coef_rows()] for f in fit._fits])
    return pool(est, np.array([f.covariance for f in fit._fits]))


def wald_tests(pooled: Pooled, at: Sequence[int], df: float) -> tuple[FDist, FDist]:
    """The joint test that the estimates ``at`` are zero, and its form adjusted for the design df.

    The adjusted one is ``F (df - k + 1) / df``, as without imputation, on the
    denominator df that ``df - k + 1`` complete-data df give; NaN when there are none.
    """
    from scipy import stats

    k = len(at)
    if k == 0:
        none = FDist(df_num=0.0, df_den=df, value=0.0, p_value=1.0)
        return none, none
    f, nu = joint_wald(pooled, at, df)
    left = df - k + 1
    f_adj, nu_adj = math.nan, left
    if left > 0:
        f_adj, nu_adj = joint_wald(pooled, at, left)
        f_adj *= left / df
    return tuple(  # type: ignore[return-value]
        FDist(df_num=float(k), df_den=d, value=v, p_value=float(stats.f.sf(v, k, d)))
        for v, d in ((f, nu), (f_adj, nu_adj))
    )


def _combine(fits: Sequence[Any], *, caller: str) -> Any:
    from scipy import stats

    first = fits[0]
    _check_same_terms(fits, caller=caller)
    fit = msgspec.structs.replace(first, _fits=tuple(fits))
    pooled, complete_df = pooled_of(fit), fit._design_df()
    assert pooled is not None
    total = pooled.total
    df, fmi = pooled_df(np.diag(pooled.within), np.diag(pooled.between), len(fits), complete_df)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.sqrt(np.diag(total))
        t = np.where(se > 0, pooled.est / se, np.where(se == 0, 0.0, np.nan))
    half = stats.t.ppf(1 - first.alpha / 2, df) * se
    p = 2 * stats.t.sf(np.abs(t), df)
    rows = [
        GLMCoef(
            term=c.term,
            est=float(pooled.est[i]),
            se=float(se[i]),
            lci=float(pooled.est[i] - half[i]),
            uci=float(pooled.est[i] + half[i]),
            wald=TDist(value=float(t[i]), df=float(df[i]), p_value=float(p[i])),
            label=c.label,
            fmi=float(fmi[i]),
        )
        for i, c in enumerate(first._coef_rows())
    ]
    return msgspec.structs.replace(
        fit,
        **_placed(first, rows),
        covariance=total,
        variance=f"{first.variance} + MI",
        stats=_stats(fits, *wald_tests(pooled, _slopes(first), complete_df)),
    )


def _placed(fit: Fit, rows: list[GLMCoef]) -> dict[str, Any]:
    """``rows``, in covariance order, as the fields of the fit that hold them."""
    from svy.glm.multinomial import MultinomialFit
    from svy.glm.ordinal import OrdinalFit

    if isinstance(fit, MultinomialFit):
        left = iter(rows)
        return {"coefs": {o: [next(left) for _ in eq] for o, eq in fit.coefs.items()}}
    if isinstance(fit, OrdinalFit):
        k = len(fit.coefs)
        return {"coefs": rows[:k], "cuts": rows[k:]}
    return {"coefs": rows}


def _slopes(fit: Fit) -> list[int]:
    """The coefficients the model's F tests, by position."""
    from svy.glm.ordinal import OrdinalFit

    if isinstance(fit, OrdinalFit):
        return list(range(len(fit.coefs)))
    terms = [c.term for c in fit._coef_rows()]
    slopes = [i for i, t in enumerate(terms) if t != _INTERCEPT]
    if isinstance(fit, GLMFit) and not slopes:
        return list(range(len(terms)))
    return slopes


def _stats(fits: Sequence[Any], wald: FDist, wald_adj: FDist) -> Any:
    # A likelihood or an iteration count belongs to one fit, so it is left out.
    stats = [f.stats for f in fits]
    changes: dict[str, Any] = {
        "n": min(s.n for s in stats),
        "wald": wald,
        "wald_adj": wald_adj,
        "deviance": None,
        "iterations": None,
    }
    if isinstance(stats[0], GLMStats):
        changes |= dict.fromkeys(("scale", "aic", "bic", "r_squared", "r_squared_adj"))
        changes |= _dispersion(stats)
    else:
        changes["converged"] = all(s.converged for s in stats)
    return msgspec.structs.replace(stats[0], **changes)


def _dispersion(stats: Sequence[GLMStats]) -> dict[str, float]:
    if stats[0].theta_se is None:  # not a negative binomial, or a theta given by the user
        return {}
    # On the log scale, where its distribution is closer to normal.
    theta = np.array([[s.theta] for s in stats], dtype=float)
    theta_se = np.array([[s.theta_se] for s in stats], dtype=float)
    est, se, _, _ = pool_rows(np.log(theta), theta_se / theta, math.inf)
    return {"theta": float(np.exp(est[0])), "theta_se": float(np.exp(est[0]) * se[0])}


def _levels(fit: Any) -> dict[str, tuple[Any, ...]]:
    info = fit._term_info or {}
    out = {v: tuple(i["levels"]) for v, i in info.items() if i.get("type") == "categorical"}
    return out | ({fit.y: fit.levels} if hasattr(fit, "levels") else {})


def _check_same_terms(fits: Sequence[Any], *, caller: str) -> None:
    first = _levels(fits[0])
    for i, fit in enumerate(fits[1:], start=2):
        for var, levels in _levels(fit).items():
            if levels == first[var]:
                continue
            raise ModelError.ValueError(
                title="Levels differ between imputations",
                detail=(
                    f"Among the rows fitted, {var!r} takes the levels {list(first[var])!r} in "
                    f"imputation 1 and {list(levels)!r} in imputation {i}, so the models have "
                    "different coefficients and cannot be combined."
                ),
                code=Code.IMPUTATION_LEVELS_DIFFER,
                where=caller,
                param="y" if var == fit.y else "x",
                got=var,
                hint="Group the levels, so that each has records in every imputation.",
            )


def combined_rows(members: Sequence[Any], df: float, *, alpha: float, variance: str) -> Any:
    """Predictions or margins of one fit per imputation, combined row by row."""
    from scipy import stats

    est, se, nu, fmi = pool_rows(
        np.array([m.est for m in members]), np.array([m.se for m in members]), df
    )
    half = stats.t.ppf(1 - alpha / 2, nu) * se
    return msgspec.structs.replace(
        members[0],
        est=est,
        se=se,
        lci=est - half,
        uci=est + half,
        df=nu,
        fmi=fmi,
        variance=variance,
    )


def each_fit(fit: Fit, analyze: Callable[[Any], Any], *, alpha: float) -> Any:
    """``analyze`` on the fit of each imputation, its results combined one by one."""
    runs = [analyze(f) for f in fit._fits]
    combined = functools.partial(
        combined_rows, df=fit._design_df(), alpha=alpha, variance=fit.variance
    )
    if isinstance(runs[0], ResultList):
        return ResultList(combined(members) for members in zip(*runs, strict=True))
    return combined(runs)
