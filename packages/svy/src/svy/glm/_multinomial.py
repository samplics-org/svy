# src/svy/glm/_multinomial.py
"""The fit behind ``sample.glm.multinomial()``: baseline-category logit on the svy-rs kernel."""

from __future__ import annotations

import dataclasses
import math

from typing import TYPE_CHECKING, Any, Literal, Sequence

import numpy as np
import polars as pl

from svy.core.containers import TDist
from svy.core.terms import Cat, Feature, Ord
from svy.core.types import WhereArg
from svy.errors import Code, ModelError, ModelWarning
from svy.errors._findings import reports_findings
from svy.glm._imputed import accounts_for_imputation
from svy.glm._ordinal import _code_expr, _level_name
from svy.glm.base import (
    _as_model_error,
    _check_controls,
    _level_labels,
    _not_identified,
    _ref_from_label,
    _replicate_fits,
    _require_terms,
    _wald_tests,
    rs,
)
from svy.glm.glm import FitRows, GLMCoef
from svy.glm.multinomial import MultinomialFit, MultinomialStats
from svy.ui.printing import format_where_clause


if TYPE_CHECKING:
    from svy.glm.base import GLM
    from svy.metadata.variable_meta import ResolvedLabels


_INTERCEPT = "_intercept_"


def _outcome(y: Any, *, caller: str) -> tuple[str, Cat | None]:
    if isinstance(y, str):
        return y, None
    if isinstance(y, Ord):
        raise ModelError.TypeError(
            title="Outcome is ordered",
            detail=(
                f"svy.Ord({y.name!r}) orders the outcome's levels, which a multinomial model "
                "ignores: it treats them as unordered."
            ),
            code=Code.MULTINOMIAL_Y_ORDERED,
            where=caller,
            param="y",
            got=f"Ord({y.name!r})",
            hint=(
                f"For an ordered outcome fit sample.glm.ordinal(svy.Ord({y.name!r}, ...)); "
                f"for an unordered one pass {y.name!r} or svy.Cat({y.name!r}, ref=...)."
            ),
        )
    if isinstance(y, Cat):
        return y.name, y
    raise ModelError.invalid_type(
        where=caller, param="y", got=y, expected="a column name or svy.Cat"
    )


def _outcome_levels(name: str, df: pl.DataFrame, level_df: pl.DataFrame, *, caller: str) -> list:
    """The outcome's levels in ``Cat`` order; each must carry weight in the domain."""
    values = df.select(pl.col(name).drop_nulls().unique().sort()).to_series().to_list()
    observed = set(level_df.get_column(name).drop_nulls().to_list())
    present = [lv for lv in values if lv in observed]
    if len(present) < 3:
        raise ModelError.ValueError(
            title="Too few outcome levels",
            detail=(
                f"A multinomial model needs at least 3 levels of {name!r} among the rows "
                f"fitted; {len(present)} found: {present!r}."
            ),
            code=Code.MULTINOMIAL_TOO_FEW_LEVELS,
            where=caller,
            param="y",
            got=present,
            hint="With two levels, fit sample.glm.binary() on a 0/1 indicator of one of them.",
        )
    empty = [lv for lv in values if lv not in observed]
    if empty:
        raise ModelError.ValueError(
            title="Outcome level empty in the domain",
            detail=(
                f"Level(s) {empty!r} of {name!r} carry no weight among the rows fitted, so "
                "their equations are not identified."
            ),
            code=Code.MULTINOMIAL_EMPTY_LEVEL,
            where=caller,
            param="y",
            got=empty,
            expected=values,
            hint="Merge the empty level into another (recode the column), or widen the domain.",
        )
    return values


def _base_level(
    term: Cat | None, levels: list, value_labels: ResolvedLabels, *, caller: str
) -> Any:
    """``Cat(y, ref=)`` as a level, a code or its value label; else the first level."""
    if term is None or term.ref is None:
        return levels[0]
    base = _ref_from_label(term, levels, value_labels, caller=caller)
    if base not in levels:
        raise ModelError.ValueError(
            title="Base outcome not found",
            detail=(
                f"Cat({term.name!r}, ref={term.ref!r}): the base outcome is not among the "
                f"levels {levels!r}."
            ),
            code=Code.CAT_REF_NOT_FOUND,
            where=caller,
            param="y",
            got=term.ref,
            expected=levels,
            hint="Check the level's value and dtype (e.g. 1 vs '1'), or pass its value label.",
        )
    return base


@accounts_for_imputation
@reports_findings
def fit_multinomial(
    glm: GLM,
    y: str | Cat,
    *,
    caller: str,
    x: Sequence[Feature] | None,
    intercept: bool,
    where: WhereArg,
    method: Literal["taylor", "replication"],
    drop_nulls: bool,
    tol: float,
    max_iter: int,
    alpha: float,
) -> MultinomialFit:
    from scipy import stats

    alpha = _check_controls(alpha=alpha, tol=tol, max_iter=max_iter, caller=caller)
    name, term = _outcome(y, caller=caller)

    mf = glm._model_frame(
        name,
        caller=caller,
        x=x,
        intercept=False,  # the kernel adds one per equation
        offset=None,
        where=where,
        method=method,
        drop_nulls=drop_nulls,
        y_numeric=False,
    )
    if not intercept:
        _require_terms(mf.feature_names, caller=caller)
    levels = _outcome_levels(name, mf.df, mf.level_df, caller=caller)
    value_labels = glm._sample.meta._resolve(name)
    base = _base_level(term, levels, value_labels, caller=caller)
    to_codes = _code_expr(name, levels, mf.df.schema[name])
    eng_df = mf.eng_df.with_columns(to_codes)

    level_text = (
        _level_labels(levels, value_labels)
        if value_labels.has_value_labels
        else {lv: _level_name(lv) for lv in levels}
    )
    outcomes = [lv for lv in levels if lv != base]
    terms = ([_INTERCEPT] if intercept else []) + mf.feature_names
    n_levels, base_code = len(levels), levels.index(base)
    try:
        params, cov_flat, dev, iters, n_obs, converged, separation = rs.fit_multinomial_rs(
            y_name=name,
            x_names=mf.feature_names,
            n_levels=n_levels,
            base=base_code,
            weight_name=mf.w_f,
            data=eng_df,
            intercept=intercept,
            stratum_name=mf.s_f,
            psu_name=mf.p_f,
            fpc_name=mf.fpc_name,
            where_col=mf.dom_col,
            tol=tol,
            max_iter=max_iter,
            singleton_method=mf.prep.singleton_method,
            **mf.calib_kw,
        )
    except (rs.KernelValueError, rs.KernelRuntimeError) as e:
        mapped = _as_model_error(e, caller=caller)
        if mapped is not None:
            raise mapped from e
        raise

    p = len(params)
    params_arr = np.asarray(params, dtype=float)
    cov = np.asarray(cov_flat, dtype=float).reshape(p, p)
    not_identified, combos = _not_identified(separation, p, params=params)

    w_all = eng_df.get_column(mf.w_f).to_numpy()
    in_dom = w_all > 0
    if mf.dom_col is not None:
        in_dom &= eng_df.get_column(mf.dom_col).to_numpy()
    design_df = glm._compute_design_df(eng_df.filter(pl.Series(in_dom)), mf.s_f, mf.p_f, n_obs)

    rep_separated: dict[int, int] = {}
    if mf.rep_cols:
        rep_fits = _replicate_fits(
            lambda data, weights: rs.fit_multinomial_reps_rs(
                y_name=name,
                x_names=mf.feature_names,
                n_levels=n_levels,
                base=base_code,
                rep_weight_names=weights,
                data=data,
                start=list(params_arr),
                intercept=intercept,
                where_col=mf.dom_col,
                tol=tol,
                max_iter=max_iter,
            ),
            eng_df,
            mf.rep_f,
            mf.refits and dataclasses.replace(mf.refits, steps=(*mf.refits.steps, [to_codes])),
            frames_kernel=(
                lambda frames, w_name: rs.fit_multinomial_reps_frames_rs(
                    y_name=name,
                    x_names=mf.feature_names,
                    n_levels=n_levels,
                    base=base_code,
                    weight_name=w_name,
                    frames=frames,
                    start=list(params_arr),
                    intercept=intercept,
                    where_col=mf.dom_col,
                    tol=tol,
                    max_iter=max_iter,
                )
            )
            if hasattr(rs, "fit_multinomial_reps_frames_rs")
            else None,
        )
        cov, design_df, rep_separated = glm._replicate_cov(
            mf.rep_cols,
            [(r_params, r_sep, r_err) for r_params, _, r_sep, r_err in rep_fits],
            params_arr,
            caller=caller,
            model="multinomial",
        )
    # Stata's svy: mlogit: t tests on the design df, no coefficient subtracted.
    df_design = float(design_df) if design_df > 0 else math.nan

    unidentified = sorted(set(not_identified) | set(rep_separated))
    if unidentified:
        cov = cov.copy()
        cov[unidentified, :] = np.nan
        cov[:, unidentified] = np.nan

    if not converged:
        glm._sample.warn(
            ModelWarning(
                code=Code.MULTINOMIAL_NOT_CONVERGED,
                title="Multinomial model did not converge",
                detail=(
                    f"The multinomial fit did not converge in {iters} iterations (tol={tol:g}); "
                    "the coefficients and standard errors below are the last iterate."
                ),
                where=caller,
                param="max_iter",
                got={"iterations": iters},
                expected={"tol": tol},
                hint="Raise max_iter, or check for separation in the outcome.",
            )
        )

    keys = [(o, t) for o in outcomes for t in terms]
    slopes = [i for i, (_, t) in enumerate(keys) if t != _INTERCEPT]
    if unidentified:
        shown = [f"{_level_name(o)}:{t}" for o, t in keys]
        glm._warn_separation(
            caller=caller,
            y=name,
            extremes=[(level_text[lv], float(code)) for code, lv in enumerate(levels)],
            level_df=mf.level_df.with_columns(to_codes),
            term_info=mf.term_info,
            feature_names=shown,
            term_labels={
                s: f"{level_text[o]}:{mf.term_labels.get(t, t)}" for s, (o, t) in zip(shown, keys)
            },
            not_identified=not_identified,
            combos=combos,
            rep_separated=rep_separated,
            n_reps=len(mf.rep_cols),
            boundary_rows=separation[0] if separation is not None else 0,
            n=n_obs,
            also_nan="as is the model Wald test" if set(unidentified) & set(slopes) else "",
            model="multinomial",
            terms_of=[t for _, t in keys],
        )

    var = np.diag(cov)
    se_arr = np.sqrt(np.where(var >= 0, var, np.nan))
    t_crit = stats.t.ppf(1 - alpha / 2, df_design)
    coefs: dict[Any, list[GLMCoef]] = {o: [] for o in outcomes}
    for i, (outcome, term_name) in enumerate(keys):
        est, se = float(params_arr[i]), float(se_arr[i])
        if not np.isfinite(se):
            t_val = p_val = math.nan
        else:
            t_val = est / se if se > 0 else 0.0
            p_val = float(2 * stats.t.sf(abs(t_val), df_design))
        coefs[outcome].append(
            GLMCoef(
                term=term_name,
                est=est,
                se=se,
                lci=est - t_crit * se,
                uci=est + t_crit * se,
                wald=TDist(value=t_val, df=df_design, p_value=p_val),
                label=mf.term_labels.get(term_name),
            )
        )

    wald, wald_adj = _wald_tests(params_arr[slopes], cov[np.ix_(slopes, slopes)], df_design)
    return MultinomialFit(
        y=name,
        base=base,
        levels=tuple(levels),
        stats=MultinomialStats(
            n=n_obs,
            wald=wald,
            wald_adj=wald_adj,
            deviance=float(dev),
            iterations=int(iters),
            converged=bool(converged),
        ),
        coefs=coefs,
        covariance=cov,
        alpha=alpha,
        variance="Taylor" if mf.rep is None else str(mf.rep.method),
        where=format_where_clause(where),
        findings=tuple(mf.findings),
        _term_info=mf.term_info,
        _level_labels=level_text if value_labels.has_value_labels else None,
        _rows=FitRows(frame=mf.df, weight_col=mf.w_col, domain_col=mf.dom_col),
    )
