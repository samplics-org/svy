# src/svy/glm/_ordinal.py
"""The fit behind ``sample.glm.ordinal()``: cumulative link models on the svy-rs kernel."""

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
from svy.glm._parallel import ParallelInputs, SampleRef
from svy.glm.base import (
    OrdinalLink,
    _as_model_error,
    _check_controls,
    _level_labels,
    _not_identified,
    _replicate_fits,
    _wald_tests,
    rs,
)
from svy.glm.glm import FitRows, GLMCoef
from svy.glm.ordinal import OrdinalFit, OrdinalStats
from svy.ui.printing import format_where_clause


if TYPE_CHECKING:
    from svy.glm.base import GLM


ORDINAL_LINKS: tuple[str, ...] = ("logit", "probit", "cloglog", "loglog", "cauchit")
_LINK_SPELLINGS = {"logistic": "logit"}


def _ordinal_link(link: Any, *, caller: str) -> str:
    names = ", ".join(repr(lk) for lk in ORDINAL_LINKS)
    if not isinstance(link, str):
        raise ModelError.invalid_type(
            where=caller, param="link", got=link, expected=f"one of {names}"
        )
    key = link.strip().lower()
    if key in ORDINAL_LINKS:
        return key
    spelling = _LINK_SPELLINGS.get(key)
    raise ModelError.ValueError(
        title="Unknown link",
        detail=f"ordinal() fits the links {names}, not {link!r}.",
        code=Code.INVALID_CHOICE,
        where=caller,
        param="link",
        got=link,
        expected=list(ORDINAL_LINKS),
        hint=f"Spell it link={spelling!r}." if spelling else None,
    )


def _outcome(y: Any, *, caller: str) -> tuple[str, Ord | None]:
    if isinstance(y, str):
        return y, None
    if isinstance(y, Ord):
        return y.name, y
    raise ModelError.invalid_type(
        where=caller,
        param="y",
        got=y,
        expected="a column name or svy.Ord",
        hint=(
            f"An ordinal outcome's order comes from svy.Ord({y.name!r}, levels=[...]); "
            "an unordered one is for multinomial regression."
            if isinstance(y, Cat)
            else None
        ),
    )


def _level_name(level: Any) -> str:
    """A level as R names it in a cut point: integer-valued floats without the '.0'."""
    if isinstance(level, float) and level.is_integer():
        return str(int(level))
    return str(level)


def _outcome_levels(
    name: str, term: Ord | None, df: pl.DataFrame, level_df: pl.DataFrame, *, caller: str
) -> list[Any]:
    """The outcome's levels, lowest first; each must carry weight in the domain."""
    dtype = df.schema[name]
    if dtype in (pl.String, pl.Categorical) and (term is None or term.levels is None):
        raise ModelError.TypeError(
            title="Outcome levels have no order",
            detail=(
                f"{name!r} is {dtype}: sorting its values alphabetically does not order "
                "them, so the cut points would mean nothing."
            ),
            code=Code.ORDINAL_Y_UNORDERED,
            where=caller,
            param="y",
            got=str(dtype),
            hint=f"Pass svy.Ord({name!r}, levels=[...]) listing the levels lowest first.",
        )
    values = df.select(pl.col(name).drop_nulls().unique().sort()).to_series().to_list()
    if term is not None:
        values = term._order(values, where=caller)
        if term.levels is not None:
            values = list(term.levels)

    observed = set(level_df.get_column(name).drop_nulls().to_list())
    present = [lv for lv in values if lv in observed]
    if len(present) < 3:
        raise ModelError.ValueError(
            title="Too few outcome levels",
            detail=(
                f"An ordinal model needs at least 3 levels of {name!r} among the rows fitted; "
                f"{len(present)} found: {present!r}."
            ),
            code=Code.ORDINAL_TOO_FEW_LEVELS,
            where=caller,
            param="y",
            got=present,
            hint="With two levels, fit sample.glm.binary() on a 0/1 indicator of the higher one.",
        )
    empty = [lv for lv in values if lv not in observed]
    if empty:
        raise ModelError.ValueError(
            title="Outcome level empty in the domain",
            detail=(
                f"Level(s) {empty!r} of {name!r} carry no weight among the rows fitted, so "
                "the cut points next to them are not identified."
            ),
            code=Code.ORDINAL_EMPTY_LEVEL,
            where=caller,
            param="y",
            got=empty,
            expected=values,
            hint="Merge the empty level into a neighbour (recode the column), or widen the domain.",
        )
    return values


def _code_expr(name: str, levels: list[Any], dtype: pl.DataType) -> pl.Expr:
    """The outcome as level codes 0..J-1; rows outside the fit (null y) get 0."""
    col = pl.col(name)
    if isinstance(dtype, (pl.Enum, pl.Categorical)):
        col = col.cast(pl.String)
    codes = col.replace_strict(levels, list(range(len(levels))), default=None)
    return codes.cast(pl.Float64).fill_null(0.0).alias(name)


@accounts_for_imputation
@reports_findings
def fit_ordinal(
    glm: GLM,
    y: str | Ord,
    *,
    caller: str,
    x: Sequence[Feature] | None,
    link: OrdinalLink,
    offset: str | None,
    where: WhereArg,
    method: Literal["taylor", "replication"],
    drop_nulls: bool,
    tol: float,
    max_iter: int,
    alpha: float,
) -> OrdinalFit:
    from scipy import stats

    alpha = _check_controls(alpha=alpha, tol=tol, max_iter=max_iter, caller=caller)
    link_str = _ordinal_link(link, caller=caller)
    name, term = _outcome(y, caller=caller)

    mf = glm._model_frame(
        name,
        caller=caller,
        x=x,
        intercept=False,
        offset=offset,
        where=where,
        method=method,
        drop_nulls=drop_nulls,
        y_numeric=False,
    )
    levels = _outcome_levels(name, term, mf.df, mf.level_df, caller=caller)
    n_levels = len(levels)
    to_codes = _code_expr(name, levels, mf.df.schema[name])
    eng_df = mf.eng_df.with_columns(to_codes)
    refits = mf.refits and dataclasses.replace(mf.refits, steps=(*mf.refits.steps, [to_codes]))

    value_labels = glm._sample.meta._resolve(name)
    level_text = (
        _level_labels(levels, value_labels)
        if value_labels.has_value_labels
        else {lv: _level_name(lv) for lv in levels}
    )
    cut_names = [f"{_level_name(a)}|{_level_name(b)}" for a, b in zip(levels, levels[1:])]
    term_labels = dict(mf.term_labels)
    if value_labels.has_value_labels:
        for cut, a, b in zip(cut_names, levels, levels[1:]):
            term_labels[cut] = f"{level_text[a]}|{level_text[b]}"

    feature_names = mf.feature_names
    k = len(feature_names)
    try:
        params, cov_flat, dev, iters, n_obs, converged, separation = rs.fit_ordinal_rs(
            y_name=name,
            x_names=feature_names,
            n_levels=n_levels,
            weight_name=mf.w_f,
            data=eng_df,
            stratum_name=mf.s_f,
            psu_name=mf.p_f,
            fpc_name=mf.fpc_name,
            offset_name=mf.off_f,
            where_col=mf.dom_col,
            link=link_str,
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
            lambda data, weights: rs.fit_ordinal_reps_rs(
                y_name=name,
                x_names=feature_names,
                n_levels=n_levels,
                rep_weight_names=weights,
                data=data,
                start=list(params_arr),
                offset_name=mf.off_f,
                where_col=mf.dom_col,
                link=link_str,
                tol=tol,
                max_iter=max_iter,
            ),
            eng_df,
            mf.rep_f,
            refits,
            frames_kernel=(
                lambda frames, w_name: rs.fit_ordinal_reps_frames_rs(
                    y_name=name,
                    x_names=feature_names,
                    n_levels=n_levels,
                    weight_name=w_name,
                    frames=frames,
                    start=list(params_arr),
                    offset_name=mf.off_f,
                    where_col=mf.dom_col,
                    link=link_str,
                    tol=tol,
                    max_iter=max_iter,
                )
            )
            if hasattr(rs, "fit_ordinal_reps_frames_rs")
            else None,
        )
        cov, design_df, rep_separated = glm._replicate_cov(
            mf.rep_cols,
            [(r_params, r_sep, r_err) for r_params, _, r_sep, r_err in rep_fits],
            params_arr,
            caller=caller,
            model="ordinal",
        )
    # R's svyolr: the design df less the slopes; the cut points are not counted.
    df_resid = design_df - k
    if not df_resid > 0:
        df_resid = math.nan

    unidentified = sorted(set(not_identified) | set(rep_separated))
    if unidentified:
        cov = cov.copy()
        cov[unidentified, :] = np.nan
        cov[:, unidentified] = np.nan

    if not converged:
        glm._sample.warn(
            ModelWarning(
                code=Code.ORDINAL_NOT_CONVERGED,
                title="Ordinal model did not converge",
                detail=(
                    f"The ordinal fit did not converge in {iters} iterations (tol={tol:g}); "
                    "the slopes, cut points and standard errors below are the last iterate."
                ),
                where=caller,
                param="max_iter",
                got={"iterations": iters},
                expected={"tol": tol},
                hint="Raise max_iter, or check for separation in the outcome.",
            )
        )
    if unidentified:
        lowest, highest = level_text[levels[0]], level_text[levels[-1]]
        glm._warn_separation(
            caller=caller,
            y=name,
            extremes=[
                (f"at its lowest level ({lowest})", 0),
                (f"at its highest level ({highest})", n_levels - 1),
            ],
            level_df=mf.level_df.with_columns(to_codes),
            term_info=mf.term_info,
            feature_names=feature_names + cut_names,
            term_labels=term_labels,
            not_identified=not_identified,
            combos=combos,
            rep_separated=rep_separated,
            n_reps=len(mf.rep_cols),
            boundary_rows=separation[0] if separation is not None else 0,
            n=n_obs,
            also_nan="as is the model Wald test" if unidentified[0] < k else "",
            model="ordinal",
            intercepts=cut_names,
            level_names=[level_text[lv] for lv in levels],
        )

    var = np.diag(cov)
    se_arr = np.sqrt(np.where(var >= 0, var, np.nan))
    t_crit = stats.t.ppf(1 - alpha / 2, df_resid)
    rows = []
    for i, term_name in enumerate(feature_names + cut_names):
        est, se = float(params_arr[i]), float(se_arr[i])
        if not np.isfinite(se):
            t_val = p_val = math.nan
        else:
            t_val = est / se if se > 0 else 0.0
            p_val = float(2 * stats.t.sf(abs(t_val), df_resid))
        rows.append(
            GLMCoef(
                term=term_name,
                est=est,
                se=se,
                lci=est - t_crit * se,
                uci=est + t_crit * se,
                wald=TDist(value=t_val, df=df_resid, p_value=p_val),
                label=term_labels.get(term_name),
            )
        )

    wald, wald_adj = _wald_tests(params_arr[:k], cov[:k, :k], df_resid)
    return OrdinalFit(
        y=name,
        link=link_str,
        levels=tuple(levels),
        stats=OrdinalStats(
            n=n_obs,
            wald=wald,
            wald_adj=wald_adj,
            deviance=float(dev),
            iterations=int(iters),
            converged=bool(converged),
        ),
        coefs=rows[:k],
        cuts=rows[k:],
        covariance=cov,
        offset=offset,
        alpha=alpha,
        variance="Taylor" if mf.rep is None else str(mf.rep.method),
        where=format_where_clause(where),
        findings=tuple(mf.findings),
        _term_info=mf.term_info,
        _level_labels=level_text if value_labels.has_value_labels else None,
        _rows=FitRows(frame=mf.df, weight_col=mf.w_col, domain_col=mf.dom_col),
        _parallel=ParallelInputs(
            sample=SampleRef(glm._sample),
            steps=(*mf.eng_steps, [to_codes]),
            names=feature_names,
            w_f=mf.w_f,
            s_f=mf.s_f,
            p_f=mf.p_f,
            fpc_name=mf.fpc_name,
            off_f=mf.off_f,
            dom_col=mf.dom_col,
            singleton_method=mf.prep.singleton_method,
            calib_kw=mf.calib_kw,
            rep_cols=mf.rep_cols,
            rep_f=mf.rep_f,
            rep_wgts=glm._sample._design.rep_wgts if mf.rep_cols else None,
            tol=tol,
            max_iter=max_iter,
            design_df=design_df,
            refits=refits,
        ),
    )
