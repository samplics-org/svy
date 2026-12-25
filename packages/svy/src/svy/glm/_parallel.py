# src/svy/glm/_parallel.py
"""The test behind ``OrdinalFit.parallel_test()``: one binary fit per cut on the svy-rs kernel."""

from __future__ import annotations

import weakref

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import polars as pl

from svy.core.containers import FDist
from svy.errors import Code, ModelError, ModelWarning
from svy.errors._findings import emit_finding, findings_to, reports_findings
from svy.glm._imputed import wald_tests
from svy.glm.base import (
    Refits,
    _as_model_error,
    _not_identified,
    _replicate_fits,
    _replicate_spread,
    _wald_tests,
    rs,
)
from svy.glm.parallel import ALL_TERMS, ParallelTest, ParallelTestRow
from svy.imputation._rubin import pool


if TYPE_CHECKING:
    from svy.core.sample import Sample
    from svy.glm.ordinal import OrdinalFit


class SampleRef:
    """The fit's sample without keeping it alive; a pickled copy has none."""

    __slots__ = ("_ref",)

    def __init__(self, sample: Sample | None = None) -> None:
        self._ref = None if sample is None else weakref.ref(sample)

    def __call__(self) -> Sample | None:
        return None if self._ref is None else self._ref()

    def __reduce__(self) -> tuple[type[SampleRef], tuple[()]]:
        return SampleRef, ()

    def __deepcopy__(self, memo: dict) -> SampleRef:
        return self


@dataclass(frozen=True, eq=False)
class ParallelInputs:
    """What ``glm.ordinal()`` passed the kernel, kept for the test's binary fits; never serialized."""

    sample: SampleRef  # findings are recorded on it while it lives
    steps: tuple[
        list[pl.Expr], ...
    ]  # the kernel's frame from the fit's rows: select, then with_columns
    names: list[str]
    w_f: str
    s_f: str | None
    p_f: str | None
    fpc_name: str | None
    off_f: str | None
    dom_col: str | None
    singleton_method: Any
    calib_kw: dict[str, Any]
    rep_cols: list[str]
    rep_f: list[str]
    rep_wgts: Any
    tol: float
    max_iter: int
    design_df: float  # Taylor or replicate, no slope subtracted
    refits: Refits | None = None  # set when the replicates impute again

    def frame(self, rows: pl.DataFrame) -> pl.DataFrame:
        """The kernel's frame, the outcome as level codes."""
        select, *rest = self.steps
        data = rows.select(select)
        for exprs in rest:
            data = data.with_columns(exprs)
        return data


class _Splits(NamedTuple):
    params: np.ndarray
    cov: np.ndarray
    n_cuts: int
    m: int  # coefficients per cut


def _term_columns(names: list[str], term_info: dict[str, Any]) -> dict[str, list[int]]:
    """The positions of each term's columns, terms in model order; a Cat's dummies are one term."""
    owner = {
        dummy: var
        for var, info in term_info.items()
        if info.get("type") == "categorical"
        for dummy, _ in info["dummies"]
    }
    terms: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        term = owner.get(name) or ":".join(owner.get(p, p) for p in name.split(":"))
        terms.setdefault(term, []).append(i)
    return terms


def _slope_differences(
    cols: list[int], params: np.ndarray, cov: np.ndarray, n_cuts: int, m: int
) -> tuple[np.ndarray, np.ndarray]:
    """beta_{j+1} - beta_j over ``cols`` for every adjacent pair of cuts, and their covariance."""
    # Indexed, not a full contrast matrix: 0 * NaN would spread another term's NaN rows here.
    pos = [j * m + c for j in range(n_cuts) for c in cols]
    q = len(cols)
    L = np.zeros(((n_cuts - 1) * q, n_cuts * q))
    for j in range(n_cuts - 1):
        for i in range(q):
            L[j * q + i, (j + 1) * q + i] = 1.0
            L[j * q + i, j * q + i] = -1.0
    return L @ params[pos], L @ cov[np.ix_(pos, pos)] @ L.T


def _adjusted(wald: FDist, d: float) -> FDist:
    """``F (d - q + 1) / d`` on (q, d - q + 1); NaN without denominator df, never the unadjusted F."""
    from scipy import stats

    q = wald.df_num
    d_adj = d - q + 1
    if not d_adj > 0:
        return FDist(df_num=q, df_den=d_adj, value=float("nan"), p_value=float("nan"))
    f_adj = wald.value * d_adj / d
    return FDist(df_num=q, df_den=d_adj, value=f_adj, p_value=float(stats.f.sf(f_adj, q, d_adj)))


@reports_findings
def parallel_test(fit: OrdinalFit) -> ParallelTest:
    caller = "OrdinalFit.parallel_test"
    inputs = fit._parallel
    if inputs is None:
        raise ModelError.ValueError(
            title="No fitted rows on this fit",
            detail="parallel_test() refits the model's binary splits on the rows it was "
            "fitted on, which only a fit from sample.glm.ordinal() carries.",
            code=Code.MODEL_NOT_FITTED,
            where=caller,
        )
    if not fit.coefs:
        raise ModelError.ValueError(
            title="No slopes to compare",
            detail="parallel_test() compares each slope across the cut points; this fit "
            "has no predictors.",
            code=Code.METHOD_NOT_APPLICABLE,
            where=caller,
            hint="Fit the model with x=[...].",
        )
    # Outside a fit, findings go to the sample only while something else keeps it.
    with findings_to(inputs.sample()):
        return _test(fit, caller)


def _split_fits(fit: OrdinalFit, terms: dict[str, list[int]], caller: str) -> _Splits:
    """The binary fits at each cut: their coefficients and covariance."""
    inputs = cast(ParallelInputs, fit._parallel)
    data = inputs.frame(fit._rows.frame)  # type: ignore[union-attr]
    names = inputs.names
    k, n_levels = len(names), len(fit.levels)
    n_cuts, m = n_levels - 1, k + 1
    cut_names = [c.term for c in fit.cuts]
    try:
        params, cov_flat, _, _, converged, separation = rs.fit_ordinal_parallel_rs(
            y_name=fit.y,
            x_names=names,
            n_levels=n_levels,
            weight_name=inputs.w_f,
            data=data,
            stratum_name=inputs.s_f,
            psu_name=inputs.p_f,
            fpc_name=inputs.fpc_name,
            offset_name=inputs.off_f,
            where_col=inputs.dom_col,
            link=fit.link,
            tol=inputs.tol,
            max_iter=inputs.max_iter,
            singleton_method=inputs.singleton_method,
            **inputs.calib_kw,
        )
    except (rs.KernelValueError, rs.KernelRuntimeError) as e:
        mapped = _as_model_error(e, caller=caller)
        if mapped is not None:
            raise mapped from e
        raise

    params_arr = np.asarray(params, dtype=float)
    p = len(params_arr)
    cov = np.asarray(cov_flat, dtype=float).reshape(p, p)

    # Slope columns each cut's fit does not identify, by cut.
    unidentified: dict[int, set[int]] = {}
    for j, sep in enumerate(separation):
        unidentified[j] = {c for c in _not_identified(sep, m)[0] if c < k}
    rep_unidentified: dict[int, set[int]] = {}
    if inputs.rep_cols:
        rep_fits = _replicate_fits(
            lambda data, weights: rs.fit_ordinal_parallel_reps_rs(
                y_name=fit.y,
                x_names=names,
                n_levels=n_levels,
                rep_weight_names=weights,
                data=data,
                start=list(params_arr),
                offset_name=inputs.off_f,
                where_col=inputs.dom_col,
                link=fit.link,
                tol=inputs.tol,
                max_iter=inputs.max_iter,
            ),
            data,
            inputs.rep_f,
            inputs.refits,
        )
        cov, _ = _replicate_spread(
            inputs.rep_wgts,
            inputs.rep_cols,
            [(r_params, None, r_err) for r_params, _, _, r_err in rep_fits],
            params_arr,
            caller=caller,
            model="parallel-lines",
        )
        for _, _, r_seps, r_err in rep_fits:
            for j, sep in enumerate(r_seps if r_err is None else ()):
                cols = {c for c in _not_identified(sep, m)[0] if c < k}
                rep_unidentified.setdefault(j, set()).update(cols)

    bad = sorted(
        {j * m + c for j, cols in unidentified.items() for c in cols}
        | {j * m + c for j, cols in rep_unidentified.items() for c in cols}
    )
    if bad:
        cov = cov.copy()
        cov[bad, :] = np.nan
        cov[:, bad] = np.nan

    stuck = [j for j, ok in enumerate(converged) if not ok and not unidentified[j]]
    if stuck:
        emit_finding(
            ModelWarning(
                code=Code.ORDINAL_NOT_CONVERGED,
                title="Parallel-lines binary fit did not converge",
                detail=(
                    f"The binary fit at cut(s) {', '.join(repr(cut_names[j]) for j in stuck)} "
                    f"did not converge in {inputs.max_iter} iterations "
                    f"(tol={inputs.tol:g}); the tests use its last iterate."
                ),
                where=caller,
                param="max_iter",
                got={"cuts": [cut_names[j] for j in stuck]},
                expected={"tol": inputs.tol},
                hint="Refit with a larger max_iter in sample.glm.ordinal().",
            )
        )

    nan_terms = [
        term
        for term, cols in terms.items()
        if term != ALL_TERMS and any(j * m + c in bad for j in range(n_cuts) for c in cols)
    ]
    if nan_terms:
        _warn_not_identified(
            fit, nan_terms, terms, unidentified, rep_unidentified, cut_names, caller
        )
    return _Splits(params_arr, cov, n_cuts, m)


def _test(fit: OrdinalFit, caller: str) -> ParallelTest:
    names = cast(ParallelInputs, fit._parallel).names
    terms = {ALL_TERMS: list(range(len(names)))} | _term_columns(names, fit._term_info or {})
    fits = fit._fits or (fit,)
    splits = [_split_fits(f, terms, caller) for f in fits]
    d = min(cast(ParallelInputs, f._parallel).design_df for f in fits)
    tests = []
    for term, cols in terms.items():
        found = [_slope_differences(cols, *s) for s in splits]
        if fit._fits:
            pooled = pool(*map(np.array, zip(*found)))
            wald, wald_adj = wald_tests(pooled, range(len(pooled.est)), d)
        else:
            wald, _ = _wald_tests(*found[0], d)
            wald_adj = _adjusted(wald, d)
        tests.append(ParallelTestRow(term=term, wald=wald, wald_adj=wald_adj))

    unstable = [t for t in tests if t.wald.df_num > d / 2]
    if unstable:
        rows = ", ".join(f"{t.term!r} (q={t.wald.df_num:g})" for t in unstable)
        emit_finding(
            ModelWarning(
                code=Code.ORDINAL_PARALLEL_UNSTABLE,
                title="Parallel-lines test unstable: many contrasts for the design df",
                detail=(
                    f"The test(s) {rows} compare more slope differences than half the "
                    f"design's {d:g} degrees of freedom. The covariance of the differences "
                    "is then poorly estimated: the unadjusted F rejects too often, and the "
                    "adjusted F corrects for that only roughly."
                ),
                where=caller,
                got={t.term: t.wald.df_num for t in unstable},
                expected={"q_at_most": d / 2},
                hint="Read the adjusted F (f_adj), and prefer the per-term rows; a design "
                "with more PSUs supports the overall test.",
            )
        )

    return ParallelTest(
        y=fit.y,
        link=fit.link,
        tests=tests,
        variance=fit.variance,
        where=fit.where,
    )


def _warn_not_identified(
    fit: OrdinalFit,
    nan_terms: list[str],
    terms: dict[str, list[int]],
    unidentified: dict[int, set[int]],
    rep_unidentified: dict[int, set[int]],
    cut_names: list[str],
    caller: str,
) -> None:
    def _cuts(by_cut: dict[int, set[int]], cols: list[int]) -> list[str]:
        return [cut_names[j] for j in sorted(by_cut) if by_cut[j] & set(cols)]

    said = []
    got: dict[str, Any] = {}
    for term in nan_terms:
        full = _cuts(unidentified, terms[term])
        reps = [c for c in _cuts(rep_unidentified, terms[term]) if c not in full]
        where_cuts = full + [f"{c} (in some replicate refits)" for c in reps]
        said.append(f"{term!r} at {', '.join(repr(c) for c in where_cuts)}")
        got[term] = full + reps
    emit_finding(
        ModelWarning(
            code=Code.ORDINAL_PARALLEL_SEPARATION,
            title="Parallel-lines test: some slopes are not identified at a cut",
            detail=(
                f"The binary fit {fit.y!r} <= j vs > j predicts the outcome perfectly on some "
                f"rows (quasi-complete separation), so it does not identify the slopes of "
                f"{'; '.join(said)}. Their tests are NaN, as is the overall test; the other "
                "terms' tests stand."
            ),
            where=caller,
            param="x",
            var=nan_terms[0],
            got={"not_identified": got},
            hint=(
                "A level of a categorical term that sits entirely on one side of a cut "
                "does this: collapse it into a neighbouring level, or drop the term."
            ),
        )
    )
