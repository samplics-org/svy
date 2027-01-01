# src/svy/glm/base.py
"""
GLM fitting for complex survey data.
"""

from __future__ import annotations

import functools
import logging
import math

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Sequence

import msgspec
import numpy as np
import polars as pl

from svy.errors import Code, DataError, ModelWarning
from svy.errors._findings import collecting_findings, reports_findings


# Rust backend
try:
    from svy_rs import _internal as rs
except ImportError:
    import svy_rs as rs

from svy.core.containers import FDist, TDist
from svy.core.data_prep import PreparedData, calib_kwargs, extract_where_cols, prepare_data
from svy.core.enumerations import DistFamily
from svy.core.singleton import domain_singleton_findings, require_singleton_rule
from svy.core.terms import Cat, Cross, Feature, Ord
from svy.core.types import WhereArg
from svy.core.variance_method import resolve_variance_method
from svy.errors._api import guided_getattr
from svy.errors._model import ModelError
from svy.estimation.replication import replicate_params
from svy.glm._imputed import accounts_for_imputation
from svy.glm._terms import _dummy_expr
from svy.glm.glm import FitRows, GLMCoef, GLMFit, GLMStats
from svy.glm.links import resolve_link
from svy.imputation._reimpute import Replicates
from svy.ui.printing import format_where_clause
from svy.utils.checks import validate_alpha
from svy.utils.deprecation import warn_deprecated
from svy.utils.experimental import experimental


if TYPE_CHECKING:
    from svy.core.sample import Sample
    from svy.glm.multinomial import MultinomialFit
    from svy.glm.ordinal import OrdinalFit
    from svy.metadata.variable_meta import ResolvedLabels

log = logging.getLogger(__name__)


FamilyArg = Literal[
    "gaussian", "binomial", "poisson", "gamma", "inverse_gaussian", "negative_binomial"
]
LinkArg = Literal[
    "identity",
    "logit",
    "probit",
    "cauchit",
    "cloglog",
    "log",
    "sqrt",
    "inverse",
    "inverse_squared",
]

# The argument's spelling -> the kernel's name.
_FAMILIES: dict[str, str] = {
    "gaussian": "gaussian",
    "binomial": "binomial",
    "poisson": "poisson",
    "gamma": "gamma",
    "inverse_gaussian": "inversegaussian",
    "negative_binomial": "negativebinomial",
}
_FAMILY_SPELLINGS: dict[str, str] = {
    "nb": "negative_binomial",
    "negativebinomial": "negative_binomial",
    "inversegaussian": "inverse_gaussian",
}

_FAMILY_NAMES = (
    "'gaussian', 'binomial', 'poisson', 'gamma', 'inverse_gaussian', or 'negative_binomial'"
)
_LINK_NAMES = (
    "'identity', 'logit', 'probit', 'cauchit', 'cloglog', 'log', 'sqrt', "
    "'inverse', or 'inverse_squared'"
)

ContinuousFamily = Literal["gaussian", "gamma", "inverse_gaussian"]
CountFamily = Literal["poisson", "negative_binomial"]
ContinuousLink = Literal["identity", "log", "inverse", "inverse_squared"]
BinaryLink = Literal["logit", "probit", "cauchit", "cloglog", "log", "identity"]
CountLink = Literal["log", "identity", "sqrt"]
OrdinalLink = Literal["logit", "probit", "cloglog", "loglog", "cauchit"]

_OUTCOME_METHOD: dict[str, str] = {
    "gaussian": "continuous",
    "gamma": "continuous",
    "inverse_gaussian": "continuous",
    "binomial": "binary",
    "poisson": "count",
    "negative_binomial": "count",
}


@dataclass(frozen=True)
class _ModelFrame:
    """What ``_model_frame`` prepared: the kernel's frame and the names of its design columns."""

    prep: PreparedData
    df: pl.DataFrame  # the prepared rows, with the domain column
    eng_df: pl.DataFrame  # the kernel's frame: y, the features, the design columns
    eng_steps: tuple[list[pl.Expr], ...]  # eng_df from df: a select, then with_columns
    level_df: pl.DataFrame  # the rows the fit uses: in the domain, positive weight
    dom_col: str | None
    w_col: str
    w_f: str
    s_f: str | None
    p_f: str | None
    off_f: str | None
    rep_cols: list[str]
    rep_f: list[str]
    rep: Any
    fpc_name: str | None
    calib_kw: dict[str, Any]
    findings: list[Any]
    feature_names: list[str]
    term_info: dict[str, Any]
    term_labels: dict[str, str]
    refits: Refits | None  # set when the replicates impute again


@dataclass(frozen=True, eq=False)
class Refits:
    """The kernel's frame under each replicate weight, its imputed values imputed again."""

    runs: Iterable[Sample]
    rows: Callable[[Sample], tuple[PreparedData, pl.DataFrame, str | None]]
    steps: tuple[list[pl.Expr], ...]  # as ``eng_steps``, without the design columns
    known: pl.Expr  # False on a level that the full sample does not fit
    w_f: str
    dom_col: str | None

    def __iter__(self) -> Iterator[pl.DataFrame]:
        select, *rest = self.steps
        for run in self.runs:
            prep, df, dom_col = self.rows(run)
            w = pl.when(self.known).then(pl.col(prep.weight_col).cast(pl.Float64)).otherwise(0.0)
            design = [w.alias(self.w_f)]
            if self.dom_col is not None:
                in_domain = pl.lit(True) if dom_col is None else pl.col(dom_col)
                design.append(in_domain.alias(self.dom_col))
            data = df.select(select + design)
            for exprs in rest:
                data = data.with_columns(exprs)
            yield data


def _replicate_fits(
    kernel: Callable[[pl.DataFrame, list[str]], list[Any]],
    data: pl.DataFrame,
    weights: list[str],
    refits: Refits | None,
    *,
    frames_kernel: Callable[[list[pl.DataFrame], str], list[Any]] | None = None,
) -> list[Any]:
    """What ``kernel`` fits under each replicate weight of ``data``, or on each of ``refits``."""
    if refits is None:
        return kernel(data, weights)
    if frames_kernel is not None:
        return frames_kernel(list(refits), refits.w_f)
    return [kernel(frame, [refits.w_f])[0] for frame in refits]


def _prepared_rows(
    sample: Sample,
    *,
    y: str,
    x_cols: list[str],
    other_cols: list[str],
    where: WhereArg,
    drop_nulls: bool,
    y_numeric: bool,
    caller: str,
) -> tuple[PreparedData, pl.DataFrame, str | None]:
    """The rows a fit reads, and the column that marks its domain, if it has one."""
    # prepare_data handles: materialise, column selection, missing values,
    # weight casting, singleton filter, and correct strata/psu resolution
    # (including singleton variance columns when present).
    # Covariates go through null_zero_cols: rows with missing values are
    # KEPT with zeroed weights (main + replicate) so the design structure
    # (PSUs in stratum centering, df) is preserved — matching R svyglm —
    # instead of physically dropped. With apply_where=False, `where` only
    # scopes the null check and comes back as a mask (prep.where_col),
    # evaluated before y is cast to Float64.
    prep = prepare_data(
        sample,
        y=y,
        extra_cols=x_cols + other_cols,
        null_zero_cols=x_cols,
        where=where,
        apply_where=False,
        keep_decimals=True,
        drop_nulls=drop_nulls,
        cast_y_float=y_numeric,
        factor_y=not y_numeric,
        select_columns=True,
        caller=caller,
    )
    df = prep.df
    # We don't pass `where` to prepare_data because the GLM engine needs
    # the full design rows in the dataframe (the Rust side does the
    # domain restriction itself, so the strata/PSU structure and the df
    # stay those of the full design). The predicate becomes a Boolean
    # column the engine takes as its domain mask.
    dom_col = prep.where_col
    # Rows with a missing covariate or response are out of the domain too
    # (they already carry a zero weight): the singleton rules count a
    # domain's rows whatever their weight, as R's subset() does.
    if prep.domain_col is not None and prep.domain_col in df.columns:
        present = pl.col(prep.domain_col).cast(pl.Utf8) == str(prep.domain_val)
        if dom_col is not None:
            present = present & pl.col(dom_col)
        dom_col = "__where_domain__"
        df = df.with_columns(present.alias(dom_col))
    return prep, df, dom_col


def _ref_from_label(feat: Cat, levels: list, value_labels: ResolvedLabels, *, caller: str) -> Any:
    """`Cat.ref` as a level: a code as given, else the level whose value label it is."""
    if feat.ref is None or feat.ref in levels or not value_labels.has_value_labels:
        return feat.ref
    matches = [lv for lv in levels if value_labels.display(lv, levels=levels) == feat.ref]
    if len(matches) > 1:
        raise ModelError.ValueError(
            title="Reference label is ambiguous",
            detail=(f"Cat({feat.name!r}, ref={feat.ref!r}): the label names levels {matches!r}."),
            code=Code.CAT_REF_AMBIGUOUS,
            where=caller,
            param=feat.name,
            got=feat.ref,
            expected=levels,
            hint="Pass the code of the reference level instead.",
        )
    return matches[0] if matches else feat.ref


def _level_labels(levels: list, value_labels: ResolvedLabels) -> dict[Any, str]:
    """Each level's value label; a label shared by several levels gets its code appended."""
    text = {lv: value_labels.display(lv, levels=levels) for lv in levels}
    shared = {t for t in text.values() if list(text.values()).count(t) > 1}
    return {lv: f"{t} ({lv})" if t in shared else t for lv, t in text.items()}


# Structural failures the kernel reports with a code. They are the user's
# problem to fix, not an internal error, so they are re-raised as ModelError
# with the engine's own message — which already names the offending column —
# plus the remedy.
_ENGINE_HINTS: dict[str, str] = {
    Code.RANK_DEFICIENT: "Drop the term named above, or the column it duplicates, and refit.",
    Code.INSUFFICIENT_OBSERVATIONS: "Fit fewer terms, or widen the domain.",
    Code.NON_FINITE_INPUT: "Replace the infinite or NaN entries, or drop those rows.",
    Code.NB_THETA_INVALID: "Omit theta= to estimate the dispersion from the data.",
    Code.NB_THETA_UNDEFINED: "Check the response, or pass theta= to fit at a known value.",
    "NB_THETA_DIVERGED": "Fit family='poisson', or pass theta= to fit at a known value.",
}


# Separation leaves directions the retained rows cannot see at all (a column
# that is zero on them, or one that duplicates another): on the diagonally
# normalized Gram matrix their eigenvalues are rounding, ~1e-16. A genuinely
# collinear design has already passed the kernel's rank check at 1e-11.
_NULL_EIG_TOL = 1e-10
_NULL_COMPONENT_TOL = 1e-6


def _not_identified(
    separation: tuple[int, list[float]] | None,
    k: int,
    *,
    params: Sequence[float] | None = None,
) -> tuple[list[int], list[tuple[dict[int, float], float]]]:
    """
    The coefficients a separated fit does not identify, from the kernel's Gram
    matrix of the rows the fit did not push to the boundary.

    Coefficient j is identified exactly when e_j is in that matrix's row space,
    i.e. when no direction of its null space moves it. With ``params``, also
    returns the combinations of unidentified coefficients that the retained
    rows do pin down, as ({index: +/-1}, value) -- e.g. the intercept plus the
    one level of a categorical that still varies. Only reported when there is
    exactly one such combination with unit coefficients, the form it takes for
    a categorical; anything else would not read as a sentence.
    """
    if separation is None:
        return [], []
    g = np.asarray(separation[1], dtype=float).reshape(k, k)
    d = np.diag(g)
    # An absent column has a zero row and column, so it lands in the null
    # space with its own unit vector; scaling it by 1 keeps that exact.
    t = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 1.0)
    ev, vec = np.linalg.eigh(g * t[:, None] * t[None, :])
    null = vec[:, ev < _NULL_EIG_TOL]
    if null.shape[1] == 0:
        return [], []
    flagged = [j for j in range(k) if float(np.sum(null[j] ** 2)) > _NULL_COMPONENT_TOL]
    if params is None or not flagged:
        return flagged, []

    # c'beta is identified when c is orthogonal to the null space of G, which
    # in the original coordinates is t * null.
    sub = (t[:, None] * null)[flagged]
    _, sv, vt = np.linalg.svd(sub.T)
    rank = int(np.sum(sv > _NULL_COMPONENT_TOL * max(1.0, float(sv.max(initial=0.0)))))
    free = vt[rank:]
    if free.shape[0] != 1:
        return flagged, []
    c = free[0] / np.max(np.abs(free[0]))
    if not np.allclose(np.abs(c), np.round(np.abs(c)), atol=1e-6):
        return flagged, []
    coef = {flagged[i]: float(np.round(v)) for i, v in enumerate(c) if round(abs(v)) == 1}
    if coef[min(coef)] < 0:
        coef = {j: -v for j, v in coef.items()}
    value = float(sum(v * params[j] for j, v in coef.items()))
    return flagged, [(coef, value)]


def _check_controls(*, alpha: float, tol: float, max_iter: int, caller: str) -> float:
    """Validate the fit's controls; returns ``alpha``."""
    alpha = validate_alpha(alpha, where=caller)
    if isinstance(max_iter, bool) or not isinstance(max_iter, int):
        raise ModelError.invalid_type(
            where=caller, param="max_iter", got=max_iter, expected="an integer >= 1"
        )
    if max_iter < 1:
        raise ModelError.invalid_range(where=caller, param="max_iter", got=max_iter, min_=1)
    if isinstance(tol, bool) or not isinstance(tol, (int, float)):
        raise ModelError.invalid_type(
            where=caller, param="tol", got=tol, expected="a positive number"
        )
    if not (math.isfinite(tol) and tol > 0):
        raise ModelError.invalid_range(where=caller, param="tol", got=tol, min_=0)
    return alpha


def _require_terms(terms: Sequence[str], *, caller: str) -> None:
    """Refuse a model with no column to fit: no intercept and no predictor."""
    if terms:
        return
    raise ModelError.invalid_value(
        where=caller,
        param="intercept",
        got=False,
        detail="The model has no intercept and no predictor, so there is nothing to estimate.",
        hint="Pass x=[...], or leave intercept=True.",
    )


def _residual_df(design_df: float, k: int) -> float:
    """R svyglm's ``degf(design) - (k - 1)``; NaN when nothing is left, so tests are NaN."""
    df = design_df - (k - 1)
    return df if df > 0 else math.nan


def _wald_tests(beta: np.ndarray, cov: np.ndarray, df_design: float) -> tuple[FDist, FDist]:
    """
    The joint Wald test that ``beta`` is zero, ``F = beta' V^-1 beta / p`` on
    (p, df), and its design-adjusted form ``F (df - p + 1) / df`` on
    (p, df - p + 1); NaN when a tested coefficient is not identified.
    """
    from scipy import stats

    f_val = 0.0
    f_adj_val = 0.0
    df_num = 0.0
    df_den_adj = df_design
    p_wald = 1.0
    p_adj = 1.0

    p_terms = len(beta)
    if p_terms > 0 and not np.isfinite(cov).all():
        # A tested coefficient is not identified.
        df_num = float(p_terms)
        f_val = f_adj_val = p_wald = p_adj = float("nan")
    elif p_terms > 0:
        df_num = float(p_terms)
        try:
            cov_inv = np.linalg.solve(cov, beta)
            f_val = float(beta @ cov_inv) / p_terms
            # Adjusted F: accounts for design df
            if df_design - p_terms + 1 > 0:
                df_den_adj = df_design - p_terms + 1
                f_adj_val = f_val * df_den_adj / df_design
                p_adj = float(stats.f.sf(f_adj_val, p_terms, df_den_adj))
            else:
                f_adj_val = f_val
                p_adj = float(stats.f.sf(f_val, p_terms, df_design))
            p_wald = float(stats.f.sf(f_val, p_terms, df_design))
        except np.linalg.LinAlgError:
            log.warning("Singular covariance matrix; Wald F-test not computed.")

    return (
        FDist(value=f_val, df_num=df_num, df_den=df_design, p_value=p_wald),
        FDist(value=f_adj_val, df_num=df_num, df_den=df_den_adj, p_value=p_adj),
    )


def _replicate_spread(
    rep_wgts: Any,
    rep_cols: Sequence[str],
    rep_fits: Sequence[tuple[Any, Any, str | None]],
    params: np.ndarray,
    *,
    caller: str,
    model: str,
) -> tuple[np.ndarray, dict[int, int]]:
    """
    The replicate covariance of ``params`` from the refits' (params,
    separation, error), and per parameter the number of refits that do not
    identify it.
    """
    k = len(params)
    rep_params = []
    rep_separated: dict[int, int] = {}
    for rc, (r_params, r_sep, r_err) in zip(rep_cols, rep_fits):
        if r_err is not None:
            raise ModelError.RuntimeError(
                title=f"Replicate {model} fit failed",
                detail=f"Refit with replicate weight {rc!r} failed: {r_err}",
                code=Code.REPLICATE_FIT_FAILED,
                where=caller,
            )
        rep_params.append(np.asarray(r_params, dtype=float))
        for j in _not_identified(r_sep, k)[0]:
            rep_separated[j] = rep_separated.get(j, 0) + 1
    B = np.vstack(rep_params)
    # The variant computes its own coefficients, the same call the
    # estimation path makes. Re-deriving them here from a method label
    # is what let regression and estimation disagree about a design.
    # The count of replicates actually fitted wins over the recorded one.
    if getattr(rep_wgts, "n_reps", B.shape[0]) != B.shape[0]:
        rep_wgts = msgspec.structs.replace(rep_wgts, n_reps=B.shape[0])
    coefs_r = np.asarray(rep_wgts.coefficients(), dtype=float)
    Bc = B - (params if rep_wgts.variance_center == "estimate" else B.mean(axis=0))
    return (Bc * coefs_r[:, None]).T @ Bc, rep_separated


def _confined(
    level_df: pl.DataFrame, y: str, term: str, by_level: pl.DataFrame, level_names: Sequence[str]
) -> list[str]:
    """Each level of ``term`` holding one end of the outcome's codes that no other row reaches."""
    said = []
    for lv, lo, hi in by_level.iter_rows():
        rest = level_df.filter(pl.col(term) != lv)[y]
        if rest.is_empty():
            continue
        if rest.max() < lo:
            at = level_names[int(lo)]
            said.append(
                f"at {at} or above in every row with {term} == {lv!r} and below {at} in every "
                "other row"
            )
        elif rest.min() > hi:
            at = level_names[int(hi)]
            said.append(
                f"at {at} or below in every row with {term} == {lv!r} and above {at} in every "
                "other row"
            )
    return said


def _as_model_error(exc: Exception, *, caller: str) -> ModelError | None:
    """Recognise an engine failure that the caller can act on."""
    if not isinstance(exc, (rs.KernelValueError, rs.KernelRuntimeError)):
        return None
    hint = _ENGINE_HINTS.get(exc.code)
    if hint is None:
        return None
    return ModelError.ValueError(
        title="GLM cannot be fitted",
        detail=str(exc),
        code=exc.code,
        where=caller,
        hint=hint,
    )


def _normalize_family(family: FamilyArg, *, caller: str) -> str:
    """The family's spelling as ``fit(family=)`` takes it, case-insensitively."""
    if isinstance(family, DistFamily):
        family = family.name.lower()  # type: ignore[assignment]
    if not isinstance(family, str):
        raise ModelError.invalid_type(
            where=caller, param="family", got=family, expected=f"one of {_FAMILY_NAMES}"
        )
    key = family.strip().lower()
    if key in _FAMILIES:
        return key
    spelling = _FAMILY_SPELLINGS.get(key)
    raise ModelError.ValueError(
        title="Unknown family",
        detail=f"Unknown family {family!r}. Use {_FAMILY_NAMES}.",
        code=Code.INVALID_CHOICE,
        where=caller,
        param="family",
        got=family,
        expected=_FAMILY_NAMES,
        hint=f"Spell it family={spelling!r}." if spelling else None,
    )


def _normalize_link(link: LinkArg | None, *, caller: str) -> str | None:
    """
    Normalize user-facing link string to canonical lowercase form.

    Accepts (case-insensitive):
      - None                → auto (canonical link for family)
      - "identity"
      - "logit"
      - "probit"
      - "cauchit"
      - "cloglog"
      - "log"
      - "sqrt"
      - "inverse"
      - "inverse_squared"
    """
    _MAP = {
        "identity": "identity",
        "logit": "logit",
        "probit": "probit",
        "cauchit": "cauchit",
        "cloglog": "cloglog",
        "log": "log",
        "sqrt": "sqrt",
        "inverse": "inverse",
        "inverse_squared": "inverse_squared",
    }
    if link is None:
        return None
    if not isinstance(link, str):
        raise ModelError.invalid_type(
            where=caller, param="link", got=link, expected=f"one of {_LINK_NAMES} or None"
        )
    result = _MAP.get(link.strip().lower())
    if result is None:
        raise ModelError.ValueError(
            title="Unknown link",
            detail=f"Unknown link {link!r}. Use {_LINK_NAMES}.",
            code=Code.INVALID_CHOICE,
            where=caller,
            param="link",
            got=link,
            expected=_LINK_NAMES,
        )
    return result


def _method_for(family: str) -> str:
    """The call that replaces ``fit(family=family)``."""
    method = _OUTCOME_METHOD[family]
    if method == "binary":
        return "sample.glm.binary()"
    return f"sample.glm.{method}(family={family!r})"


def _family_for(method: str, family: Any, allowed: tuple[str, ...]) -> str:
    """``family`` as ``fit(family=)`` spells it, refused unless ``method`` fits it."""
    where = f"GLM.{method}"
    names = ", ".join(repr(f) for f in allowed[:-1]) + f" or {allowed[-1]!r}"
    if isinstance(family, DistFamily):
        key = family.name.lower()
    elif isinstance(family, str):
        key = family.strip().lower()
    else:
        raise ModelError.invalid_type(
            where=where, param="family", got=family, expected=f"one of {names}"
        )
    if key in allowed:
        return key
    known = _FAMILY_SPELLINGS.get(key, key)
    if known in allowed:
        hint: str | None = f"Spell it family={known!r}."
    elif known in _OUTCOME_METHOD:
        hint = f"Use {_method_for(known)}."
    else:
        hint = None
    raise ModelError.ValueError(
        title="Family not admitted",
        detail=f"{method}() fits family {names}, not {family!r}.",
        code=Code.INVALID_CHOICE,
        where=where,
        param="family",
        got=family,
        expected=list(allowed),
        hint=hint,
    )


class GLM:
    """
    Generalized Linear Models for Complex Survey Data.

    Access via `sample.glm`; one method per kind of outcome.

    Examples
    --------
    >>> fit = sample.glm.continuous("income", x=["age", Cat("region")])
    >>> fit = sample.glm.binary("poor", x=["age"], where=svy.col("sex") == "F")
    >>> fit = sample.glm.count("visits", x=["age"], family="negative_binomial")
    >>> fit.predict(new_data)
    """

    __getattr__ = guided_getattr("GLM", "sample.glm")

    __slots__ = ("_linearized", "_replicates", "_sample")

    def __init__(self, sample: Sample) -> None:
        self._sample = sample
        # The sample under each replicate weight, when its fits impute a variable again.
        self._replicates: Iterable[Sample] | None = None
        self._linearized: Any = None

    def __repr__(self) -> str:
        return (
            "<GLM: sample.glm.continuous(), binary(), count(), ordinal() or multinomial() "
            "returns the fit>"
        )

    def continuous(
        self,
        y: str,
        *,
        x: Sequence[Feature] | None = None,
        intercept: bool = True,
        family: ContinuousFamily = "gaussian",
        link: ContinuousLink | None = None,
        offset: str | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        drop_nulls: bool = False,
        tol: float = 1e-8,
        max_iter: int = 100,
        alpha: float = 0.05,
    ) -> GLMFit:
        """
        Fit a GLM to a continuous outcome.

        Parameters
        ----------
        family : {"gaussian", "gamma", "inverse_gaussian"}, default "gaussian"
            Gamma and inverse Gaussian need a positive outcome.
        link : str, optional
            None uses the family's canonical link; a link the family does not
            admit in R raises (``FAMILY_LINKS``).
        offset : str, optional
            Column entered on the link scale with its coefficient fixed at 1;
            ``predict()``'s ``newdata`` needs it too.
        where : WhereArg, optional
            Domain: the variance keeps the full design, as R's
            ``svyglm(design = subset(d, ...))``.
        method : {"taylor", "replication"}, default "taylor"
            ``"replication"`` refits with each replicate weight.
        drop_nulls : bool, default False
            Exclude rows missing the response or a covariate from the fit; they
            keep their place in the variance. Without it such a row raises.
        """
        family_name = _family_for("continuous", family, ("gaussian", "gamma", "inverse_gaussian"))
        return self._fit(
            y,
            caller="GLM.continuous",
            x=x,
            intercept=intercept,
            family=family_name,  # type: ignore[arg-type]
            link=link,
            offset=offset,
            where=where,
            method=method,
            drop_nulls=drop_nulls,
            tol=tol,
            max_iter=max_iter,
            alpha=alpha,
        )

    def binary(
        self,
        y: str,
        *,
        x: Sequence[Feature] | None = None,
        intercept: bool = True,
        link: BinaryLink | None = None,
        offset: str | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        drop_nulls: bool = False,
        tol: float = 1e-8,
        max_iter: int = 100,
        alpha: float = 0.05,
    ) -> GLMFit:
        """
        Fit a binomial GLM to a 0/1 outcome.

        Parameters
        ----------
        link : {"logit", "probit", "cauchit", "cloglog", "log", "identity"}, optional
            None uses the logit.
        offset : str, optional
            Column entered on the link scale with its coefficient fixed at 1;
            ``predict()``'s ``newdata`` needs it too.
        where : WhereArg, optional
            Domain: the variance keeps the full design, as R's
            ``svyglm(design = subset(d, ...))``.
        method : {"taylor", "replication"}, default "taylor"
            ``"replication"`` refits with each replicate weight.
        drop_nulls : bool, default False
            Exclude rows missing the response or a covariate from the fit; they
            keep their place in the variance. Without it such a row raises.
        """
        return self._fit(
            y,
            caller="GLM.binary",
            x=x,
            intercept=intercept,
            family="binomial",
            link=link,
            offset=offset,
            where=where,
            method=method,
            drop_nulls=drop_nulls,
            tol=tol,
            max_iter=max_iter,
            alpha=alpha,
        )

    def count(
        self,
        y: str,
        *,
        x: Sequence[Feature] | None = None,
        intercept: bool = True,
        family: CountFamily = "poisson",
        link: CountLink | None = None,
        theta: float | None = None,
        offset: str | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        drop_nulls: bool = False,
        tol: float = 1e-8,
        max_iter: int = 100,
        alpha: float = 0.05,
    ) -> GLMFit:
        """
        Fit a GLM to a non-negative count outcome.

        Parameters
        ----------
        link : {"log", "identity", "sqrt"}, optional
            None uses the log.
        theta : float, optional
            Negative binomial dispersion, ``Var(mu) = mu + mu^2/theta``; only
            meaningful for ``family='negative_binomial'``. Left out, it is
            estimated by maximum likelihood and the standard errors come from
            the joint ``(coefficients, theta)`` sandwich (R ``svymle``); given,
            it is treated as known (``svyglm(family = negative.binomial(theta))``).
            A replicate design needs it given.
        offset : str, optional
            Column entered on the link scale with its coefficient fixed at 1,
            e.g. log-exposure for a rate model; ``predict()``'s ``newdata``
            needs it too.
        where : WhereArg, optional
            Domain: the variance keeps the full design, as R's
            ``svyglm(design = subset(d, ...))``.
        method : {"taylor", "replication"}, default "taylor"
            ``"replication"`` refits with each replicate weight.
        drop_nulls : bool, default False
            Exclude rows missing the response or a covariate from the fit; they
            keep their place in the variance. Without it such a row raises.
        """
        family_name = _family_for("count", family, ("poisson", "negative_binomial"))
        return self._fit(
            y,
            caller="GLM.count",
            x=x,
            intercept=intercept,
            family=family_name,  # type: ignore[arg-type]
            link=link,
            theta=theta,
            offset=offset,
            where=where,
            method=method,
            drop_nulls=drop_nulls,
            tol=tol,
            max_iter=max_iter,
            alpha=alpha,
        )

    @experimental
    def ordinal(
        self,
        y: str | Ord,
        *,
        x: Sequence[Feature] | None = None,
        link: OrdinalLink = "logit",
        offset: str | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        drop_nulls: bool = False,
        tol: float = 1e-8,
        max_iter: int = 100,
        alpha: float = 0.05,
    ) -> OrdinalFit:
        """
        Fit a cumulative link (proportional odds) model to an ordered outcome.

        The model is ``F^-1 P(Y <= j) = kappa_j - x'beta``, as R ``svyolr`` and
        Stata ``ologit`` write it: J - 1 cut points ``kappa_j`` take the place
        of an intercept, and a positive slope moves mass to higher levels.

        Parameters
        ----------
        y : str or svy.Ord
            The outcome. Its levels are ordered as ``Cat`` orders them (numeric
            codes ascend, an Enum keeps its order) or by ``Ord(y, levels=[...])``,
            which a String column needs. At least 3 levels, each with weight in
            the domain.
        link : {"logit", "probit", "cloglog", "loglog", "cauchit"}, default "logit"
            ``F``, with MASS ``polr``'s meanings: ``cloglog`` is
            ``1 - exp(-exp(q))`` (proportional hazards) and ``loglog`` is
            ``exp(-exp(-q))``. R's ``svyolr(method="cloglog")`` fits the
            latter, svy's ``loglog``.
        offset : str, optional
            Column added to ``x'beta`` with its coefficient fixed at 1.
        where : WhereArg, optional
            Domain: the variance keeps the full design, as R's
            ``svyolr(design = subset(d, ...))``.
        method : {"taylor", "replication"}, default "taylor"
            ``"replication"`` refits with each replicate weight, starting from
            the full-sample fit.
        drop_nulls : bool, default False
            Exclude rows missing the outcome or a covariate from the fit; they
            keep their place in the variance. Without it such a row raises.

        Returns
        -------
        OrdinalFit
            Slopes in ``coefs``, cut points in ``cuts`` (named ``"1|2"`` as R
            names them). The t tests and the slopes' Wald F use the design df
            less the number of slopes, as R's ``svyolr``.
        """
        from svy.glm._ordinal import fit_ordinal

        return fit_ordinal(
            self,
            y,
            caller="GLM.ordinal",
            x=x,
            link=link,
            offset=offset,
            where=where,
            method=method,
            drop_nulls=drop_nulls,
            tol=tol,
            max_iter=max_iter,
            alpha=alpha,
        )

    @experimental
    def multinomial(
        self,
        y: str | Cat,
        *,
        x: Sequence[Feature] | None = None,
        intercept: bool = True,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        drop_nulls: bool = False,
        tol: float = 1e-8,
        max_iter: int = 100,
        alpha: float = 0.05,
    ) -> MultinomialFit:
        """
        Fit a baseline-category (multinomial) logit to an unordered outcome.

        The model is ``log P(Y = j) / P(Y = b) = x'beta_j``, one equation per
        level ``j`` other than the base ``b``, as Stata ``mlogit`` writes it.

        Parameters
        ----------
        y : str or svy.Cat
            The outcome. Its levels are ordered as ``Cat`` orders them (numeric
            codes ascend, an Enum keeps its order, text sorts); the base is
            ``Cat(y, ref=)``, a level or its value label, else the first level.
            At least 3 levels, each with weight in the domain.
        intercept : bool, default True
            An intercept in every equation; False is Stata's ``noconstant``.
        where : WhereArg, optional
            Domain: the variance keeps the full design, as Stata's ``subpop()``.
        method : {"taylor", "replication"}, default "taylor"
            ``"replication"`` refits with each replicate weight, starting from
            the full-sample fit.
        drop_nulls : bool, default False
            Exclude rows missing the outcome or a covariate from the fit; they
            keep their place in the variance. Without it such a row raises.

        Returns
        -------
        MultinomialFit
            Coefficients keyed by (outcome, term), one block per non-base
            level. The t tests and the slopes' Wald F use the design df, as
            Stata's ``svy: mlogit``.
        """
        from svy.glm._multinomial import fit_multinomial

        return fit_multinomial(
            self,
            y,
            caller="GLM.multinomial",
            x=x,
            intercept=intercept,
            where=where,
            method=method,
            drop_nulls=drop_nulls,
            tol=tol,
            max_iter=max_iter,
            alpha=alpha,
        )

    def fit(
        self,
        y: str,
        *,
        x: Sequence[Feature] | None = None,
        intercept: bool = True,
        family: FamilyArg = "gaussian",
        link: LinkArg | None = None,
        theta: float | None = None,
        offset: str | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        drop_nulls: bool = False,
        tol: float = 1e-8,
        max_iter: int = 100,
        alpha: float = 0.05,
    ) -> GLMFit:
        """
        .. deprecated:: 2026.1
           sample.glm.fit() is deprecated since svy 2026.1 and will be removed in 2027.0.
           Use sample.glm.continuous(), binary() or count() instead.

        Fit a GLM to the survey data.

        Parameters
        ----------
        y : str
            Response variable column name.
        x : sequence of Feature, optional
            Predictor variables. Can be strings or Cat/Cross terms.
        intercept : bool
            Include intercept term.
        family : str
            Distribution family: ``'gaussian'``, ``'binomial'``, ``'poisson'``,
            ``'gamma'``, ``'inverse_gaussian'``, or ``'negative_binomial'``.
        link : str, optional
            Link function: ``'identity'``, ``'logit'``, ``'probit'``,
            ``'cauchit'``, ``'cloglog'``, ``'log'``, ``'sqrt'``, ``'inverse'``,
            or ``'inverse_squared'``. If None, uses the canonical link for the
            family. Each family admits exactly the links R's family objects do,
            so an unusable pairing raises rather than fitting (see
            ``FAMILY_LINKS``).
        theta : float, optional
            Negative binomial dispersion, ``Var(mu) = mu + mu^2/theta``. Only
            meaningful for ``family='negative_binomial'``.

            Left out, theta is estimated by maximum likelihood alongside the
            coefficients, and the reported standard errors come from the joint
            ``(coefficients, theta)`` design-based sandwich — R
            ``survey::svymle`` over the negative binomial likelihood, the
            method in Lumley's *Complex Surveys* (Appendix E). ``stats.theta``
            and ``stats.theta_se`` carry the estimate.

            Supplied, theta is treated as known: there is no row for it, the
            variance conditions on it (matching
            ``svyglm(family = MASS::negative.binomial(theta))``), and
            ``stats.theta_se`` is None. The two are materially different
            numbers, not two routes to the same one.
        offset : str, optional
            Column holding a known term on the *link* scale, entered with its
            coefficient fixed at 1. The usual use is a rate model: Poisson
            counts with ``offset`` set to log-exposure make the fitted
            coefficients log rate ratios. The same column must be present in
            any ``newdata`` passed to ``predict()``.
        where : WhereArg, optional
            Domain restriction (e.g. ``svy.col("sex") == "F"``). Unlike pre-filtering
            with ``wrangling.filter_records``, this preserves the full design
            structure for the variance computation, producing correct domain-
            estimation standard errors that match R's
            ``svyglm(..., design = subset(d, ...))``.
        method : {"taylor", "replication"}, default "taylor"
            Variance method: Taylor linearization;
            ``"replication"`` refits the model with each replicate weight and
            takes the spread of the coefficients (R's ``svyglm`` on a
            ``svrepdesign``), with df the replicate df less the extra
            coefficients.
        drop_nulls : bool, default False
            Exclude rows missing the response or a covariate from the fit; they keep
            their place in the variance. Without it such a row raises, as does a
            missing stratum, PSU or weight.
        tol : float
            Convergence tolerance.
        max_iter : int
            Maximum IRLS iterations.
        alpha : float
            Significance level for confidence intervals.

        Returns
        -------
        GLMFit
            The fit. A categorical term's levels print by their value labels
            (``area_RURAL``); ``term`` keeps the code.
        """
        # deprecated() takes a fixed replacement; this one depends on the family.
        warn_deprecated(
            "sample.glm.fit()",
            since="2026.1",
            remove_in="2027.0",
            use=_method_for(_normalize_family(family, caller="GLM.fit")),
        )
        return self._fit(
            y,
            caller="GLM.fit",
            x=x,
            intercept=intercept,
            family=family,
            link=link,
            theta=theta,
            offset=offset,
            where=where,
            method=method,
            drop_nulls=drop_nulls,
            tol=tol,
            max_iter=max_iter,
            alpha=alpha,
        )

    @accounts_for_imputation
    @reports_findings
    def _fit(
        self,
        y: str,
        *,
        caller: str,
        x: Sequence[Feature] | None = None,
        intercept: bool = True,
        family: FamilyArg = "gaussian",
        link: LinkArg | None = None,
        theta: float | None = None,
        offset: str | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        drop_nulls: bool = False,
        tol: float = 1e-8,
        max_iter: int = 100,
        alpha: float = 0.05,
    ) -> GLMFit:
        """The fit behind every outcome method, for any family."""
        alpha = _check_controls(alpha=alpha, tol=tol, max_iter=max_iter, caller=caller)

        # Resolve family/link
        family_name = _normalize_family(family, caller=caller)
        fam_str = _FAMILIES[family_name]
        link_str = resolve_link(fam_str, _normalize_link(link, caller=caller), where=caller)

        mf = self._model_frame(
            y,
            caller=caller,
            x=x,
            intercept=intercept,
            offset=offset,
            where=where,
            method=method,
            drop_nulls=drop_nulls,
        )
        _require_terms(mf.feature_names, caller=caller)
        prep, eng_df, level_df, dom_col = mf.prep, mf.eng_df, mf.level_df, mf.dom_col
        w_f, s_f, p_f, off_f = mf.w_f, mf.s_f, mf.p_f, mf.off_f
        fpc_name, calib_kw, feature_names = mf.fpc_name, mf.calib_kw, mf.feature_names

        # Validate response over the rows the fit will actually use (the
        # full frame may hold out-of-domain rows with other y values).
        y_data = level_df.get_column(y).drop_nulls()
        self._validate_response(y_data, fam_str, caller=caller)

        # ── Call Rust ─────────────────────────────────────────────────────
        # Always returns Vec<(level, ...)> with one entry per by-level, or a
        # single entry with level="" when by_col is None.
        def _run_engine(
            weight_name: str,
            fpc: str | None,
            *,
            family_name: str | None = None,
            theta_val: float | None = None,
        ):
            res = rs.fit_glm_rs(
                y_name=y,
                x_names=feature_names,
                weight_name=weight_name,
                stratum_name=s_f,
                psu_name=p_f,
                fpc_name=fpc,
                offset_name=off_f,
                where_col=dom_col,
                family=family_name or fam_str,
                link=link_str,
                theta=theta_val if theta_val is not None else theta,
                tol=tol,
                max_iter=max_iter,
                data=eng_df,
                singleton_method=prep.singleton_method if weight_name == w_f else None,
                **(calib_kw if weight_name == w_f else {}),
            )
            if not res:
                raise RuntimeError("GLM engine returned no results.")
            return res[0]

        try:
            chosen = _run_engine(w_f, fpc_name)
        except Exception as e:
            mapped = _as_model_error(e, caller=caller)
            if mapped is not None:
                raise mapped from e
            # Coded kernel errors and a ModelError from the negative binomial
            # path already say what went wrong; only an unrecognised failure
            # gets wrapped.
            if isinstance(e, (RuntimeError, ModelError, rs.KernelValueError)):
                raise
            raise RuntimeError(f"Rust GLM engine failed: {e}") from e

        return self._finalize_fit(
            y=y,
            offset=offset,
            where=where,
            intercept=intercept,
            family_name=family_name,
            fam_str=fam_str,
            link_str=link_str,
            theta=theta,
            tol=tol,
            alpha=alpha,
            caller=caller,
            mf=mf,
            chosen=chosen,
            rep_fits_given=None,
            run_engine=_run_engine,
            x=x,
            max_iter=max_iter,
        )

    def _finalize_fit(
        self,
        *,
        y: str,
        offset: str | None,
        where: WhereArg,
        intercept: bool,
        family_name: str,
        fam_str: str,
        link_str: str,
        theta: float | None,
        tol: float,
        alpha: float,
        caller: str,
        mf: _ModelFrame,
        chosen: Any,
        rep_fits_given: list[Any] | None,
        run_engine: Callable[..., Any] | None,
        x: Sequence[Feature] | None,
        max_iter: int,
        eng_df_override: pl.DataFrame | None = None,
        rows_df_override: pl.DataFrame | None = None,
        level_df_override: pl.DataFrame | None = None,
    ) -> GLMFit:
        from scipy import stats

        df, eng_df, level_df, dom_col = (
            rows_df_override if rows_df_override is not None else mf.df,
            eng_df_override if eng_df_override is not None else mf.eng_df,
            level_df_override if level_df_override is not None else mf.level_df,
            mf.dom_col,
        )
        w_col, w_f, s_f, p_f, off_f = mf.w_col, mf.w_f, mf.s_f, mf.p_f, mf.off_f
        rep_cols, rep_f, _rep, design0 = mf.rep_cols, mf.rep_f, mf.rep, self._sample._design
        findings = mf.findings
        feature_names, term_info, term_labels = mf.feature_names, mf.term_info, mf.term_labels

        (
            _level,
            beta,
            cov_flat,
            naive_flat,
            scale,
            df_resid,
            dev,
            null_dev,
            iters,
            n_obs,
            converged,
            (dispersion, separation),
        ) = chosen

        # ── Post-process ──────────────────────────────────────────────────
        k = len(feature_names)
        not_identified, combos = _not_identified(separation, k, params=beta)
        n = n_obs
        cov_mat = np.array(cov_flat).reshape(k, k)
        naive_cov = np.array(naive_flat).reshape(k, k)
        params_arr = np.array(beta)

        w_all = eng_df.get_column(w_f).to_numpy().astype(float)
        if dom_col is not None:
            in_dom_mask = eng_df.get_column(dom_col).to_numpy() & (w_all > 0)
        else:
            in_dom_mask = w_all > 0
        _n_in = int(in_dom_mask.sum())
        _sum_in = float(w_all[in_dom_mask].sum())
        _n_all = int(len(w_all))
        _sum_all = float(w_all.sum())
        rho = (
            (_n_in / _sum_in) * (_sum_all / _n_all)
            if _sum_in > 0 and _n_all > 0 and _sum_all > 0
            else 1.0
        )
        dev = dev * rho
        null_dev = null_dev * rho
        naive_cov = naive_cov / rho
        scale = scale * rho

        in_dom_df = eng_df.filter(pl.Series(in_dom_mask))
        df_design = _residual_df(self._compute_design_df(in_dom_df, s_f, p_f, n), k)

        rep_wgts = design0.rep_wgts if rep_cols else None
        if rep_wgts is not None and rep_cols and dispersion is not None and theta is None:
            raise ModelError.ValueError(
                title="Replicate variance needs a known dispersion",
                detail=(
                    "On a replicate-weight design the negative binomial's theta "
                    "would have to be re-estimated inside every replicate for the "
                    "spread of the refits to mean anything, and it is not. Pass "
                    "theta= to fit every replicate at a known dispersion."
                ),
                code=Code.NB_REPLICATE_THETA,
                where=caller,
                hint="Estimate theta once on the full sample, then pass it.",
            )
        rep_separated: dict[int, int] = {}
        if rep_wgts is not None and rep_cols:
            if rep_fits_given is not None:
                rep_fits = rep_fits_given
            else:
                fused_fits = self._glm_reps_imputed(
                    y=y,
                    x=x,
                    offset=offset,
                    where=where,
                    mf=mf,
                    fam_str=fam_str,
                    link_str=link_str,
                    theta=theta,
                    tol=tol,
                    max_iter=max_iter,
                    caller=caller,
                )
                if fused_fits is not None:
                    rep_fits = fused_fits
                elif hasattr(rs, "fit_glm_reps_rs"):
                    rep_fits = _replicate_fits(
                        lambda data, weights: rs.fit_glm_reps_rs(
                            y_name=y,
                            x_names=feature_names,
                            rep_weight_names=weights,
                            data=data,
                            stratum_name=s_f if mf.refits is None else None,
                            psu_name=p_f if mf.refits is None else None,
                            offset_name=off_f,
                            where_col=dom_col,
                            family=fam_str,
                            link=link_str,
                            theta=theta,
                            tol=tol,
                            max_iter=max_iter,
                        ),
                        eng_df,
                        rep_f,
                        mf.refits,
                        frames_kernel=(
                            lambda frames, w_name: rs.fit_glm_reps_frames_rs(
                                y_name=y,
                                x_names=feature_names,
                                weight_name=w_name,
                                frames=frames,
                                offset_name=off_f,
                                where_col=dom_col,
                                family=fam_str,
                                link=link_str,
                                theta=theta,
                                tol=tol,
                                max_iter=max_iter,
                            )
                        )
                        if hasattr(rs, "fit_glm_reps_frames_rs")
                        else None,
                    )
                else:
                    assert run_engine is not None
                    rep_fits = []
                    for rf in rep_f:
                        try:
                            r_chosen = run_engine(rf, None)
                        except Exception as e:
                            rep_fits.append((None, None, str(e)))
                            break
                        rep_fits.append((r_chosen[1], r_chosen[11][1], None))
            cov_mat, rep_df, rep_separated = self._replicate_cov(
                rep_cols, rep_fits, params_arr, caller=caller, model="GLM"
            )
            df_design = _residual_df(rep_df, k)

        if self._linearized is not None and not rep_cols:
            bread_unscaled = (_n_all / _sum_all) * np.array(naive_flat, dtype=float).reshape(k, k)
            cov_mat = self._linearized.covariance(
                mf=mf,
                fam_str=fam_str,
                link_str=link_str,
                theta=theta,
                beta=params_arr,
                bread=bread_unscaled,
                in_dom_mask=in_dom_mask,
                y=y,
                offset=offset,
            )

        # A coefficient that is not identified in the fit, or in any replicate
        # refit, has no variance to report: its row and column are the
        # rounding of a near-singular bread, or the spread of refits that
        # stopped at arbitrary points.
        unidentified = sorted(set(not_identified) | set(rep_separated))
        if unidentified:
            cov_mat = cov_mat.copy()
            cov_mat[unidentified, :] = np.nan
            cov_mat[:, unidentified] = np.nan

        _var = np.diag(cov_mat)
        se_arr = np.sqrt(np.where(_var >= 0, _var, np.nan))

        eff_p = self._effective_parameters(naive_cov, cov_mat, intercept)
        if fam_str == "gaussian" and link_str == "identity":
            aic_val = self._gaussian_daic(
                eng_df=eng_df,
                y=y,
                feature_names=feature_names,
                params=params_arr,
                w_all=w_all,
                in_dom_mask=in_dom_mask,
                naive_cov=naive_cov,
                cov=cov_mat,
                intercept=intercept,
                offset_col=off_f,
            )
        else:
            aic_val = dev + 2.0 * eff_p if eff_p is not None else None
        if unidentified:
            aic_val = float("nan")

        if not converged:
            self._sample.warn(
                ModelWarning(
                    code=Code.GLM_NOT_CONVERGED,
                    title="GLM did not converge",
                    detail=(
                        f"GLM did not converge in {iters} iterations (tol={tol:g}); the "
                        "coefficients and standard errors below are the last iterate. "
                        "Raise max_iter, or check for separation in the response."
                    ),
                    where=caller,
                    param="max_iter",
                    got={"iterations": iters},
                    expected={"tol": tol},
                )
            )

        if unidentified:
            self._warn_separation(
                caller=caller,
                y=y,
                extremes=[("0", 0), ("1", 1)] if fam_str == "binomial" else [("0", 0)],
                level_df=level_df,
                term_info=term_info,
                feature_names=feature_names,
                term_labels=term_labels,
                not_identified=not_identified,
                combos=combos,
                rep_separated=rep_separated,
                n_reps=len(rep_cols),
                boundary_rows=separation[0] if separation is not None else 0,
                n=n,
                also_nan="as are the AIC and the model Wald test",
            )

        stats_struct = self._build_stats(
            n,
            k,
            scale,
            dev,
            null_dev,
            iters,
            df_design,
            intercept,
            params_arr,
            cov_mat,
            aic_val,
        )
        if dispersion is not None:
            theta_hat, theta_se = dispersion
            stats_struct = msgspec.structs.replace(
                stats_struct, theta=theta_hat, theta_se=theta_se
            )

        t_crit = stats.t.ppf(1 - alpha / 2, df_design)
        coef_list = []
        for i, name in enumerate(feature_names):
            est, se = params_arr[i], se_arr[i]
            if not np.isfinite(se):
                t_val = p_val = float("nan")
            else:
                t_val = est / se if se > 0 else 0.0
                p_val = 2 * stats.t.sf(abs(t_val), df_design)

            coef_list.append(
                GLMCoef(
                    term=name,
                    est=est,
                    se=se,
                    lci=est - t_crit * se,
                    uci=est + t_crit * se,
                    wald=TDist(value=t_val, df=df_design, p_value=p_val),
                    label=term_labels.get(name),
                )
            )

        return GLMFit(
            y=y,
            family=family_name,
            link=link_str,
            offset=offset,
            stats=stats_struct,
            coefs=coef_list,
            covariance=cov_mat,
            alpha=alpha,
            variance="Taylor" if _rep is None else str(_rep.method),
            where=format_where_clause(where),
            findings=tuple(findings),
            _term_info=term_info,
            _rows=FitRows(frame=df, weight_col=w_col, domain_col=dom_col),
        )

    def _fit_batch(
        self,
        y: str,
        *,
        used: Sequence[Any],
        caller: str,
        x: Sequence[Feature] | None = None,
        intercept: bool = True,
        family: FamilyArg = "gaussian",
        link: LinkArg | None = None,
        theta: float | None = None,
        offset: str | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        drop_nulls: bool = False,
        tol: float = 1e-8,
        max_iter: int = 100,
        alpha: float = 0.05,
    ) -> list[GLMFit] | None:
        """Fit all M multiple-imputation GLMs in one parallel Rust ``fit_glm_batch_rs`` call."""
        alpha = _check_controls(alpha=alpha, tol=tol, max_iter=max_iter, caller=caller)
        family_name = _normalize_family(family, caller=caller)
        fam_str = _FAMILIES[family_name]
        link_str = resolve_link(fam_str, _normalize_link(link, caller=caller), where=caller)

        mf = self._model_frame(
            y,
            caller=caller,
            x=x,
            intercept=intercept,
            offset=offset,
            where=where,
            method=method,
            drop_nulls=drop_nulls,
        )
        _require_terms(mf.feature_names, caller=caller)
        if mf.df.height != self._sample._data.height:
            return None

        by_name = {r.y: r for r in used}
        m = len(used[0].y_imputed)
        raw = self._sample._data

        # Attach every imputation's numeric columns to the shared engine frame.
        extra_cols = [c for r in used for c in r.y_imputed if c not in mf.eng_df.columns]
        shared_df = mf.eng_df
        if extra_cols:
            shared_df = shared_df.with_columns(
                [raw.get_column(c).cast(pl.Float64).fill_null(0.0).alias(c) for c in extra_cols]
            )

        in_dom_expr = pl.col(mf.w_f) > 0
        if mf.dom_col is not None:
            in_dom_expr = in_dom_expr & pl.col(mf.dom_col)
        dom_mask_series = shared_df.select(in_dom_expr).to_series()

        y_names = list(by_name[y].y_imputed) if y in by_name else [y] * m
        for yn in dict.fromkeys(y_names):
            self._validate_response(
                shared_df.filter(dom_mask_series).get_column(yn), fam_str, caller=caller
            )

        x_names_per_imp = [
            [by_name[fn].y_imputed[i] if fn in by_name else fn for fn in mf.feature_names]
            for i in range(m)
        ]
        if offset is not None:
            offset_names: list[str] | None = (
                list(by_name[offset].y_imputed) if offset in by_name else [mf.off_f] * m  # type: ignore[list-item]
            )
        else:
            offset_names = None

        need_reps = bool(mf.rep_cols and not (fam_str == "negativebinomial" and theta is None))
        try:
            batch_out = rs.fit_glm_batch_rs(
                y_names=y_names,
                x_names_per_imp=x_names_per_imp,
                weight_name=mf.w_f,
                data=shared_df,
                stratum_name=mf.s_f,
                psu_name=mf.p_f,
                fpc_name=mf.fpc_name,
                offset_names=offset_names,
                where_col=mf.dom_col,
                rep_weight_names=mf.rep_f if need_reps else None,
                family=fam_str,
                link=link_str,
                theta=theta,
                tol=tol,
                max_iter=max_iter,
                singleton_method=mf.prep.singleton_method,
                **mf.calib_kw,
            )
        except Exception as e:
            mapped = _as_model_error(e, caller=caller)
            if mapped is not None:
                raise mapped from e
            if isinstance(e, (RuntimeError, ModelError, rs.KernelValueError)):
                raise
            raise RuntimeError(f"Rust GLM engine failed: {e}") from e

        fits: list[GLMFit] = []
        for i, (chosen, rep_fits) in enumerate(batch_out):
            # Re-alias imputation i onto y / x / offset for dAIC, separation hints, and FitRows.
            aliases_eng = [shared_df.get_column(y_names[i]).alias(y)]
            for fn, imp_fn in zip(mf.feature_names, x_names_per_imp[i], strict=True):
                if imp_fn != fn:
                    aliases_eng.append(shared_df.get_column(imp_fn).alias(fn))
            if offset_names is not None and mf.off_f is not None and offset_names[i] != mf.off_f:
                aliases_eng.append(shared_df.get_column(offset_names[i]).alias(mf.off_f))
            eng_i = mf.eng_df.with_columns(aliases_eng)
            aliases_rows = [
                raw.get_column(r.y_imputed[i]).alias(r.y) for r in used if r.y in mf.df.columns
            ]
            rows_i = mf.df.with_columns(aliases_rows) if aliases_rows else mf.df
            level_i = rows_i.filter(dom_mask_series) if aliases_rows else mf.level_df
            with collecting_findings() as fit_found:
                built = self._finalize_fit(
                    y=y,
                    offset=offset,
                    where=where,
                    intercept=intercept,
                    family_name=family_name,
                    fam_str=fam_str,
                    link_str=link_str,
                    theta=theta,
                    tol=tol,
                    alpha=alpha,
                    caller=caller,
                    mf=mf,
                    chosen=chosen,
                    rep_fits_given=rep_fits,
                    run_engine=None,
                    x=x,
                    max_iter=max_iter,
                    eng_df_override=eng_i,
                    rows_df_override=rows_i,
                    level_df_override=level_i,
                )
            fits.append(built._add_findings(fit_found) if fit_found else built)
        return fits

    def _glm_reps_imputed(
        self,
        *,
        y: str,
        x: Sequence[Feature] | None,
        offset: str | None,
        where: WhereArg,
        mf: _ModelFrame,
        fam_str: str,
        link_str: str,
        theta: float | None,
        tol: float,
        max_iter: int,
        caller: str,
    ) -> list[Any] | None:
        """Fused Rust replicate reimputation + IRLS refit when only continuous columns are imputed."""
        if (
            mf.refits is None
            or not isinstance(self._replicates, Replicates)
            or not hasattr(rs, "fit_glm_reps_imputed_rs")
        ):
            return None
        raw = self._sample._data
        if mf.df.height != raw.height:
            return None

        replicates = self._replicates
        reimp = replicates._reimputation
        by_name = {imp.record.y: imp for imp in reimp.imputers}
        imp_names = set(by_name)
        if any(set(imp.record._inputs) & imp_names for imp in reimp.imputers):
            return None
        if set(extract_where_cols(where)) & imp_names:
            return None

        cat_cols = {var for var, info in mf.term_info.items() if info.get("type") == "categorical"}
        cross_cols = {
            c
            for feat in (x or ())
            if isinstance(feat, Cross)
            for c in self._collect_feature_cols([feat], caller=caller)
        }
        if (cat_cols | cross_cols) & imp_names:
            return None

        feature_names = mf.feature_names
        allowed = {y, *feature_names} | ({offset} if offset else set())
        if not (imp_names <= allowed):
            return None

        n_rows = raw.height
        x_cols = self._collect_feature_cols(list(x) if x else [], caller=caller)
        non_imp_cols = [
            c
            for c in dict.fromkeys([y, *x_cols, *([offset] if offset else [])])
            if c not in imp_names
        ]
        valid_exprs: list[pl.Expr] = [mf.refits.known]
        for c in non_imp_cols:
            e = pl.col(c).is_not_null()
            if raw.schema[c] in (pl.Float32, pl.Float64):
                e = e & pl.col(c).is_finite()
            valid_exprs.append(e)
        base_valid = (
            raw.select(pl.all_horizontal(*valid_exprs).fill_null(False))
            .to_series()
            .to_numpy()
            .astype(bool, copy=False)
        )

        domain_mask = (
            raw.select(
                self._sample.estimation._compile_where_expr(where)
                .fill_null(False)
                .cast(pl.Boolean)
            )
            .to_series()
            .to_numpy()
            .astype(bool, copy=False)
            if where is not None
            else None
        )

        y_base = (
            raw.get_column(y)
            .cast(pl.Float64)
            .fill_null(float("nan"))
            .to_numpy()
            .astype(np.float64, copy=False)
        )
        x_base = np.ascontiguousarray(mf.eng_df.select(feature_names).to_numpy(), dtype=np.float64)
        x_imputers = []
        for j, fname in enumerate(feature_names):
            if fname in by_name:
                x_base[:, j] = (
                    raw.get_column(fname)
                    .cast(pl.Float64)
                    .fill_null(float("nan"))
                    .to_numpy()
                    .astype(np.float64, copy=False)
                )
                imp = by_name[fname]
                x_imputers.append((j, imp._kernel, imp._scope.astype(np.int64, copy=False)))
        offset_base = (
            raw.get_column(offset)
            .cast(pl.Float64)
            .fill_null(float("nan"))
            .to_numpy()
            .astype(np.float64, copy=False)
            if offset is not None
            else np.zeros(n_rows, dtype=np.float64)
        )

        rep_w = np.ascontiguousarray(
            reimp._data.select(replicates._columns).cast(pl.Float64).to_numpy().T, dtype=np.float64
        )
        y_imp = by_name.get(y)
        off_imp = by_name.get(offset) if offset is not None else None
        fits, lost_y, lost_x, lost_off = rs.fit_glm_reps_imputed_rs(
            y_base=y_base,
            y_name=y,
            x_base=x_base,
            x_names=feature_names,
            offset_base=offset_base,
            base_valid=base_valid,
            rep_weights=rep_w,
            redraw=bool(replicates.rep._redraws),
            domain_mask=domain_mask,
            y_kernel=y_imp._kernel if y_imp is not None else None,
            y_scope=y_imp._scope.astype(np.int64, copy=False) if y_imp is not None else None,
            x_imputers=x_imputers,
            offset_kernel=off_imp._kernel if off_imp is not None else None,
            offset_scope=off_imp._scope.astype(np.int64, copy=False)
            if off_imp is not None
            else None,
            family=fam_str,
            link=link_str,
            theta=theta,
            tol=tol,
            max_iter=max_iter,
        )

        replicates._lost = {}
        if y_imp is not None and (c := sum(lost_y)):
            replicates._lost[y] = c
        for (j, _, _), flags in zip(x_imputers, lost_x, strict=True):
            if c := sum(flags):
                replicates._lost[feature_names[j]] = c
        if off_imp is not None and offset is not None and (c := sum(lost_off)):
            replicates._lost[offset] = c
        return fits

    def _model_frame(
        self,
        y: str,
        *,
        caller: str,
        x: Sequence[Feature] | None,
        intercept: bool,
        offset: str | None,
        where: WhereArg,
        method: Literal["taylor", "replication"],
        drop_nulls: bool,
        y_numeric: bool = True,
    ) -> _ModelFrame:
        """The design matrix and design columns a fit hands the kernel, for every outcome method."""
        # Collect x column names for prepare_data extra_cols
        feature_specs = list(x) if x else []
        x_cols = self._collect_feature_cols(feature_specs, caller=caller)
        if y in x_cols:
            raise ModelError.ValueError(
                title="Outcome among the predictors",
                detail=f"{y!r} is the outcome and also a term of x; a column cannot predict itself.",
                code=Code.DUPLICATE_TERM,
                where=caller,
                param="x",
                got=y,
                hint=f"Remove {y!r} from x.",
            )

        # The offset column must survive prepare_data's projection too. It is
        # data, not a feature: no coefficient is fitted for it, so it stays out
        # of feature_names and out of the design matrix.
        offset_cols: list[str] = []
        if offset is not None:
            if not isinstance(offset, str):
                raise ModelError.invalid_type(
                    where=caller, param="offset", got=offset, expected="a column name"
                )
            if offset not in self._sample.data.columns:
                raise ModelError.ValueError(
                    title="Column(s) not found",
                    detail=f"offset column {offset!r} not found in the data.",
                    code=Code.MISSING_COLUMNS,
                    where=caller,
                    param="offset",
                    got=[offset],
                )
            offset_cols = [offset]

        # The FPC population column must survive prepare_data's projection.
        design0 = self._sample._design
        _rep = resolve_variance_method(self._sample, method, where=caller)
        rep_cols: list[str] = list(_rep.columns) if _rep is not None else []
        if not rep_cols:
            require_singleton_rule(
                self._sample,
                where=caller,
                use_replicates="Pass method='replication' to use the replicates.",
            )
        pop_size = design0.pop_size
        pop_cols: list[str] = []
        if pop_size is not None:
            _pop_col = pop_size if isinstance(pop_size, str) else pop_size.psu
            if isinstance(_pop_col, str):
                pop_cols = [_pop_col]

        rows = functools.partial(
            _prepared_rows, y=y, x_cols=x_cols, where=where, y_numeric=y_numeric, caller=caller
        )
        prep, df, dom_col = rows(
            self._sample, other_cols=pop_cols + offset_cols, drop_nulls=drop_nulls
        )
        w_col = prep.weight_col
        s_col = prep.strata_col
        p_col = prep.psu_col

        # Drop rows with INVALID weights (null / non-finite / negative) —
        # unconditionally: prepare_data always provides a weight column,
        # synthesizing ones for unweighted designs. Zero-weight rows are
        # KEPT: prepare_data zero-weights missing-value rows so they
        # preserve the design structure while contributing nothing.
        _valid_w = pl.col(w_col).is_not_null() & pl.col(w_col).is_finite() & (pl.col(w_col) >= 0)
        _n_before = df.height
        df = df.filter(_valid_w)
        if df.height < _n_before:
            self._sample.warn(
                ModelWarning(
                    code=Code.GLM_ROWS_DROPPED,
                    title="Rows with invalid weights dropped",
                    detail=(
                        f"{_n_before - df.height} row(s) dropped: weight column {design0.wgt!r} is "
                        "null, non-finite or negative there."
                    ),
                    where=caller,
                    param=design0.wgt,
                    got=_n_before - df.height,
                )
            )

        # In-domain rows: where == true (when set) and positive weight.
        # Cat level enumeration, reference validation, and response
        # validation all use exactly the rows the fit will use.
        _in_dom_expr = pl.col(w_col) > 0
        if dom_col is not None:
            _in_dom_expr = _in_dom_expr & pl.col(dom_col)
        level_df = df.filter(_in_dom_expr)

        if level_df.height == 0:
            raise ModelError.ValueError(
                title="No observations to fit",
                detail=(
                    "No row has a positive weight"
                    + (" inside the where clause" if where is not None else "")
                    + ". Nothing was fitted."
                ),
                code=Code.GLM_NO_OBSERVATIONS,
                where=caller,
                hint=(
                    "Check the where clause and the weight column; rows with a missing "
                    "predictor are kept with weight zero and do not count here."
                ),
            )

        # ── Build feature matrix ──────────────────────────────────────────
        feature_exprs: list[pl.Expr] = []
        feature_names: list[str] = []
        term_info: dict = {}
        term_labels: dict[str, str] = {}  # engineered name -> printed name

        if intercept:
            feature_exprs.append(pl.lit(1.0).alias("_intercept_"))
            feature_names.append("_intercept_")

        def _resolve_feature(feat: Feature) -> tuple[list[pl.Expr], list[str]]:
            if isinstance(feat, str):
                dtype = df.schema[feat]
                if not (dtype.is_numeric() or dtype in (pl.Boolean, pl.Null)):
                    raise DataError.TypeError(
                        title="Column is not numeric",
                        detail=f"'{feat}' is {dtype}; a predictor without Cat() must be numeric.",
                        code=Code.COLUMN_NOT_NUMERIC,
                        where=caller,
                        param="x",
                        got=str(dtype),
                        hint=f"Wrap a categorical predictor in svy.Cat({feat!r}).",
                    )
                term_info[feat] = {"type": "continuous"}
                return [pl.col(feat).cast(pl.Float64)], [feat]

            elif isinstance(feat, (Cat, Ord)):
                # Levels enumerated over the rows the fit will use (in-domain
                # under where=), so out-of-domain-only levels cannot create
                # phantom all-zero dummies that inflate df and zero the Wald F.
                levels = (
                    level_df.select(pl.col(feat.name).drop_nulls().unique().sort())
                    .to_series()
                    .to_list()
                )
                if isinstance(feat, Ord):
                    levels = feat._order(levels, where=caller)

                if len(levels) < 2:
                    self._sample.warn(
                        ModelWarning(
                            code=Code.GLM_TERM_DROPPED,
                            title="Categorical term dropped",
                            detail=(
                                f"Categorical {feat.name!r} has fewer than 2 levels among the "
                                "rows being fitted and was dropped from the model."
                            ),
                            where=caller,
                            param=feat.name,
                            var=feat.name,
                        )
                    )
                    return [], []

                value_labels = self._sample.meta._resolve(feat.name)
                ref = (
                    _ref_from_label(feat, levels, value_labels, caller=caller)
                    if isinstance(feat, Cat)
                    else None
                )
                if ref is not None and ref not in levels:
                    raise ModelError.ValueError(
                        title="Reference level not found",
                        detail=(
                            f"Cat({feat.name!r}, ref={feat.ref!r}): the reference "
                            f"level is not among the observed levels {levels!r}. "
                            "A silently substituted reference would change the "
                            "meaning of every coefficient."
                        ),
                        code=Code.CAT_REF_NOT_FOUND,
                        where=caller,
                        param=feat.name,
                        got=feat.ref,
                        expected=levels,
                        hint="Check the level's value and dtype (e.g. 1 vs '1'), "
                        "or pass one of the column's value labels.",
                    )
                ref_val = ref if ref is not None else levels[0]
                levels = [ref_val] + [v for v in levels if v != ref_val]

                # `dummies` pairs each engineered column with the level value
                # in its native dtype, so prediction rebuilds the column with
                # the same expression the fit used instead of parsing the
                # level back out of the column name as a string.
                dummies = [(f"{feat.name}_{level}", level) for level in levels[1:]]
                term_info[feat.name] = {
                    "type": "categorical",
                    "levels": levels,
                    "ref": ref_val,
                    "dummies": dummies,
                }
                if value_labels.has_value_labels:
                    level_text = _level_labels(levels, value_labels)
                    term_info[feat.name]["labels"] = level_text
                    for name, level in dummies:
                        term_labels[name] = f"{feat.name}_{level_text[level]}"

                exprs, names = [], []
                for name, level in dummies:
                    exprs.append(_dummy_expr(feat.name, level).alias(name))
                    names.append(name)
                return exprs, names

            elif isinstance(feat, Cross):
                left_exprs, left_names = _resolve_feature(feat.left)
                right_exprs, right_names = _resolve_feature(feat.right)

                if not left_exprs or not right_exprs:
                    return [], []

                exprs, names = [], []
                for le, ln in zip(left_exprs, left_names):
                    for re, rn in zip(right_exprs, right_names):
                        name = f"{ln}:{rn}"
                        exprs.append((le * re).alias(name))
                        names.append(name)
                        if ln in term_labels or rn in term_labels:
                            term_labels[name] = (
                                f"{term_labels.get(ln, ln)}:{term_labels.get(rn, rn)}"
                            )
                return exprs, names

            else:
                raise ModelError.invalid_type(
                    where=caller,
                    param="x",
                    got=feat,
                    expected="column names, svy.Cat or svy.Cross terms",
                )

        for feat in feature_specs:
            exprs, names = _resolve_feature(feat)
            feature_exprs.extend(exprs)
            feature_names.extend(names)

        # A duplicate engineered name would fail in the select below as a
        # polars "duplicate output name", which says nothing about the model.
        _dupes = sorted({nm for nm in feature_names if feature_names.count(nm) > 1})
        if _dupes:
            raise ModelError.ValueError(
                title="Duplicate model term",
                detail=(
                    f"The terms {_dupes!r} are each engineered twice. A repeated "
                    "predictor, or a Cat level whose dummy name collides with "
                    "another column, makes the design matrix singular."
                ),
                code=Code.DUPLICATE_TERM,
                where=caller,
                got=_dupes,
                hint="List each predictor once.",
            )

        # ── FPC (single-stage) ───────────────────────────────────────────
        # Per-stratum (1 - f_h) factors matching R svyglm on a design with
        # fpc=. Only the PSU-level factor applies (the sandwich meat is
        # first-stage); PopSize SSU information is ignored here.
        fpc_name: str | None = None
        if pop_cols and pop_cols[0] in df.columns:
            from svy.estimation._fpc import build_fpc_psu_column

            df, fpc_name = build_fpc_psu_column(df, pop_cols[0], s_col, p_col, "__svy_fpc_psu__")

        # The weight-adjustment record, if one still describes this data. Only
        # the main-weight fit is swept: replicate columns were re-adjusted one by
        # one when they were built, which is replication's own way of crediting
        # the calibration.
        calib_kw = calib_kwargs(self._sample, df)
        calib_cols = [
            c
            for c in (
                calib_kw.get("calib_prev_wgt"),
                calib_kw.get("calib_new_wgt"),
                *(calib_kw.get("calib_cells") or ()),
                *(calib_kw.get("calib_aux") or ()),
            )
            if c
        ]

        # Design roles get their own names in the frame: a covariate may be the
        # weight, stratum, PSU, offset or a replicate column itself.
        w_f = "__svy_glm_wgt__"
        s_f = "__svy_glm_stratum__" if s_col and s_col in df.columns else None
        p_f = "__svy_glm_psu__" if p_col and p_col in df.columns else None
        off_f = "__svy_glm_offset__" if offset and offset in df.columns else None
        rep_f = [f"__svy_glm_rep{i}__" for i in range(len(rep_cols))]

        model = [pl.col(y).cast(pl.Float64) if y_numeric else pl.col(y), *feature_exprs]
        if offset and off_f:
            model.append(pl.col(offset).cast(pl.Float64).alias(off_f))
        final_selects = [*model, pl.col(w_col).cast(pl.Float64).alias(w_f)]
        if s_col and s_f:
            final_selects.append(pl.col(s_col).alias(s_f))
        if p_col and p_f:
            final_selects.append(pl.col(p_col).alias(p_f))
        if dom_col and dom_col in df.columns:
            final_selects.append(pl.col(dom_col))
        if fpc_name and fpc_name in df.columns:
            final_selects.append(pl.col(fpc_name))
        for rc, rf in zip(prep.rep_weight_cols, rep_f):
            final_selects.append(pl.col(rc).cast(pl.Float64).alias(rf))
        _already = {y, dom_col, fpc_name}
        _already.update(feature_names)
        for cc in calib_cols:
            if cc in df.columns and cc not in _already:
                _already.add(cc)
                final_selects.append(pl.col(cc))

        try:
            eng_df: pl.DataFrame = df.select(final_selects)
        except Exception as e:
            raise ValueError(f"Failed to prepare data: {e}")

        findings = (
            []
            if rep_cols
            else domain_singleton_findings(
                self._sample,
                df,
                strata_col=s_col,
                psu_col=p_col,
                mask=pl.col(dom_col) if dom_col else None,
                where=caller,
            )
        )

        # Zero-weight rows (kept for design structure) may carry nulls in
        # engineered features (e.g. Cat dummies of a null value); the Rust
        # engine requires dense y/X and these rows contribute nothing.
        _dense_cols = ([y] if y_numeric else []) + [c for c in feature_names if c != "_intercept_"]
        fills = [pl.col(c).fill_null(0.0) for c in _dense_cols]
        eng_df = eng_df.with_columns(fills)

        refits = None
        if self._replicates is not None:
            levels = [
                pl.col(var).is_in(info["levels"])
                for var, info in term_info.items()
                if info["type"] == "categorical"
            ]
            refits = Refits(
                runs=self._replicates,
                # A replicate can bring into the domain a row left out for a missing value.
                rows=functools.partial(rows, other_cols=offset_cols, drop_nulls=True),
                steps=(model, fills),
                known=pl.all_horizontal(pl.lit(True), *levels),
                w_f=w_f,
                dom_col=dom_col,
            )

        return _ModelFrame(
            prep=prep,
            df=df,
            eng_df=eng_df,
            eng_steps=(final_selects, fills),
            level_df=level_df,
            dom_col=dom_col,
            w_col=w_col,
            w_f=w_f,
            s_f=s_f,
            p_f=p_f,
            off_f=off_f,
            rep_cols=rep_cols,
            rep_f=rep_f,
            rep=_rep,
            fpc_name=fpc_name,
            calib_kw=calib_kw,
            findings=findings,
            feature_names=feature_names,
            term_info=term_info,
            term_labels=term_labels,
            refits=refits,
        )

    def _replicate_cov(
        self,
        rep_cols: list[str],
        rep_fits: Sequence[tuple[Any, Any, str | None]],
        params: np.ndarray,
        *,
        caller: str,
        model: str,
    ) -> tuple[np.ndarray, float, dict[int, int]]:
        """
        The replicate covariance of ``params`` from the refits' (params,
        separation, error), the replicate df, and per parameter the number of
        refits that do not identify it.
        """
        cov, rep_separated = _replicate_spread(
            self._sample._design.rep_wgts, rep_cols, rep_fits, params, caller=caller, model=model
        )
        # Replication df is the recorded df, else n_reps - 1 (as in
        # estimation), never the Taylor PSU/strata count.
        _, rep_df, _ = replicate_params(self._sample, where=caller)
        return cov, rep_df, rep_separated

    def _warn_separation(
        self,
        *,
        caller: str,
        y: str,
        extremes: Sequence[tuple[str, Any]],
        level_df: pl.DataFrame,
        term_info: dict[str, Any],
        feature_names: list[str],
        term_labels: dict[str, str],
        not_identified: list[int],
        combos: list[tuple[dict[int, float], float]],
        rep_separated: dict[int, int],
        n_reps: int,
        boundary_rows: int,
        n: int,
        also_nan: str,
        model: Literal["glm", "ordinal", "multinomial"] = "glm",
        intercepts: Sequence[str] = ("_intercept_",),
        terms_of: Sequence[str] | None = None,
        level_names: Sequence[str] = (),
    ) -> None:
        """
        Record the separation finding, naming the terms and levels.

        ``extremes`` are the (text, value) of ``y`` a categorical level can be
        stuck at, or for a multinomial fit every level of ``y``; ``also_nan``
        says which model statistics are NaN too. ``terms_of`` names the column
        behind each coefficient when ``feature_names`` does not. ``level_names``
        are an ordinal outcome's levels, by code.
        """
        terms_of = feature_names if terms_of is None else terms_of

        # The text names terms as the coefficient table prints them; `got` keeps codes.
        def _shown(j: int) -> str:
            return term_labels.get(feature_names[j], feature_names[j])

        def _listed(idx: Sequence[int]) -> str:
            return ", ".join(repr(_shown(j)) for j in idx)

        unidentified = sorted(set(not_identified) | set(rep_separated))
        rep_only = [j for j in sorted(rep_separated) if j not in set(not_identified)]

        # A multinomial or ordinal boundary row is one where the fit rules out levels the row
        # does not have, not one it predicts perfectly.
        separated = {
            "multinomial": f"The fit rules out a level of {y!r} on {boundary_rows} of {n} rows "
            "that do not have it (its probability there goes to 0: quasi-complete separation)",
            "ordinal": f"The fit rules out every level of {y!r} above or below the observed one "
            f"on {boundary_rows} of {n} rows (their probability there goes to 0: quasi-complete "
            "separation)",
            "glm": f"{y!r} is predicted perfectly on {boundary_rows} of {n} rows (quasi-complete "
            "separation)",
        }[model]
        parts = []
        if not_identified:
            parts.append(
                f"{separated}, so the estimates of "
                f"{_listed(not_identified)} have no finite value: they drift toward "
                "+/-infinity and the values shown are where the iterations stopped."
            )
        if rep_only:
            counts = ", ".join(f"{_shown(j)!r} in {rep_separated[j]}" for j in rep_only)
            what = {
                "multinomial": f"a level of {y!r} is ruled out on rows that do not have it",
                "ordinal": f"every level of {y!r} above or below the observed one is ruled out "
                "on some rows",
                "glm": f"{y!r} is predicted perfectly",
            }[model]
            parts.append(
                f"In some replicate refits {what} (quasi-complete separation): {counts} of "
                f"{n_reps}. Those refits stopped at arbitrary values, so the spread of the "
                "refits measures nothing for these coefficients."
            )
        parts.append(
            "Their standard errors, tests and intervals are NaN"
            + (f", {also_nan}" if also_nan else "")
            + "; the other coefficients are identified."
        )
        for coef, value in combos:
            expr = " ".join(
                ("+ " if v > 0 else "- ") + _shown(j) for j, v in sorted(coef.items())
            ).removeprefix("+ ")
            parts.append(f"The combination {expr} is identified: {value:.6g}.")

        # The terms behind the columns, and for a categorical, the levels on
        # which the response never varies.
        dummy_owner = {
            name: var
            for var, info in term_info.items()
            if info.get("type") == "categorical"
            for name, _ in info["dummies"]
        }
        terms: list[str] = []
        for j in unidentified:
            name = terms_of[j]
            if name in intercepts:
                continue
            term = dummy_owner.get(name, name)
            if term not in terms:
                terms.append(term)

        def _in(var: str, levels: list[Any]) -> str:
            return f"{var} == {levels[0]!r}" if len(levels) == 1 else f"{var} in {levels!r}"

        hints = []
        for term in terms:
            info = term_info.get(term)
            if info is None or info.get("type") != "categorical":
                continue
            if model == "multinomial":
                seen = level_df.group_by(term).agg(pl.col(y).unique()).drop_nulls(term).sort(term)
                absent = [
                    (text, [lv for lv, ys in seen.iter_rows() if v not in ys])
                    for text, v in extremes
                ]
                said = [f"never {text} in rows with {_in(term, lv)}" for text, lv in absent if lv]
                if said:
                    hints.append(
                        f"{y!r} is {' and '.join(said)}. Collapse those levels of {term!r} "
                        "or drop it from x."
                    )
                continue
            by_level = (
                level_df.group_by(term)
                .agg(pl.col(y).min().alias("lo"), pl.col(y).max().alias("hi"))
                .drop_nulls(term)
                .sort(term)
            )
            stuck = [
                (text, by_level.filter((pl.col("lo") == v) & (pl.col("hi") == v))[term].to_list())
                for text, v in extremes
            ]
            said = [f"{v} in every row with {_in(term, lv)}" for v, lv in stuck if lv]
            if not said and model == "ordinal":
                # The reference level mirrors the others, so only levels with a coefficient.
                drifting = {terms_of[j] for j in unidentified}
                of_dummy = [lv for name, lv in info["dummies"] if name in drifting]
                said = _confined(
                    level_df, y, term, by_level.filter(pl.col(term).is_in(of_dummy)), level_names
                )
            if said:
                hints.append(
                    f"{y!r} is {' and '.join(said)}. Collapse those levels of {term!r} "
                    "or drop it from x."
                )
        if not hints:
            named = ", ".join(repr(t) for t in terms) or "the model's terms"
            where = "stays on one side of a cut point" if model == "ordinal" else "is constant"
            hints.append(
                f"Find the rows on which {y!r} {where} given {named}, then drop or "
                "recode the term that singles them out."
            )

        got: dict[str, Any] = {
            "not_identified": [feature_names[j] for j in unidentified],
            "boundary_rows": boundary_rows,
        }
        if rep_separated:
            got["replicate_refits"] = {feature_names[j]: c for j, c in rep_separated.items()}
        self._sample.warn(
            ModelWarning(
                code=(
                    Code.MULTINOMIAL_SEPARATION
                    if model == "multinomial"
                    else Code.ORDINAL_SEPARATION
                    if model == "ordinal"
                    else Code.GLM_SEPARATION
                ),
                title="Outcome separated: some coefficients are not identified",
                detail=" ".join(parts),
                where=caller,
                param="x",
                var=terms[0] if terms else None,
                got=got,
                hint=" ".join(hints),
            )
        )

    def _collect_feature_cols(self, feature_specs: list[Feature], *, caller: str) -> list[str]:
        """Recursively collect raw column names from feature specs."""
        cols: list[str] = []
        for feat in feature_specs:
            if isinstance(feat, str):
                cols.append(feat)
            elif isinstance(feat, (Cat, Ord)):
                cols.append(feat.name)
            elif isinstance(feat, Cross):
                cols.extend(self._collect_feature_cols([feat.left, feat.right], caller=caller))
            else:
                raise ModelError.invalid_type(
                    where=caller,
                    param="x",
                    got=feat,
                    expected="column names, svy.Cat or svy.Cross terms",
                )
        return cols

    # =========================================================================
    # Helpers
    # =========================================================================

    def _validate_response(self, y_data: pl.Series, family: str, *, caller: str) -> None:
        """Validate response variable for family."""
        if family == "binomial":
            unique = set(y_data.unique().to_list())
            if not unique <= {0, 1, 0.0, 1.0}:
                raise ModelError.domain_violation(
                    where=caller,
                    family=family,
                    violation="Non-binary target",
                    hint="Must be 0/1",
                )
        elif family in ("gamma", "inversegaussian") and y_data.min() <= 0:  # type: ignore[operator]
            raise ModelError.domain_violation(
                where=caller, family=family, violation="Non-positive values"
            )
        elif family in ("poisson", "negativebinomial") and y_data.min() < 0:  # type: ignore[operator]
            raise ModelError.domain_violation(
                where=caller, family=family, violation="Negative values"
            )

    @staticmethod
    def _effective_parameters(
        naive_cov: np.ndarray, cov: np.ndarray, intercept: bool
    ) -> float | None:
        """
        Rao-Scott effective parameters: tr of the generalized design-effect
        matrix solve(V0, V) over the non-intercept coefficients — R survey's
        eff.p in extractAIC.svyglm (Lumley & Scott 2015).
        """
        k = naive_cov.shape[0]
        idx = slice(1, k) if (intercept and k > 1) else slice(0, k)
        v0 = naive_cov[idx, idx]
        v = cov[idx, idx]
        if v0.size == 0:
            return None
        try:
            lam = np.linalg.eigvals(np.linalg.solve(v0, v))
            return float(np.sum(np.real(lam)))
        except np.linalg.LinAlgError:
            return None

    @staticmethod
    def _gaussian_daic(
        *,
        eng_df: pl.DataFrame,
        y: str,
        feature_names: list[str],
        params: np.ndarray,
        w_all: np.ndarray,
        in_dom_mask: np.ndarray,
        naive_cov: np.ndarray,
        cov: np.ndarray,
        intercept: bool,
        offset_col: str | None = None,
    ) -> float | None:
        """
        Design-adjusted AIC for gaussian/identity models — mirrors R
        survey's extractAIC_svylm (Lumley & Scott 2015): profile Gaussian
        -2loglik at (beta_hat, sigma2_hat) plus 2*eff.p, where eff.p adds a
        sigma^2 design-effect term to the trace of solve(V0*sigma2, V).
        """
        w_norm = np.zeros_like(w_all)
        sum_in = float(w_all[in_dom_mask].sum())
        n_in = int(in_dom_mask.sum())
        if sum_in <= 0 or n_in == 0:
            return None
        w_norm[in_dom_mask] = w_all[in_dom_mask] * (n_in / sum_in)
        n_hat = float(w_norm.sum())  # == n_in by construction

        x_mat = eng_df.select(feature_names).to_numpy()
        y_arr = eng_df.get_column(y).to_numpy().astype(float)
        off = (
            eng_df.get_column(offset_col).to_numpy().astype(float)
            if offset_col is not None
            else 0.0
        )
        r2_arr = (y_arr - (x_mat @ params + off)) ** 2
        sigma2 = float((w_norm * r2_arr).sum() / n_hat)
        if sigma2 <= 0:
            return None
        minus2ll = n_hat * math.log(sigma2) + n_hat + n_hat * math.log(2.0 * math.pi)

        k = naive_cov.shape[0]
        idx = slice(1, k) if (intercept and k > 1) else slice(0, k)
        v0s = naive_cov[idx, idx] * sigma2
        v = cov[idx, idx]
        if v0s.size == 0:
            return None
        try:
            tr_mu = float(np.trace(np.linalg.solve(v0s, v)))
        except np.linalg.LinAlgError:
            return None
        # sigma^2 design effect: I_sigma2 / H_sigma2
        i_s2 = n_hat / (2.0 * sigma2**2)
        u = -1.0 / (2.0 * sigma2) + r2_arr / (2.0 * sigma2**2)
        h_s2 = float((w_norm * u**2).sum())
        if h_s2 <= 0:
            return None
        eff_p = tr_mu + i_s2 / h_s2
        return minus2ll + 2.0 * eff_p

    def _compute_design_df(
        self, df: pl.DataFrame, s_col: str | None, p_col: str | None, n: int
    ) -> int:
        """Design degrees of freedom, R's ``degf``; zero or less when the design has none."""
        if p_col and s_col:
            psu_per_stratum = df.group_by(s_col).agg(pl.col(p_col).n_unique())
            total_psu = psu_per_stratum[p_col].sum()
            n_strata = psu_per_stratum.height  # already one row per stratum
            return int(total_psu - n_strata)
        elif p_col:
            return df.get_column(p_col).n_unique() - 1
        elif s_col:
            return n - df.get_column(s_col).n_unique()
        else:
            return n - 1

    def _build_stats(
        self,
        n: int,
        k: int,
        scale: float,
        dev: float,
        null_dev: float,
        iters: int,
        df_design: int | float,
        intercept: bool,
        params: np.ndarray | None = None,
        cov_mat: np.ndarray | None = None,
        aic: float | None = None,
    ) -> GLMStats:
        """Build model statistics including the adjusted Wald F-test.

        AIC is the design-adjusted dAIC computed by the caller (R survey's
        AIC.svyglm convention, Lumley & Scott 2015). BIC is None: R survey
        provides no plain BIC for svyglm (its dBIC requires an explicit
        maximal model).
        """

        bic = None

        r2 = 1.0 - dev / null_dev if null_dev > 1e-12 else None
        r2_adj = None
        if r2 is not None:
            p = k - (1 if intercept else 0)
            if n > p + 1:
                r2_adj = 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)

        wald, wald_adj = _wald_tests(np.empty(0), np.empty((0, 0)), df_design)
        if params is not None and cov_mat is not None:
            # Exclude intercept (first element) if present
            if intercept and k > 1:
                wald, wald_adj = _wald_tests(params[1:], cov_mat[1:, 1:], df_design)
            else:
                wald, wald_adj = _wald_tests(params, cov_mat, df_design)

        return GLMStats(
            n=n,
            wald=wald,
            wald_adj=wald_adj,
            scale=scale,
            deviance=dev,
            aic=aic,
            bic=bic,
            r_squared=r2,
            r_squared_adj=r2_adj,
            iterations=iters,
        )
