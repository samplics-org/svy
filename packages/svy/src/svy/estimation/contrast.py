# src/svy/estimation/contrast.py
"""Post-estimation contrasts.

One core: given named estimates with their covariance matrix, a contrast
``f(θ)`` yields ``f(θ̂)`` with variance ``gᵀ V g`` (``g`` the gradient at
``θ̂``) and t-based inference on the design degrees of freedom. A linear
contrast is the special case ``g = L``, giving ``L θ̂`` and ``L V Lᵀ``
exactly; a nonlinear one (ratio, percent change, log-ratio) is the delta
method. Both result families expose it — ``Estimate.contrast()`` over
domain/level estimates and ``GLMFit.contrast()`` over model coefficients —
mirroring R's ``svycontrast``, which operates on any (coef, vcov) pair
without touching the design again.
"""

from __future__ import annotations

import logging

from dataclasses import dataclass
from numbers import Real
from typing import Any, Iterable, Mapping, Sequence

import msgspec
import numpy as np
import polars as pl

from svy.errors import Code, EstimationError
from svy.errors._api import guided_getattr
from svy.estimation.estimate import with_settings
from svy.imputation._rubin import Pooled, pooled_df
from svy.ui.printing import (
    make_panel,
    render_plain_table,
    render_rich_to_str,
    resolve_width,
)


log = logging.getLogger(__name__)


# =============================================================================
# Contrast expressions
# =============================================================================


class ContrastExpr:
    """A symbolic function of estimands.

    Built from :func:`estd` references with ``+``, ``-``, ``*`` and ``/``
    (between expressions or with numbers) and the :meth:`log` / :meth:`exp`
    methods. Trees holding only sums and scalings are linear and take the
    exact ``L V Lᵀ`` path; anything else is estimated by the delta method
    from the analytic gradient. The tree is owned by svy (not delegated to
    any engine), so further operators can be added without changing this
    API.
    """

    __slots__ = ()

    @staticmethod
    def _wrap(other: Any, what: str) -> "ContrastExpr":
        if isinstance(other, ContrastExpr):
            return other
        if isinstance(other, Real) and not isinstance(other, bool):
            return _Const(float(other))
        raise EstimationError.TypeError(
            title="Invalid contrast operand",
            detail=f"cannot {what} a contrast expression and {type(other).__name__}",
            code=Code.CONTRAST_OPERAND_INVALID,
            where="svy.estd",
            got=type(other).__name__,
            expected="estd(...) or a number",
        )

    def __add__(self, other: Any) -> "ContrastExpr":
        return _Add(self, self._wrap(other, "add"))

    def __radd__(self, other: Any) -> "ContrastExpr":
        return _Add(self._wrap(other, "add"), self)

    def __sub__(self, other: Any) -> "ContrastExpr":
        return _Add(self, _Scale(-1.0, self._wrap(other, "subtract")))

    def __rsub__(self, other: Any) -> "ContrastExpr":
        return _Add(self._wrap(other, "subtract"), _Scale(-1.0, self))

    def __neg__(self) -> "ContrastExpr":
        return _Scale(-1.0, self)

    def __pos__(self) -> "ContrastExpr":
        return self

    def __mul__(self, other: Any) -> "ContrastExpr":
        if isinstance(other, Real) and not isinstance(other, bool):
            return _Scale(float(other), self)
        return _Mul(self, self._wrap(other, "multiply"))

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> "ContrastExpr":
        if isinstance(other, Real) and not isinstance(other, bool):
            return _Scale(1.0 / float(other), self)
        return _Div(self, self._wrap(other, "divide"))

    def __rtruediv__(self, other: Any) -> "ContrastExpr":
        return _Div(self._wrap(other, "divide"), self)

    def log(self) -> "ContrastExpr":
        """Natural log of the expression (a log-ratio is ``a.log() - b.log()``)."""
        return _Log(self)

    def exp(self) -> "ContrastExpr":
        return _Exp(self)

    def is_linear(self) -> bool:
        """True when the tree holds only references, sums and scalings."""
        return _is_linear(self)

    def coefs(self) -> dict[Any, float]:
        """Compile a linear tree to the sparse ``{key: coefficient}`` form."""
        if not self.is_linear():
            raise EstimationError.ValueError(
                title="Not a linear contrast",
                detail=f"{self!r} is nonlinear and has no coefficient form.",
                code=Code.CONTRAST_NONLINEAR,
                where="contrast",
            )
        out: dict[Any, float] = {}
        _accumulate(self, 1.0, out)
        return out

    def keys(self) -> list[Any]:
        """The estimand keys the expression references, in first-seen order."""
        out: list[Any] = []
        _collect_keys(self, out)
        return list(dict.fromkeys(out))


@dataclass(frozen=True, slots=True)
class EstRef(ContrastExpr):
    """A reference to one estimand of a result, by key."""

    key: Any

    def __repr__(self) -> str:
        if isinstance(self.key, tuple):
            return f"estd{self.key!r}"
        return f"estd({self.key!r})"


@dataclass(frozen=True, slots=True)
class _Const(ContrastExpr):
    value: float

    def __repr__(self) -> str:
        return f"{self.value:g}"


@dataclass(frozen=True, slots=True)
class _Add(ContrastExpr):
    left: ContrastExpr
    right: ContrastExpr

    def __repr__(self) -> str:
        return f"({self.left!r} + {self.right!r})"


@dataclass(frozen=True, slots=True)
class _Scale(ContrastExpr):
    coef: float
    node: ContrastExpr

    def __repr__(self) -> str:
        return f"({self.coef:g} * {self.node!r})"


@dataclass(frozen=True, slots=True)
class _Mul(ContrastExpr):
    left: ContrastExpr
    right: ContrastExpr

    def __repr__(self) -> str:
        return f"({self.left!r} * {self.right!r})"


@dataclass(frozen=True, slots=True)
class _Div(ContrastExpr):
    left: ContrastExpr
    right: ContrastExpr

    def __repr__(self) -> str:
        return f"({self.left!r} / {self.right!r})"


@dataclass(frozen=True, slots=True)
class _Log(ContrastExpr):
    node: ContrastExpr

    def __repr__(self) -> str:
        return f"log({self.node!r})"


@dataclass(frozen=True, slots=True)
class _Exp(ContrastExpr):
    node: ContrastExpr

    def __repr__(self) -> str:
        return f"exp({self.node!r})"


def _is_linear(node: ContrastExpr) -> bool:
    if isinstance(node, EstRef):
        return True
    if isinstance(node, _Add):
        return _is_linear(node.left) and _is_linear(node.right)
    if isinstance(node, _Scale):
        return _is_linear(node.node)
    return False


def _accumulate(node: ContrastExpr, weight: float, out: dict[Any, float]) -> None:
    if isinstance(node, EstRef):
        out[node.key] = out.get(node.key, 0.0) + weight
    elif isinstance(node, _Add):
        _accumulate(node.left, weight, out)
        _accumulate(node.right, weight, out)
    elif isinstance(node, _Scale):
        _accumulate(node.node, weight * node.coef, out)
    else:  # pragma: no cover — guarded by is_linear()
        raise TypeError(f"not a linear node: {type(node).__name__}")


def _collect_keys(node: ContrastExpr, out: list[Any]) -> None:
    if isinstance(node, EstRef):
        out.append(node.key)
    elif isinstance(node, (_Add, _Mul, _Div)):
        _collect_keys(node.left, out)
        _collect_keys(node.right, out)
    elif isinstance(node, (_Scale, _Log, _Exp)):
        _collect_keys(node.node, out)


def _evaluate(
    node: ContrastExpr, theta: np.ndarray, index: Mapping[Any, int]
) -> tuple[float, np.ndarray]:
    """Value and gradient of the tree at ``theta`` (product, quotient and
    chain rules), the delta method's two ingredients."""
    k = len(theta)
    if isinstance(node, EstRef):
        g = np.zeros(k)
        g[index[node.key]] = 1.0
        return float(theta[index[node.key]]), g
    if isinstance(node, _Const):
        return node.value, np.zeros(k)
    if isinstance(node, _Add):
        va, ga = _evaluate(node.left, theta, index)
        vb, gb = _evaluate(node.right, theta, index)
        return va + vb, ga + gb
    if isinstance(node, _Scale):
        v, g = _evaluate(node.node, theta, index)
        return node.coef * v, node.coef * g
    if isinstance(node, _Mul):
        va, ga = _evaluate(node.left, theta, index)
        vb, gb = _evaluate(node.right, theta, index)
        return va * vb, va * gb + vb * ga
    if isinstance(node, _Div):
        va, ga = _evaluate(node.left, theta, index)
        vb, gb = _evaluate(node.right, theta, index)
        if vb == 0.0:
            raise EstimationError.ValueError(
                title="Division by a zero estimate",
                detail=f"The denominator {node.right!r} evaluates to 0, so {node!r} is undefined.",
                code=Code.CONTRAST_DIV_ZERO,
                where="contrast",
            )
        return va / vb, (ga * vb - va * gb) / (vb * vb)
    if isinstance(node, _Log):
        v, g = _evaluate(node.node, theta, index)
        if v <= 0.0:
            raise EstimationError.ValueError(
                title="Log of a non-positive estimate",
                detail=f"{node.node!r} evaluates to {v:g}, so {node!r} is undefined.",
                code=Code.CONTRAST_LOG_DOMAIN,
                where="contrast",
            )
        return float(np.log(v)), g / v
    if isinstance(node, _Exp):
        v, g = _evaluate(node.node, theta, index)
        e = float(np.exp(v))
        return e, e * g
    raise TypeError(f"unknown contrast expression node: {type(node).__name__}")


def estd(*key: Any) -> ContrastExpr:
    """Reference an estimand by key, for use in a contrast expression.

    The key names one row of a result: a domain level (``estd("E")``), a
    category level (``estd(1)``), a (domain, level) cell (``estd("E", 1)``),
    or a GLM coefficient (``estd("api99")``). Resolution happens inside the
    result's ``contrast()``: labels resolve through the result's metadata,
    and an unknown key fails loudly listing the valid ones — see
    ``result.keys()``.

    Linear combinations are exact; ratios, products, ``log()`` and ``exp()``
    are estimated by the delta method on the same design df.

    Examples
    --------
    >>> r.contrast(estd("E") - estd("H"))
    >>> r.contrast(
    ...     {"trend": -estd(1) + estd(3), "mid vs rest": estd(2) - 0.5 * (estd(1) + estd(3))}
    ... )
    >>> r.contrast({"ratio": estd(2) / estd(1), "pct change": estd(2) / estd(1) - 1})
    """
    if not key:
        raise EstimationError.TypeError(
            title="No estimand named",
            detail="estd() requires a key identifying an estimand",
            code=Code.ESTD_KEY_MISSING,
            where="svy.estd",
            hint="Name the result row, e.g. estd('urban') or estd('urban', 'female') "
            "for a by= cross; r.keys() lists them.",
        )
    return EstRef(key[0] if len(key) == 1 else tuple(key))


class ContrastEst(msgspec.Struct, frozen=True):
    """One estimated linear contrast."""

    contrast: str
    est: float
    se: float
    cv: float
    lci: float
    uci: float
    t: float
    p_value: float
    df: float

    def to_dict(self) -> dict[str, Any]:
        return msgspec.to_builtins(self)


class Contrast:
    """Result of one or more linear contrasts over a set of estimates.

    Rows print like an :class:`~svy.estimation.estimate.Estimate` table with
    the added t statistic and p-value; the full contrast covariance
    ``L V Lᵀ`` is kept on :attr:`covariance` (row order = printed order).
    """

    __getattr__ = guided_getattr("Contrast", "Contrast")

    __slots__ = (
        "estimates",
        "covariance",
        "alpha",
        "df",
        "variance",
        "param",
        "y",
        "_print_width",
    )

    def __init__(
        self,
        estimates: list[ContrastEst],
        covariance: np.ndarray,
        *,
        alpha: float,
        df: float,
        variance: str,
        param: str | None = None,
        y: str | None = None,
    ):
        self.estimates = estimates
        self.covariance = covariance
        self.alpha = alpha
        self.df = df
        self.variance = variance
        #: The parameter and variable of the estimate the contrast was taken
        #: over (``"Mean"``, ``"income"``); None when built from bare arrays.
        self.param = param
        self.y = y
        self._print_width: int | None = None

    def to_dicts(self) -> list[dict[str, Any]]:
        return [c.to_dict() for c in self.estimates]

    def to_polars(self) -> pl.DataFrame:
        return contrast_frame(self)

    # --- Rendering (mirrors Estimate's plain/rich split) ---

    @staticmethod
    def _fmt(col: str, v: Any) -> str:
        if v is None:
            return ""
        if isinstance(v, float):
            if col == "cv":
                return f"{v * 100:.2f}"
            if col == "p_value":
                return f"{v:.4g}"
            if col == "df":
                return f"{v:g}"
            return f"{v:,.4f}"
        return str(v)

    def _rows(self) -> tuple[list[str], list[list[str]]]:
        headers = ["contrast", "est", "se", "cv (%)", "t", "p_value", "lci", "uci"]
        cols = ["contrast", "est", "se", "cv", "t", "p_value", "lci", "uci"]
        if self._row_dfs():
            headers.insert(4, "df")
            cols.insert(4, "df")
        rows = [[self._fmt(c, getattr(e, c)) for c in cols] for e in self.estimates]
        return headers, rows

    def _row_dfs(self) -> bool:
        return any(e.df != self.df for e in self.estimates)

    def _settings(self) -> str:
        return "" if self._row_dfs() else f", df={self.df:g}"

    def _title(self) -> str:
        return f"Contrast ({self.variance.upper()}{self._settings()})"

    def __plain_str__(self) -> str:
        if not self.estimates:
            return "Contrast — <no estimates>"
        headers, rows = self._rows()
        return "\n".join([self._title(), "", render_plain_table(headers, rows)])

    def __str__(self) -> str:
        try:
            return render_rich_to_str(self, width=resolve_width(self))
        except Exception:
            return self.__plain_str__()

    __repr__ = __str__

    def __rich_console__(self, console, options):
        from rich import box
        from rich.table import Table
        from rich.text import Text

        if not self.estimates:
            yield Text("<no estimates>", style="italic dim")
            return

        table = Table(
            show_header=True,
            header_style="bold",
            box=box.SIMPLE_HEAVY,
            show_edge=True,
            show_lines=False,
            pad_edge=False,
            expand=False,
        )
        headers, rows = self._rows()
        for h in headers:
            if h == "contrast":
                table.add_column(h, justify="left")
            else:
                table.add_column(h, justify="right", overflow="fold")
        for r in rows:
            table.add_row(*r)

        title = f"Contrast ([bold]{self.variance.upper()}[/bold]{self._settings()})"
        yield make_panel([table], title=title, obj=self, kind="estimate")


def _normalize_contrasts(
    contrasts: Mapping[Any, Any] | ContrastExpr,
) -> dict[str, dict[Any, float] | ContrastExpr]:
    """Resolve the accepted input forms to ``{name: spec}``.

    A spec is a :class:`ContrastExpr` or a linear ``{key: coef, ...}`` dict;
    several are ``{name: expr-or-dict, ...}``. The dict forms are told apart
    by the values: all-mapping/expression values mean the named form. Mixing
    coefficient values with named specs is an error.
    """
    if isinstance(contrasts, ContrastExpr):
        return {"contrast": contrasts}
    if not isinstance(contrasts, Mapping) or not contrasts:
        raise EstimationError.ValueError(
            title="Invalid contrast specification",
            detail=(
                "contrast() takes a contrast expression (estd(a) - estd(b)), "
                "one contrast as {key: coef, ...}, or several as "
                "{'name': expression-or-dict, ...}."
            ),
            code=Code.CONTRAST_INVALID_SPEC,
            where="contrast",
            param="contrasts",
            got=type(contrasts).__name__,
        )
    is_named = [isinstance(v, (Mapping, ContrastExpr)) for v in contrasts.values()]
    if all(is_named):
        by_text: dict[str, list[Any]] = {}
        for name in contrasts:
            by_text.setdefault(str(name), []).append(name)
        shared = [names for names in by_text.values() if len(names) > 1]
        if shared:
            clashes = "; ".join(" and ".join(map(repr, names)) for names in shared)
            raise EstimationError.ValueError(
                title="Contrast names are the same as text",
                detail=(
                    "Each contrast needs its own name in the result, but these "
                    f"are the same as text: {clashes}."
                ),
                code=Code.CONTRAST_INVALID_SPEC,
                where="contrast",
                param="contrasts",
                got=[name for names in shared for name in names],
            )
        return {
            str(name): spec if isinstance(spec, ContrastExpr) else dict(spec)
            for name, spec in contrasts.items()
        }
    if any(is_named):
        raise EstimationError.ValueError(
            title="Mixed contrast specification",
            detail=(
                "Either every value is a contrast (an expression or a "
                "{key: coef} dict, giving several named contrasts) or every "
                "value is a coefficient (giving one contrast); mixing the "
                "two forms is ambiguous."
            ),
            code=Code.CONTRAST_MIXED_SPEC,
            where="contrast",
            param="contrasts",
        )
    return {"contrast": dict(contrasts)}


class KeyResolver:
    """Lookup from a user-typed key to the rows it names.

    Resolution order: exact key, string-normalized key (``1`` finds ``"1"``
    and ``"1"`` finds ``1``), then any aliases the caller supplies (metadata
    value labels, older string spellings of a level). A candidate that
    matches several rows returns them all rather than a guess.
    """

    __slots__ = ("keys", "_exact", "_fallback")

    def __init__(
        self,
        keys: Sequence[Any],
        aliases: Mapping[Any, int] | Iterable[tuple[Any, int]] | None = None,
    ):
        self.keys = list(keys)
        self._exact: dict[Any, int] = {}
        for i, k in enumerate(self.keys):
            self._exact.setdefault(k, i)

        self._fallback: dict[Any, set[int]] = {}

        def offer(candidate: Any, idx: int) -> None:
            if candidate not in self._exact:
                self._fallback.setdefault(candidate, set()).add(idx)

        for i, k in enumerate(self.keys):
            offer(self._norm(k), i)
        pairs = aliases.items() if isinstance(aliases, Mapping) else (aliases or ())
        for alias, i in pairs:
            offer(alias, i)
            offer(self._norm(alias), i)

    @staticmethod
    def _norm(k: Any) -> Any:
        if isinstance(k, tuple):
            return tuple(str(x) for x in k)
        return str(k)

    def rows(self, k: Any) -> list[int]:
        """The rows ``k`` names: none when unknown, several when ambiguous."""
        # A key typed in the other form (1 for a "1" level, or "1" for a 1
        # level) only meets its row through the normalized form.
        for form in (k, self._norm(k)):
            if form in self._exact:
                return [self._exact[form]]
            if form in self._fallback:
                return sorted(self._fallback[form])
        return []


def linear_contrast(
    keys: Sequence[Any],
    values: np.ndarray,
    vcov: np.ndarray,
    contrasts: Mapping[Any, Any] | ContrastExpr,
    *,
    df: float,
    alpha: float,
    variance: str,
    aliases: Mapping[Any, int] | Iterable[tuple[Any, int]] | None = None,
    pooled: Pooled | None = None,
) -> Contrast:
    """``f(θ̂)`` with variance ``gᵀ V g`` over named estimates.

    Sparse specification: keys not mentioned in a contrast get coefficient 0;
    unknown keys fail loudly (R ``svycontrast`` parity — a typo must not
    silently drop a term). Linear contrasts use their coefficient row as the
    gradient, so ``L θ̂`` / ``L V Lᵀ`` is reproduced exactly; nonlinear ones
    are delta-method estimates. A contrast touching an NA estimate yields an
    NA row; the other contrasts are unaffected.
    """
    from scipy import stats

    named = _normalize_contrasts(contrasts)
    k = len(keys)
    est_arr = np.asarray(values, dtype=float)
    vcov = np.asarray(vcov, dtype=float)
    if vcov.shape != (k, k):
        raise EstimationError.ValueError(
            title="Covariance shape mismatch",
            detail=f"Expected a {k}x{k} covariance matrix, got {vcov.shape}.",
            code=Code.CONTRAST_COV_SHAPE,
            where="contrast",
        )

    resolver = KeyResolver(keys, aliases)

    def resolve_all(name: str, spec_keys: Sequence[Any]) -> dict[Any, int]:
        rows = {key: resolver.rows(key) for key in spec_keys}
        unknown = [key for key, found in rows.items() if not found]
        if unknown:
            raise EstimationError.KeyError(
                title="Unknown contrast key",
                detail=(
                    f"Contrast {name!r} references {unknown!r}, which do(es) "
                    f"not identify any estimate. Valid keys: {resolver.keys!r}."
                ),
                code=Code.CONTRAST_UNKNOWN_KEY,
                where="contrast",
                param="contrasts",
                got=unknown,
                expected=resolver.keys,
            )
        shared = {
            key: [resolver.keys[i] for i in found] for key, found in rows.items() if len(found) > 1
        }
        if shared:
            matches = "; ".join(f"{key!r} names {levels!r}" for key, levels in shared.items())
            raise EstimationError.ValueError(
                title="Ambiguous contrast key",
                detail=f"Contrast {name!r} uses a key that several estimates share: {matches}.",
                code=Code.CONTRAST_KEY_AMBIGUOUS,
                where="contrast",
                param="contrasts",
                got=list(shared),
                expected=resolver.keys,
                hint="Use the codes instead, as keys() lists them.",
            )
        return {key: found[0] for key, found in rows.items()}

    # NA propagation: any touched NA estimate (or NA variance) poisons only
    # the contrasts touching it, mirroring R's contrast() NA handling. NAs
    # are zeroed before the products (0-coefficient rows must stay clean —
    # matmul would smear 0·NaN = NaN everywhere) and re-poisoned after.
    bad = ~np.isfinite(est_arr) | ~np.isfinite(np.diag(vcov))
    theta = np.where(bad, 0.0, est_arr)
    vcov = np.where(np.isfinite(vcov), vcov, 0.0)

    m = len(named)
    G = np.zeros((m, k))
    c_est = np.zeros(m)
    touched_bad = np.zeros(m, dtype=bool)
    for row, (name, spec) in enumerate(named.items()):
        if isinstance(spec, ContrastExpr):
            index = resolve_all(name, spec.keys())
            touched_bad[row] = any(bad[i] for i in index.values())
            if touched_bad[row]:
                continue
            c_est[row], G[row] = _evaluate(spec, theta, index)
        else:
            index = resolve_all(name, list(spec))
            for key, coef in spec.items():
                G[row, index[key]] += float(coef)
            # Per key, not from G: coefficients of one NA estimate may cancel.
            touched_bad[row] = any(coef != 0 and bad[index[key]] for key, coef in spec.items())
            c_est[row] = G[row] @ theta

    c_cov = G @ vcov @ G.T
    c_var = np.diag(c_cov).copy()
    c_est[touched_bad] = np.nan
    c_var[touched_bad] = np.nan

    se = np.sqrt(np.maximum(c_var, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(c_est != 0, se / c_est, np.inf)
        t_vals = np.where(se > 0, c_est / se, np.nan)
    dfs = np.full(m, float(df))
    if pooled is not None:
        within, between = (
            np.einsum("ij,jk,ik->i", G, np.nan_to_num(v), G)
            for v in (pooled.within, pooled.between)
        )
        dfs, _ = pooled_df(within, between, pooled.n_imputations, dfs)
    t_crit = np.where(dfs > 0, stats.t.ppf(1 - alpha / 2, np.where(dfs > 0, dfs, 1.0)), np.nan)
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), dfs)
    lci = c_est - t_crit * se
    uci = c_est + t_crit * se

    rows = [
        ContrastEst(
            contrast=name,
            est=float(c_est[i]),
            se=float(se[i]),
            cv=float(cv[i]),
            lci=float(lci[i]),
            uci=float(uci[i]),
            t=float(t_vals[i]),
            p_value=float(p_vals[i]),
            df=float(dfs[i]),
        )
        for i, name in enumerate(named)
    ]
    return Contrast(rows, c_cov, alpha=alpha, df=float(dfs.min()), variance=variance)


_CONTRAST_KEYS = ("est", "se", "lci", "uci", "cv", "t", "df", "p_value")
_CONTRAST_SCHEMA = {"contrast": pl.String, "y_var": pl.String} | dict.fromkeys(
    _CONTRAST_KEYS, pl.Float64
)


def contrast_frame(r: Any) -> pl.DataFrame:
    """The table of a ``Contrast``, shared with its serialized form (same field names)."""
    rows = [
        {"contrast": c.contrast, "y_var": r.y} | {k: float(getattr(c, k)) for k in _CONTRAST_KEYS}
        for c in r.estimates
    ]
    df = pl.DataFrame(rows, schema=_CONTRAST_SCHEMA)
    settings = {"param": r.param, "variance": r.variance, "alpha": float(r.alpha)}
    return with_settings(df, settings, where="Contrast.to_polars")
