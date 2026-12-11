# src/svy/glm/_response.py
"""
Each outcome's prediction and its gradient in the parameters: what predict()
and margins() need from a model.

- A GLM has one outcome, the mean; ordinal and multinomial models one per level.
- Gradients are sums over rows weighted by ``v``, never an n x J x p array.
"""

from __future__ import annotations

import math

from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from svy.errors import Code, ModelError
from svy.glm.links import link_inverse, link_mu_eta, link_mu_eta2


if TYPE_CHECKING:
    from svy.glm.glm import GLMFit
    from svy.glm.multinomial import MultinomialFit
    from svy.glm.ordinal import OrdinalFit


class Response(Protocol):
    #: The outcome levels, in model order; None for a GLM's single mean.
    outcomes: tuple[Any, ...] | None
    theta: np.ndarray
    cov: np.ndarray
    df: float

    def values(self, X: np.ndarray, offset: Any) -> np.ndarray:
        """n x J predictions."""
        ...

    def grad(self, X: np.ndarray, offset: Any, v: np.ndarray) -> np.ndarray:
        """J x p: sum_i v_i d(prediction_ij)/d(theta)."""
        ...

    def slope(
        self, X: np.ndarray, D: np.ndarray, offset: Any, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """sum_i v_i d(prediction_ij)/dx (J), and its gradient in theta (J x p); D = dX/dx."""
        ...


def response_of(fit: GLMFit | OrdinalFit | MultinomialFit) -> Response:
    from svy.glm.multinomial import MultinomialFit
    from svy.glm.ordinal import OrdinalFit

    if isinstance(fit, OrdinalFit):
        return OrdinalResponse(fit)
    if isinstance(fit, MultinomialFit):
        return MultinomialResponse(fit)
    return MeanResponse(fit)


def outcome_positions(fit: Any, outcome: Any, *, where: str) -> list[int]:
    """Positions in ``fit.levels`` of the outcomes ``outcome`` names, by code or label, in level order."""
    if outcome is None:
        return list(range(len(fit.levels)))
    wanted = list(outcome) if isinstance(outcome, (list, tuple)) else [outcome]
    labels = fit._level_labels or {}
    keep: set[int] = set()
    unknown = []
    for item in wanted:
        pos = [i for i, lv in enumerate(fit.levels) if _same(lv, item)]
        pos = pos or [i for i, lv in enumerate(fit.levels) if labels.get(lv) == item]
        if pos:
            keep.update(pos)
        else:
            unknown.append(item)
    if unknown or not wanted:
        raise ModelError.ValueError(
            title="Unknown outcome level",
            detail=(
                f"outcome={outcome!r} names no level of {fit.y!r}: {unknown!r} "
                f"is neither a level nor a level's label."
                if unknown
                else "outcome= selects no level."
            ),
            code=Code.MARGINS_UNKNOWN_OUTCOME,
            where=where,
            param="outcome",
            got=unknown or outcome,
            expected=list(fit.levels),
            hint="Pass levels by code or value label, or None for every level.",
        )
    return sorted(keep)


def _same(level: Any, item: Any) -> bool:
    # True == 1 in Python; a bool never names a numeric level.
    return isinstance(item, bool) == isinstance(level, bool) and level == item


class MeanResponse:
    """A GLM's mean, g^-1(x'beta + offset)."""

    outcomes = None

    def __init__(self, fit: GLMFit) -> None:
        self.link = fit.link
        self.theta = np.array([c.est for c in fit.coefs])
        self.cov = fit.covariance
        self.df = fit.coefs[0].wald.df if fit.coefs[0].wald else 1e6

    def values(self, X: np.ndarray, offset: Any) -> np.ndarray:
        return link_inverse(self.link, X @ self.theta + offset)[:, None]

    def grad(self, X: np.ndarray, offset: Any, v: np.ndarray) -> np.ndarray:
        eta = X @ self.theta + offset
        return ((v * link_mu_eta(self.link, eta)) @ X)[None, :]

    def slope(
        self, X: np.ndarray, D: np.ndarray, offset: Any, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        eta = X @ self.theta + offset
        dmu, d2mu = link_mu_eta(self.link, eta), link_mu_eta2(self.link, eta)
        deta_dx = D @ self.theta
        est = np.sum(v * dmu * deta_dx)
        rows = (v * d2mu * deta_dx)[:, None] * X
        rows += (v * dmu)[:, None] * D
        return np.array([est]), rows.sum(axis=0)[None, :]


class OrdinalResponse:
    """
    P(Y = j) = F(kappa_j - eta) - F(kappa_{j-1} - eta), theta = (beta, kappa).

    With a_j = kappa_j - eta and f = F': dP_j/dbeta = -(f(a_j) - f(a_{j-1})) x,
    dP_j/dkappa_j = f(a_j), dP_j/dkappa_{j-1} = -f(a_{j-1}).
    """

    def __init__(self, fit: OrdinalFit) -> None:
        self.link = fit.link
        self.outcomes = tuple(fit.levels)
        self.k = len(fit.coefs)
        self.theta = np.array([c.est for c in fit.coefs] + [c.est for c in fit.cuts])
        self.cov = fit.covariance
        self.df = fit._design_df()

    @property
    def _beta(self) -> np.ndarray:
        return self.theta[: self.k]

    def _cuts(self, X: np.ndarray, offset: Any) -> np.ndarray:
        """n x (J - 1): kappa_j - eta_i."""
        eta = X @ self._beta + offset
        return self.theta[self.k :][None, :] - np.asarray(eta, dtype=float).reshape(-1, 1)

    def _cut_block(self, m: np.ndarray) -> np.ndarray:
        """J x (J - 1) with m_j at (j, j) and -m_j at (j + 1, j): kappa_j bounds levels j and j + 1."""
        q = len(m)
        out = np.zeros((q + 1, q))
        idx = np.arange(q)
        out[idx, idx] = m
        out[idx + 1, idx] = -m
        return out

    def values(self, X: np.ndarray, offset: Any) -> np.ndarray:
        return level_probs(self.link, self._cuts(X, offset))

    def grad(self, X: np.ndarray, offset: Any, v: np.ndarray) -> np.ndarray:
        f = _pdf(self.link, self._cuts(X, offset))
        dp_deta = -_level_diff(f)
        return np.hstack([(v[:, None] * dp_deta).T @ X, self._cut_block(v @ f)])

    def row_grads(self, X: np.ndarray, offset: Any) -> np.ndarray:
        """n x J x p: each row's d P(Y = j) / d theta, for predict()."""
        f = _pdf(self.link, self._cuts(X, offset))
        n, q = f.shape
        out = np.zeros((n, q + 1, self.k + q))
        out[:, :, : self.k] = -_level_diff(f)[:, :, None] * X[:, None, :]
        idx = np.arange(q)
        out[:, idx, self.k + idx] = f
        out[:, idx + 1, self.k + idx] = -f
        return out

    def slope(
        self, X: np.ndarray, D: np.ndarray, offset: Any, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        a = self._cuts(X, offset)
        f, df = _pdf(self.link, a), _dpdf(self.link, a)
        deta_dx = D @ self._beta
        dp_deta = -_level_diff(f)
        # d(dp_deta)/dbeta = (f'(a_j) - f'(a_{j-1})) x, as da/dbeta = -x.
        d2p = _level_diff(df)
        vs = v * deta_dx
        est = vs @ dp_deta
        g_beta = (vs[:, None] * d2p).T @ X + (v[:, None] * dp_deta).T @ D
        return est, np.hstack([g_beta, self._cut_block(-(vs @ df))])


class MultinomialResponse:
    """
    P(Y = j) = exp(eta_j) / sum_l exp(eta_l), eta_j = x'beta_j with beta_base = 0; theta is
    the non-base equations stacked in ``coefs`` order.

    With A_jm = P_j (1[j = m] - P_m) over levels j and non-base levels m: dP_j/dbeta_m = A_jm x.
    """

    def __init__(self, fit: MultinomialFit) -> None:
        self.outcomes = tuple(fit.levels)
        equations = list(fit.coefs)
        self.k = len(fit.coefs[equations[0]])
        self.free = np.array([self.outcomes.index(o) for o in equations], dtype=int)
        self.theta = np.array(fit._estimates(), dtype=float)
        self.cov = fit.covariance
        self.df = fit._design_df()

    def _coef_matrix(self) -> np.ndarray:
        """k x J, the base level's column zero."""
        B = np.zeros((self.k, len(self.outcomes)))
        B[:, self.free] = self.theta.reshape(-1, self.k).T
        return B

    def _probs(self, X: np.ndarray) -> np.ndarray:
        eta = X @ self._coef_matrix()
        # Softmax is shift-invariant; shifting by the row max keeps exp() finite.
        eta = eta - eta.max(axis=1, keepdims=True, initial=-np.inf)
        e = np.exp(eta)
        return e / e.sum(axis=1, keepdims=True)

    def _jac(self, P: np.ndarray) -> np.ndarray:
        """n x J x (J - 1): A_ijm."""
        own = np.eye(len(self.outcomes))[:, self.free]
        return P[:, :, None] * (own[None, :, :] - P[:, None, self.free])

    def values(self, X: np.ndarray, offset: Any) -> np.ndarray:
        return self._probs(X)

    def grad(self, X: np.ndarray, offset: Any, v: np.ndarray) -> np.ndarray:
        A = self._jac(self._probs(X))
        g = np.einsum("ijm,ik->jmk", v[:, None, None] * A, X)
        return g.reshape(len(self.outcomes), len(self.theta))

    def row_grads(self, X: np.ndarray, offset: Any) -> np.ndarray:
        """n x J x p: each row's d P(Y = j) / d theta, for predict()."""
        A = self._jac(self._probs(X))
        n, J = A.shape[:2]
        return (A[:, :, :, None] * X[:, None, None, :]).reshape(n, J, len(self.theta))

    def slope(
        self, X: np.ndarray, D: np.ndarray, offset: Any, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # dP_j/dx = P_j e_j, e_j = s_j - sum_l P_l s_l, s_j = deta_j/dx = D beta_j; then
        # d(P_j e_j)/dbeta_m = (A_jm e_j - P_j P_m e_m) x + A_jm D.
        P = self._probs(X)
        A = self._jac(P)
        s = D @ self._coef_matrix()
        e = s - np.sum(P * s, axis=1, keepdims=True)
        est = v @ (P * e)
        Pm_em = (P * e)[:, self.free]
        C = A * e[:, :, None] - P[:, :, None] * Pm_em[:, None, :]
        vv = v[:, None, None]
        g = np.einsum("ijm,ik->jmk", vv * C, X) + np.einsum("ijm,ik->jmk", vv * A, D)
        return est, g.reshape(len(self.outcomes), len(self.theta))


def _level_diff(m: np.ndarray) -> np.ndarray:
    """n x J: m(a_j) - m(a_{j-1}) with m = 0 at a_0 = -inf and a_J = +inf."""
    n = m.shape[0]
    padded = np.hstack([np.zeros((n, 1)), m, np.zeros((n, 1))])
    return padded[:, 1:] - padded[:, :-1]


def level_probs(link: str, a: np.ndarray) -> np.ndarray:
    """n x J level probabilities from the n x (J - 1) cut distances a_j = kappa_j - eta."""
    F, S = _cdf(link, a), _sf(link, a)
    n, q = a.shape
    P = np.empty((n, q + 1))
    P[:, 0] = F[:, 0]
    P[:, q] = S[:, q - 1]
    # In the upper tail the difference of survivals keeps the digits, as the kernel does.
    P[:, 1:q] = np.where(a[:, :-1] > 0, S[:, :-1] - S[:, 1:], F[:, 1:] - F[:, :-1])
    return P


# The kernel's F, f and f' (svy-core regression/ordinal.rs), MASS polr's meanings.
_EXP_MAX = 700.0


def _cdf(link: str, t: np.ndarray) -> np.ndarray:
    from scipy.special import expit, ndtr

    if link == "logit":
        return expit(t)
    if link == "probit":
        return ndtr(t)
    if link == "cloglog":
        return -np.expm1(-np.exp(np.minimum(t, _EXP_MAX)))
    if link == "loglog":
        return np.exp(-np.exp(np.minimum(-t, _EXP_MAX)))
    return _cauchy_cdf(t)


def _sf(link: str, t: np.ndarray) -> np.ndarray:
    """1 - F(t) without the cancellation of subtracting from 1."""
    if link == "cloglog":
        return np.exp(-np.exp(np.minimum(t, _EXP_MAX)))
    if link == "loglog":
        return -np.expm1(-np.exp(np.minimum(-t, _EXP_MAX)))
    return _cdf(link, -t)  # symmetric


def _cauchy_cdf(t: np.ndarray) -> np.ndarray:
    # As R's pcauchy: 0.5 + atan(t)/pi cancels in the tails, atan(1/t) does not.
    with np.errstate(divide="ignore"):
        tail = np.arctan(1.0 / t) / math.pi
    return np.where(
        np.abs(t) > 1.0, np.where(t > 0.0, 1.0 - tail, -tail), 0.5 + np.arctan(t) / math.pi
    )


def _pdf(link: str, t: np.ndarray) -> np.ndarray:
    from scipy.special import expit

    if link == "logit":
        return expit(t) * expit(-t)
    if link == "probit":
        return np.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)
    if link == "cloglog":
        return np.exp(t - np.exp(np.minimum(t, _EXP_MAX)))
    if link == "loglog":
        return np.exp(-t - np.exp(np.minimum(-t, _EXP_MAX)))
    return 1.0 / (math.pi * (1.0 + t * t))


def _dpdf(link: str, t: np.ndarray) -> np.ndarray:
    from scipy.special import expit

    if link == "logit":
        return _pdf(link, t) * (expit(-t) - expit(t))
    if link == "probit":
        return -t * _pdf(link, t)
    if link == "cloglog":
        return _pdf(link, t) * (1.0 - np.exp(np.minimum(t, _EXP_MAX)))
    if link == "loglog":
        return _pdf(link, t) * (np.exp(np.minimum(-t, _EXP_MAX)) - 1.0)
    d = 1.0 + t * t
    return -2.0 * t / (math.pi * d * d)
