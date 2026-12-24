"""Second-order MSE of E[g^-1(theta) | y] in the Fay-Herriot model with independent effects."""

from typing import NamedTuple

import numpy as np

from svy_sae.kernels.area.mse import _ml_sigma2_bias


class _Terms(NamedTuple):
    m1: np.ndarray  # MSE with beta and sigma_u^2 known
    m2_beta: np.ndarray  # rise in MSE per unit of Var(x'beta_hat)
    m2_sigma: np.ndarray  # and of Var(sigma_u^2 hat)
    bias_beta: np.ndarray  # half the second derivative of m1 in x'beta
    bias_sigma: np.ndarray  # first derivative of m1 in sigma_u^2
    bias_sigma2: np.ndarray  # half the second derivative of m1 in sigma_u^2


def estimate_mse_transformed(
    kind: str,
    X: np.ndarray,
    D: np.ndarray,
    beta_hat: np.ndarray,
    sigma_u2: float,
    beta_cov: np.ndarray,
    method: str = "REML",
    X_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """MSE of the "bc" estimates and whether it is reliable, for the rows of X then X_out."""
    rows = X if X_out is None else np.vstack([X, X_out])
    # An unsampled area is one whose direct estimate has infinite variance.
    D_rows = np.concatenate([D, np.full(len(rows) - len(X), np.inf)])
    var_beta = np.sum((rows @ beta_cov) * rows, axis=1)
    var_sigma = 2.0 / np.sum(1.0 / (sigma_u2 + D) ** 2)
    # emdi's log MSE has twice this bias: it follows eq. 23 of Slud and Maiti (2006), which
    # drops the 2 of their Corollary 1 and eq. 22.
    bias = _ml_sigma2_bias(X, D, sigma_u2, beta_cov) if method == "ML" else 0.0

    t = _TERMS[kind](rows @ beta_hat, sigma_u2, D_rows)
    m2 = var_beta * t.m2_beta + var_sigma * t.m2_sigma
    plug_in = var_beta * t.bias_beta + bias * t.bias_sigma + var_sigma * t.bias_sigma2
    known = t.m1 + m2
    mse = known - plug_in
    # Past either limit, a bootstrap at the same fit is often over 15% away.
    reliable = (np.abs(plug_in) <= known / 4) & (var_sigma <= sigma_u2**2)
    return np.where(mse > 0, mse, known), reliable


def _shrinkage(A, D):
    gamma = A / (A + D)
    B = 1 - gamma
    return gamma, B**2, 1 / (A + D), A * B


def _log_terms(nu, A, D):
    gamma, b2, v_inv, s = _shrinkage(A, D)
    decay, p = np.exp(-s), -np.expm1(-s)
    e_nu = np.exp(2 * (nu + A))
    e_g = np.exp(2 * nu + A * (1 + gamma))
    return _Terms(
        m1=e_nu * p,
        m2_beta=b2 * e_g,
        m2_sigma=b2 * e_g * ((1 + 3 * gamma) ** 2 / 4 + v_inv),
        bias_beta=2 * e_nu * p,
        bias_sigma=e_nu * (2 * p + b2 * decay),
        bias_sigma2=e_nu * (2 * p + (2 * b2 - b2 * v_inv - b2**2 / 2) * decay),
    )


def _arcsin_terms(nu, A, D):
    gamma, b2, v_inv, s = _shrinkage(A, D)
    decay, p = np.exp(-4 * s), -np.expm1(-4 * s)
    cq = np.cos(4 * nu) * np.exp(-8 * gamma * A)
    cr = cq * decay
    return _Terms(
        m1=p * (1 - cr) / 8,
        m2_beta=b2 * decay * (1 - cq) / 2,
        # Hirose, Ghosh and Ghosh (2023, Theorem 1) have (1 + gamma)^2 here; simulation
        # agrees with 1 + 3 gamma, as in the log.
        m2_sigma=b2 * decay * ((1 - cq) * v_inv + b2 + cq * (1 + 3 * gamma) ** 2) / 2,
        bias_beta=p * cr,
        bias_sigma=(b2 * decay * (1 - cr) + (2 - b2) * p * cr) / 2,
        bias_sigma2=(
            -(b2 * v_inv + 2 * b2**2) * decay * (1 - cr)
            + 4 * b2 * (2 - b2) * decay * cr
            + (b2 * v_inv - 2 * (2 - b2) ** 2) * p * cr
        )
        / 2,
    )


def _logit_terms(nu, A, D):
    # The MSE is even in nu, and p near 0 keeps the digits that p near 1 loses.
    nu = -np.abs(nu)
    # expit's poles at +-i*pi set the error of the trapezoid rule: this step keeps it
    # near rounding up to sd = 20 while capping memory for extreme variance estimates.
    half = min(400, int(np.ceil(8.0 / min(0.5, 0.4 / np.sqrt(max(A, 1e-300))))))
    z = np.linspace(-8.0, 8.0, 2 * half + 1)
    w = np.exp(-0.5 * z**2)
    w /= w.sum()

    size = max(1, 4_000_000 // z.size**2)
    parts = [
        _logit_chunk(nu[i : i + size], A, D[i : i + size], z, w) for i in range(0, len(nu), size)
    ]
    return _Terms(*(np.concatenate(p) for p in zip(*parts)))


def _logit_chunk(nu, A, D, z, w):
    gamma, b2, v_inv, s = _shrinkage(A, D)
    given_y = nu[:, None] + np.sqrt(gamma * A)[:, None] * z  # means of theta given y
    g = _expit_derivatives(given_y[..., None] + np.sqrt(s)[:, None, None] * z)
    h = [d @ w for d in g]  # derivatives of the predictor
    f = _expit_derivatives(nu[:, None] + np.sqrt(A) * z)

    def e_h(j, k):
        return (h[j] * h[k]) @ w

    def e_f(j, k):
        return (f[j] * f[k]) @ w

    k = 1 - b2
    e11, e02, e13, e22 = e_h(1, 1), e_h(0, 2), e_h(1, 3), e_h(2, 2)
    f_curv = e_f(1, 1) + e_f(0, 2)
    d2_sigma = (
        e_f(0, 4) / 2
        + 2 * e_f(1, 3)
        + 1.5 * e_f(2, 2)
        - (e_h(0, 4) / 2 + 2 * k * e13 + (0.5 + k**2) * e22 + 2 * b2 * v_inv * e11)
    )
    return _Terms(
        # Not E g^2 - E h^2, which cancels when little is left unknown.
        m1=((g[0] - h[0][..., None]) ** 2 @ w) @ w,
        m2_beta=b2 * e11,
        m2_sigma=b2
        * (e11 * v_inv + (5 * gamma**2 + 2 * gamma + 1) / 4 * e22 + gamma * (1 + gamma) * e13),
        bias_beta=f_curv - e11 - e02,
        bias_sigma=f_curv - k * e11 - e02,
        bias_sigma2=d2_sigma / 2,
    )


def _expit_derivatives(t):
    """expit and its first four derivatives."""
    from scipy.special import expit

    p = expit(t)
    q = p * (1 - p)
    r = 1 - 2 * p
    return p, q, q * r, q * (1 - 6 * q), q * r * (1 - 12 * q)


_TERMS = {"log": _log_terms, "arcsin": _arcsin_terms, "logit": _logit_terms}
