# tests/svy/imputation/test_linearized_analyses.py
"""Taylor variance of models, tables and tests that use a variable svy imputed once.

Expected values follow the definition, one respondent at a time: perturb that respondent's weight,
re-impute, and measure how the estimating equation / total score of the imputed rows moves.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scipy import stats

import svy

from svy.errors import DataError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

DATA = pl.read_csv(
    Path(__file__).parents[2] / "test_data" / "imputation_24122026.csv"
).with_columns(
    sex=pl.int_range(pl.len()) * 7 % 5 % 2,
    k=pl.col("x").floor().cast(pl.Int64) % 3,
    bin=(pl.col("x") > 8).cast(pl.Int64),
    two=(pl.col("e") == 1).cast(pl.Int64),
)

HOTDECK = {"method": "hotdeck", "cells": "g", "rng": 1}
HOTDECK2 = {"method": "hotdeck", "cells": "g", "rng": 2}
IMPUTERS = {
    "mean": {"method": "mean", "cells": "g"},
    "ratio": {"method": "ratio", "x": "x", "cells": "g"},
    "regression": {"method": "regression", "x": ["x", svy.Cat("g")]},
    "regression_by_g": {"method": "regression", "x": "x", "cells": "g"},
    "random": {"method": "regression", "x": "x", "cells": "g", "add_residual": True, "rng": 1},
    "hotdeck": HOTDECK,
}


def _sample(frame=DATA, **design):
    return svy.Sample(frame, svy.Design(stratum="st", psu="psu", wgt="w", **design))


def _impute(sample, **imputers):
    for y, how in imputers.items():
        sample = sample.imputation.impute(y, **how)
    return sample


def _between_cov(scores: np.ndarray, frame: pl.DataFrame) -> np.ndarray:
    """Design covariance of vector totals (n x p) between PSUs drawn with replacement in strata."""
    p = scores.shape[1]
    cols = [pl.Series(f"s{j}", scores[:, j]) for j in range(p)]
    psu_tots = frame.select("st", "psu", *cols).group_by("st", "psu").sum()
    cov = np.zeros((p, p))
    for _, part in psu_tots.partition_by("st", as_dict=True).items():
        m = part.height
        if m <= 1:
            continue
        mat = part.select([f"s{j}" for j in range(p)]).to_numpy()
        centered = mat - mat.mean(axis=0, keepdims=True)
        cov += (m / (m - 1)) * (centered.T @ centered)
    return cov


def _imputer_values(rows, col, how, take, give, weight):
    """Imputed values takers can take under `weight`, and their probabilities."""
    observed, w = rows[col][give], weight[give]
    if how["method"] == "hotdeck":
        return np.tile(observed, (len(take), 1)), w / w.sum()
    one, x, g = np.ones(len(weight)), rows["x"], rows["g"]
    cols = {"mean": [one], "ratio": [x], "regression": [one, x]}[how["method"]]
    if isinstance(how.get("x"), list):
        cols = [*cols, g == 2, g == 3]
    xmat = np.column_stack(cols)
    left = one[None, give] * w if how["method"] == "ratio" else xmat[give].T * w
    b = np.linalg.solve(left @ xmat[give], left @ observed)
    expected = (xmat[take] @ b)[:, None]
    if not how.get("add_residual"):
        return expected, np.ones(1)
    return expected + (observed - xmat[give] @ b), w / w.sum()


def _added_vector_scores(frame, rows, w, imputers, eval_score):
    """Finite-difference donor additions (n x p) for a vector score `eval_score(rows_dict)`."""
    n = len(w)
    base_s = eval_score(rows)
    p = base_s.shape[1]
    added = np.zeros((n, p))
    for col, how in imputers.items():
        taker = frame[col].is_null().to_numpy()
        cells = rows[how["cells"]] if "cells" in how else np.zeros(n)
        for c in np.unique(cells):
            take = np.flatnonzero(taker & (cells == c))
            give = np.flatnonzero(~taker & (cells == c))
            if not len(take):
                continue

            def expected_total(weight, _col=col, _how=how, _take=take, _give=give):
                vals, probs = _imputer_values(rows, _col, _how, _take, _give, weight)
                tot = np.zeros(p)
                for u, prob in enumerate(probs):
                    r_u = {k: v[_take] for k, v in rows.items()}
                    r_u[_col] = vals[:, u]
                    s_u = eval_score(r_u)
                    tot += prob * (w[_take] @ s_u)
                return tot

            for k_row in give:
                moved = 1e-5 * w[k_row] * (np.arange(n) == k_row)
                added[k_row] += (expected_total(w + moved) - expected_total(w - moved)) / 2e-5
    return added


def _fpc_extra(frame, rows, w, imputers, eval_score, frac):
    """Exact FPC second-phase V_2 covariance (unseen + seen) for vector score `eval_score`."""
    added = _added_vector_scores(frame, rows, w, imputers, eval_score)
    n = len(w)
    p = added.shape[1]
    selected = np.minimum(frac, 1.0 / w)
    extra = (added * selected[:, None]).T @ added
    for col, how in imputers.items():
        taker = frame[col].is_null().to_numpy()
        cells = rows[how["cells"]] if "cells" in how else np.zeros(n)
        stochastic = how["method"] == "hotdeck" or bool(how.get("add_residual"))
        for c in np.unique(cells):
            take = np.flatnonzero(taker & (cells == c))
            give = np.flatnonzero(~taker & (cells == c))
            if not len(take):
                continue
            vals, probs = _imputer_values(rows, col, how, take, give, w)
            if how["method"] != "hotdeck" and not how.get("add_residual"):
                fitted, _ = _imputer_values(rows, col, how, give, give, w)
                residual = rows[col][give] - fitted[:, 0]
                probs = w[give] / w[give].sum()
                if how["method"] == "ratio":
                    x = rows["x"]
                    size = np.sqrt((probs @ (residual**2)) / (probs @ x[give]) * x[take])[:, None]
                    vals, probs = vals + size * np.array([-1.0, 1.0]), np.array([0.5, 0.5])
                else:
                    vals = vals + residual[None, :]
            scores_tu = np.zeros((len(take), len(probs), p))
            for u in range(len(probs)):
                r_u = {k: v[take] for k, v in rows.items()}
                r_u[col] = vals[:, u]
                scores_tu[:, u, :] = eval_score(r_u)
            mean_t = np.tensordot(scores_tu, probs, axes=([1], [0]))
            share = selected[take] + (frac if stochastic else 0.0)
            for ti, tr in enumerate(take):
                sz = (w[tr] ** 2) * share[ti]
                diff = scores_tu[ti] - mean_t[ti]
                extra += sz * ((diff * probs[:, None]).T @ diff)
    return extra, added


# ── GLM Definition Oracle ────────────────────────────────────────────────────


def _glm_link_inv_deriv_var(family: str, link: str, eta: np.ndarray, theta: float | None = None):
    if link == "identity":
        mu, d = eta, np.ones_like(eta)
    elif link == "logit":
        mu = 1.0 / (1.0 + np.exp(-eta))
        d = mu * (1.0 - mu)
    elif link == "probit":
        mu = stats.norm.cdf(eta)
        d = np.maximum(stats.norm.pdf(eta), np.finfo(float).eps)
    elif link == "log":
        mu = np.exp(np.clip(eta, -30.0, 30.0))
        d = mu
    elif link == "inverse":
        mu = 1.0 / eta
        d = -(mu**2)
    else:
        raise ValueError(f"unsupported test link {link}")

    if family == "gaussian":
        v = np.ones_like(mu)
    elif family == "binomial":
        v = mu * (1.0 - mu)
    elif family == "poisson":
        v = mu
    elif family == "gamma":
        v = mu**2
    elif family == "negative_binomial":
        assert theta is not None
        v = mu + (mu**2) / theta
    else:
        raise ValueError(f"unsupported test family {family}")
    return mu, d, np.maximum(v, 1e-12)


def _glm_oracle_cov(
    sample,
    fit,
    frame,
    imputers,
    *,
    y_fn,
    x_fn,
    offset_fn=None,
    active_fn=None,
    fpc_frac: float | None = None,
    poststrat_col: str | None = None,
):
    """Exact Taylor sandwich covariance for `fit` from finite differences of estimating scores."""
    w = frame["w"].to_numpy().astype(float)
    rows = {c: frame[c].to_numpy() for c in frame.columns}
    rows |= {col: sample.data[f"{col}_imp"].to_numpy() for col in imputers}
    beta = np.array([c.est for c in fit.coefs], dtype=float)
    fam, lnk, theta = (
        fit.family,
        fit.link,
        (fit.stats.theta if fit.family == "negative_binomial" else None),
    )

    def eval_score(r):
        xmat = x_fn(r)
        yv = y_fn(r).astype(float)
        off = offset_fn(r).astype(float) if offset_fn is not None else np.zeros(len(yv))
        act = active_fn(r).astype(bool) if active_fn is not None else np.ones(len(yv), dtype=bool)
        eta = xmat @ beta + off
        mu, d, v = _glm_link_inv_deriv_var(fam, lnk, eta, theta)
        sc = np.where(act, (yv - mu) * d / v, 0.0)
        return sc[:, None] * xmat

    # Fisher bread at converged beta.
    x0 = x_fn(rows)
    off0 = offset_fn(rows).astype(float) if offset_fn is not None else np.zeros(len(w))
    act0 = (
        active_fn(rows).astype(bool) if active_fn is not None else np.ones(len(w), dtype=bool)
    ) & (w > 0)
    _, d0, v0 = _glm_link_inv_deriv_var(fam, lnk, x0 @ beta + off0, theta)
    info = (x0 * (w * act0 * (d0**2) / v0)[:, None]).T @ x0
    bread = np.linalg.inv(info)

    own = w[:, None] * eval_score(rows)
    if fpc_frac is not None:
        extra, added = _fpc_extra(frame, rows, w, imputers, eval_score, fpc_frac)
        total_scores = own + added
        meat = (1.0 - fpc_frac) * _between_cov(total_scores, frame) + extra
    else:
        added = _added_vector_scores(frame, rows, w, imputers, eval_score)
        total_scores = own + added
        if poststrat_col is not None:
            cell = frame[poststrat_col].to_numpy()
            w_cell = np.bincount(cell, w)[cell]
            swept = total_scores.copy()
            for j in range(total_scores.shape[1]):
                swept[:, j] -= (w / w_cell) * np.bincount(cell, total_scores[:, j])[cell]
            total_scores = swept
        meat = _between_cov(total_scores, frame)
    return bread @ meat @ bread.T


# ── GLM Tests ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("imputer", IMPUTERS)
def test_glm_imputed_outcome_continuous(imputer):
    sample = _impute(_sample(), y=IMPUTERS[imputer])
    fit = sample.glm.continuous("y", x=["x", svy.Cat("g")])
    expected = _glm_oracle_cov(
        sample,
        fit,
        DATA,
        {"y": IMPUTERS[imputer]},
        y_fn=lambda r: r["y"],
        x_fn=lambda r: np.column_stack([np.ones(len(r["x"])), r["x"], r["g"] == 2, r["g"] == 3]),
    )
    assert fit.variance == "Taylor + imputation"
    np.testing.assert_allclose(fit.covariance, expected, rtol=1e-7)
    assert [c.se for c in fit.coefs] == pytest.approx(np.sqrt(np.diag(expected)), rel=1e-7)


@pytest.mark.parametrize("imputer", IMPUTERS)
def test_glm_imputed_predictor_continuous(imputer):
    sample = _impute(_sample(), y=IMPUTERS[imputer])
    fit = sample.glm.continuous("x", x=["y", svy.Cat("g")])
    expected = _glm_oracle_cov(
        sample,
        fit,
        DATA,
        {"y": IMPUTERS[imputer]},
        y_fn=lambda r: r["x"],
        x_fn=lambda r: np.column_stack([np.ones(len(r["x"])), r["y"], r["g"] == 2, r["g"] == 3]),
    )
    assert fit.variance == "Taylor + imputation"
    np.testing.assert_allclose(fit.covariance, expected, rtol=1e-7)


@pytest.mark.parametrize("imputer", IMPUTERS)
@pytest.mark.parametrize(
    ("call", "y_col"),
    [
        (lambda g: g.binary("bin", x=["y"], link="logit", tol=1e-12), "bin"),
        (lambda g: g.binary("bin", x=["y"], link="probit", tol=1e-12), "bin"),
        (lambda g: g.count("k", x=["y"], family="poisson", tol=1e-12), "k"),
        (lambda g: g.count("k", x=["y"], family="negative_binomial", theta=2.0, tol=1e-12), "k"),
        (lambda g: g.continuous("x", x=["y"], family="gamma", link="log", tol=1e-12), "x"),
    ],
    ids=["logit", "probit", "poisson", "nb_known_theta", "gamma_log"],
)
def test_glm_nonlinear_families_with_imputed_predictor(imputer, call, y_col):
    # Scale y so exp(eta) stays moderate across links.
    frame = DATA.with_columns(y=pl.col("y") / 10.0)
    sample = _impute(_sample(frame), y=IMPUTERS[imputer])
    fit = call(sample.glm)
    expected = _glm_oracle_cov(
        sample,
        fit,
        frame,
        {"y": IMPUTERS[imputer]},
        y_fn=lambda r, yc=y_col: r[yc],
        x_fn=lambda r: np.column_stack([np.ones(len(r["y"])), r["y"]]),
    )
    assert fit.variance == "Taylor + imputation"
    np.testing.assert_allclose(fit.covariance, expected, rtol=1e-6)


@pytest.mark.parametrize(
    ("call", "frame_mod", "y_col"),
    [
        (
            lambda g: g.continuous("y", x=["x"], family="gamma", link="log", tol=1e-12),
            lambda d: d,
            "y",
        ),
        (
            lambda g: g.binary("y", x=["x"], tol=1e-12),
            lambda d: d.with_columns(y=(pl.col("y") > 22).cast(pl.Float64)),
            "y",
        ),
        (
            lambda g: g.count("y", x=["x"], family="poisson", tol=1e-12),
            lambda d: d.with_columns(y=(pl.col("y") / 5).floor()),
            "y",
        ),
        (
            lambda g: g.count("y", x=["x"], family="negative_binomial", theta=3.0, tol=1e-12),
            lambda d: d.with_columns(y=(pl.col("y") / 5).floor()),
            "y",
        ),
    ],
    ids=["gamma_outcome", "binomial_outcome", "poisson_outcome", "nb_outcome"],
)
def test_glm_nonlinear_imputed_outcome(call, frame_mod, y_col):
    frame = frame_mod(DATA)
    sample = _impute(_sample(frame), y=HOTDECK)
    fit = call(sample.glm)
    expected = _glm_oracle_cov(
        sample,
        fit,
        frame,
        {"y": HOTDECK},
        y_fn=lambda r, yc=y_col: r[yc],
        x_fn=lambda r: np.column_stack([np.ones(len(r["x"])), r["x"]]),
    )
    np.testing.assert_allclose(fit.covariance, expected, rtol=1e-6)


@pytest.mark.parametrize("imputer", ["mean", "regression", "random", "hotdeck"])
def test_glm_imputed_cross_and_offset(imputer):
    frame = DATA.with_columns(y=pl.col("y") / 10.0)
    sample = _impute(_sample(frame), y=IMPUTERS[imputer])

    # Cross(y, Cat("g")) in Gaussian.
    fit_cross = sample.glm.continuous("x", x=["y", svy.Cat("g"), svy.Cross("y", svy.Cat("g"))])
    exp_cross = _glm_oracle_cov(
        sample,
        fit_cross,
        frame,
        {"y": IMPUTERS[imputer]},
        y_fn=lambda r: r["x"],
        x_fn=lambda r: np.column_stack(
            [
                np.ones(len(r["x"])),
                r["y"],
                r["g"] == 2,
                r["g"] == 3,
                r["y"] * (r["g"] == 2),
                r["y"] * (r["g"] == 3),
            ]
        ),
    )
    np.testing.assert_allclose(fit_cross.covariance, exp_cross, rtol=1e-6)

    # Offset in Poisson count model.
    fit_off = sample.glm.count("k", x=["x"], offset="y", tol=1e-12)
    exp_off = _glm_oracle_cov(
        sample,
        fit_off,
        frame,
        {"y": IMPUTERS[imputer]},
        y_fn=lambda r: r["k"],
        x_fn=lambda r: np.column_stack([np.ones(len(r["x"])), r["x"]]),
        offset_fn=lambda r: r["y"],
    )
    np.testing.assert_allclose(fit_off.covariance, exp_off, rtol=1e-6)


def test_glm_hotdeck_cat_cross_where_and_combined():
    sample = _impute(_sample(), e=HOTDECK2, y=HOTDECK)

    # Imputed Cat("e") + Cross(Cat("e"), "x") in Gaussian.
    fit_cat = sample.glm.continuous("x", x=[svy.Cat("e")])
    exp_cat = _glm_oracle_cov(
        sample,
        fit_cat,
        DATA,
        {"e": HOTDECK2},
        y_fn=lambda r: r["x"],
        x_fn=lambda r: np.column_stack([np.ones(len(r["x"])), r["e"] == 2, r["e"] == 3]),
    )
    np.testing.assert_allclose(fit_cat.covariance, exp_cat, rtol=1e-7)

    # Hotdeck where-only (Route 3).
    fit_where = sample.glm.continuous("x", x=[svy.Cat("g")], where=svy.col("y") > 20)
    exp_where = _glm_oracle_cov(
        sample,
        fit_where,
        DATA,
        {"y": HOTDECK},
        y_fn=lambda r: r["x"],
        x_fn=lambda r: np.column_stack([np.ones(len(r["x"])), r["g"] == 2, r["g"] == 3]),
        active_fn=lambda r: r["y"] > 20,
    )
    np.testing.assert_allclose(fit_where.covariance, exp_where, rtol=1e-7)

    # Hotdeck where= combined with predictor role (Route 4).
    fit_both = sample.glm.binary("bin", x=["y"], where=svy.col("y") > 18, tol=1e-12)
    exp_both = _glm_oracle_cov(
        sample,
        fit_both,
        DATA,
        {"y": HOTDECK},
        y_fn=lambda r: r["bin"],
        x_fn=lambda r: np.column_stack([np.ones(len(r["y"])), r["y"]]),
        active_fn=lambda r: r["y"] > 18,
    )
    np.testing.assert_allclose(fit_both.covariance, exp_both, rtol=1e-6)

    # Two independent imputed variables: regression y + hotdeck Cat("e").
    sample2 = _impute(_sample(), y=IMPUTERS["regression"], e=HOTDECK2)
    fit_two = sample2.glm.continuous("y", x=["x", svy.Cat("e")])
    exp_two = _glm_oracle_cov(
        sample2,
        fit_two,
        DATA,
        {"y": IMPUTERS["regression"], "e": HOTDECK2},
        y_fn=lambda r: r["y"],
        x_fn=lambda r: np.column_stack([np.ones(len(r["x"])), r["x"], r["e"] == 2, r["e"] == 3]),
    )
    np.testing.assert_allclose(fit_two.covariance, exp_two, rtol=1e-7)


def test_glm_drop_nulls_preserves_donor_weights():
    frame = DATA.with_columns(z=pl.when(pl.col("x") > 6).then(pl.col("x")))
    sample = _impute(_sample(frame), y=HOTDECK)
    fit = sample.glm.continuous("y", x=["z"], drop_nulls=True)
    expected = _glm_oracle_cov(
        sample,
        fit,
        frame,
        {"y": HOTDECK},
        y_fn=lambda r: r["y"],
        x_fn=lambda r: np.column_stack(
            [np.ones(len(r["x"])), np.nan_to_num(r["z"].astype(float))]
        ),
        active_fn=lambda r: r["x"] > 6,
    )
    np.testing.assert_allclose(fit.covariance, expected, rtol=1e-7)


@pytest.mark.parametrize("imputer", ["mean", "ratio", "random", "hotdeck"])
@pytest.mark.parametrize("role", ["outcome", "predictor", "logit_predictor"])
def test_glm_fpc_v2(imputer, role):
    frame = DATA.with_columns(N=9, y=pl.col("y") / 10.0)
    sample = _impute(_sample(frame, pop_size="N"), y=IMPUTERS[imputer])
    if role == "outcome":
        fit = sample.glm.continuous("y", x=["x"])
        y_col, x_col = "y", "x"
    elif role == "predictor":
        fit = sample.glm.continuous("x", x=["y"])
        y_col, x_col = "x", "y"
    else:
        fit = sample.glm.binary("bin", x=["y"], tol=1e-12)
        y_col, x_col = "bin", "y"
    expected = _glm_oracle_cov(
        sample,
        fit,
        frame,
        {"y": IMPUTERS[imputer]},
        y_fn=lambda r, yc=y_col: r[yc],
        x_fn=lambda r, xc=x_col: np.column_stack([np.ones(len(r["x"])), r[xc]]),
        fpc_frac=4.0 / 9.0,
    )
    np.testing.assert_allclose(fit.covariance, expected, rtol=1e-6)


def test_glm_fpc_cat_and_where():
    frame = DATA.with_columns(N=9)
    sample = _impute(_sample(frame, pop_size="N"), e=HOTDECK2, y=HOTDECK)
    fit_cat = sample.glm.continuous("x", x=[svy.Cat("e")])
    exp_cat = _glm_oracle_cov(
        sample,
        fit_cat,
        frame,
        {"e": HOTDECK2},
        y_fn=lambda r: r["x"],
        x_fn=lambda r: np.column_stack([np.ones(len(r["x"])), r["e"] == 2, r["e"] == 3]),
        fpc_frac=4.0 / 9.0,
    )
    np.testing.assert_allclose(fit_cat.covariance, exp_cat, rtol=1e-6)

    fit_where = sample.glm.continuous("x", x=[svy.Cat("g")], where=svy.col("y") > 20)
    exp_where = _glm_oracle_cov(
        sample,
        fit_where,
        frame,
        {"y": HOTDECK},
        y_fn=lambda r: r["x"],
        x_fn=lambda r: np.column_stack([np.ones(len(r["x"])), r["g"] == 2, r["g"] == 3]),
        active_fn=lambda r: r["y"] > 20,
        fpc_frac=4.0 / 9.0,
    )
    np.testing.assert_allclose(fit_where.covariance, exp_where, rtol=1e-6)


def test_glm_poststratified_weights():
    sample = _sample().weighting.poststratify({0: 500, 1: 400}, cells="sex", wgt_name="w2")
    frame = DATA.with_columns(w=sample.data["w2"])
    sample = _impute(sample, y=HOTDECK)
    fit = sample.glm.continuous("y", x=["x"])
    expected = _glm_oracle_cov(
        sample,
        fit,
        frame,
        {"y": HOTDECK},
        y_fn=lambda r: r["y"],
        x_fn=lambda r: np.column_stack([np.ones(len(r["x"])), r["x"]]),
        poststrat_col="sex",
    )
    np.testing.assert_allclose(fit.covariance, expected, rtol=1e-7)


def test_glm_downstream_predict_margins_term_test():
    sample = _impute(_sample(), y=IMPUTERS["regression"])
    fit = sample.glm.continuous("y", x=["x", svy.Cat("g")])
    plain = sample.glm.continuous("y_imp", x=["x", svy.Cat("g")])
    pred = fit.predict(DATA.head(5))
    pred_plain = plain.predict(DATA.head(5))
    np.testing.assert_allclose(pred.est, pred_plain.est, rtol=1e-12)
    assert np.all(pred.se > pred_plain.se)
    m_imp = fit.margins(at={"g": None})
    m_plain = plain.margins(at={"g": None})
    np.testing.assert_allclose(m_imp.est, m_plain.est, rtol=1e-12)
    assert np.all(m_imp.se > m_plain.se)
    tt = fit.term_test("x")
    tt_plain = plain.term_test("x")
    assert tt.value < tt_plain.value


@pytest.mark.parametrize(
    ("call", "scale_y"),
    [
        (lambda g: g.continuous("x", x=["y"], tol=1e-12), 1.0),
        (lambda g: g.binary("bin", x=["y"], link="logit", tol=1e-12), 10.0),
        (lambda g: g.count("k", x=["y"], family="poisson", tol=1e-12), 10.0),
    ],
    ids=["gaussian_identity", "binomial_logit", "poisson_log"],
)
def test_glm_canonical_links_match_full_irls_finite_difference(call, scale_y):
    """Canonical links: Fisher bread equals observed Hessian, so full-IRLS weight perturbation matches."""
    frame = DATA.with_columns(y=pl.col("y") / scale_y)
    how = IMPUTERS["mean"]
    sample = _impute(_sample(frame), y=how)
    fit = call(sample.glm)

    w0 = frame["w"].to_numpy().astype(float)
    y_raw = frame["y"].to_numpy()
    taker = frame["y"].is_null().to_numpy()
    g_arr = frame["g"].to_numpy()
    n = len(w0)
    k_p = len(fit.coefs)

    def fit_at(weights_arr):
        y_filled = y_raw.copy()
        for c in (1, 2, 3):
            give = (~taker) & (g_arr == c)
            take = taker & (g_arr == c)
            y_filled[take] = np.average(y_raw[give], weights=weights_arr[give])
        df_w = frame.with_columns(pl.Series("y", y_filled), pl.Series("w", weights_arr))
        s_w = svy.Sample(df_w, svy.Design(wgt="w"))
        f_w = call(s_w.glm)
        return np.array([c.est for c in f_w.coefs])

    # Every row's total influence w_i * d(beta)/dw_i via central finite difference.
    infl = np.zeros((n, k_p))
    eps = 1e-5
    for i in range(n):
        wp = w0.copy()
        wm = w0.copy()
        wp[i] += eps * w0[i]
        wm[i] -= eps * w0[i]
        infl[i] = (fit_at(wp) - fit_at(wm)) / (2.0 * eps)

    expected = _between_cov(infl, frame)
    np.testing.assert_allclose(fit.covariance, expected, rtol=1e-5)


@pytest.mark.parametrize("rule", ["center", "skip", "self_representing"])
def test_singletons_in_glm_and_categorical(rule):
    one_psu = DATA.with_columns(st=pl.when(pl.col("psu") == 1).then(9).otherwise("st"))
    sample = _impute(_sample(one_psu, singleton=rule), y=IMPUTERS["mean"], e=HOTDECK2)
    fit = sample.glm.continuous("y", x=["x"])
    assert fit.variance == "Taylor + imputation"
    assert all(np.isfinite(c.se) and c.se > 0 for c in fit.coefs)
    assert sample.categorical.ttest("y", group="bin", by="g").tests[0].se > 0
    assert sample.categorical.tabulate("e", "bin").stats.f.value > 0
    assert sample.categorical.ranktest("x", group="e").tests[0].f > 0


# ── Categorical: Tables ──────────────────────────────────────────────────────


def test_tabulate_two_way_and_rao_scott():
    sample = _impute(_sample(), e=HOTDECK2, two=HOTDECK2)
    table = sample.categorical.tabulate("e", "bin")
    assert table.variance == "Taylor + imputation"

    w = DATA["w"].to_numpy().astype(float)
    rows = {c: DATA[c].to_numpy() for c in DATA.columns}
    rows["e"] = sample.data["e_imp"].to_numpy()
    grid = [(r, c) for r in (1, 2, 3) for c in (0, 1)]
    total_w = w.sum()
    shares = np.array([w[(rows["e"] == r) & (rows["bin"] == c)].sum() / total_w for r, c in grid])

    def eval_cell_totals(rd):
        return np.column_stack([(rd["e"] == r) & (rd["bin"] == c) for r, c in grid]).astype(float)

    own = w[:, None] * eval_cell_totals(rows)
    added = _added_vector_scores(DATA, rows, w, {"e": HOTDECK2}, eval_cell_totals)
    cov_tot = _between_cov(own + added, DATA)
    jac = (np.eye(len(grid)) - shares[:, None]) / total_w
    cov_prop = jac @ cov_tot @ jac.T

    cells = sorted(table.estimates, key=lambda c: (int(c.row), int(c.col)))
    assert [c.se for c in cells] == pytest.approx(np.sqrt(np.diag(cov_prop)), rel=1e-7)

    # Count units match cov_tot directly.
    counts = sample.categorical.tabulate("e", "bin", units="count")
    c_cells = sorted(counts.estimates, key=lambda c: (int(c.row), int(c.col)))
    assert [c.se for c in c_cells] == pytest.approx(np.sqrt(np.diag(cov_tot)), rel=1e-7)

    # Percent and count_total scale linearly.
    pct = sorted(
        sample.categorical.tabulate("e", "bin", units="percent").estimates,
        key=lambda c: (int(c.row), int(c.col)),
    )
    assert [c.se / 100.0 for c in pct] == pytest.approx([c.se for c in cells], rel=1e-12)

    # Rao-Scott F differs from completed column's ordinary Taylor (reflects imputation covariance).
    plain_table = sample.categorical.tabulate("e_imp", "bin")
    assert table.stats.chisq.value == pytest.approx(plain_table.stats.chisq.value, rel=1e-12)
    assert table.stats.f.value != plain_table.stats.f.value
    assert table.stats.f.p_value != plain_table.stats.f.p_value


def test_tabulate_one_way_share_of_and_where():
    sample = _impute(_sample(), e=HOTDECK2, two=HOTDECK2)

    # 1-way table matches estimation.prop.
    t1 = sample.categorical.tabulate("e", where=svy.col("two") == 0)
    p1 = sample.estimation.prop("e", where=svy.col("two") == 0)
    assert t1.variance == "Taylor + imputation"
    assert [c.se for c in t1.estimates] == pytest.approx([p.se for p in p1.estimates], rel=1e-12)

    # share_of="row" and "col" match estimation.prop(..., by=...).
    for share_of in ("row", "col"):
        tbl = sample.categorical.tabulate("e", "two", share_of=share_of, units="percent")
        y, by = ("two", "e") if share_of == "row" else ("e", "two")
        props = {
            (str(p.y_level), str(p.by_level[0])): (100 * p.est, 100 * p.se)
            for p in sample.estimation.prop(y, by=by).estimates
        }
        for c in tbl.estimates:
            key = (c.col, c.row) if share_of == "row" else (c.row, c.col)
            assert (c.est, c.se) == pytest.approx(props[key], rel=1e-12)


# ── Categorical: T-test ──────────────────────────────────────────────────────


@pytest.mark.parametrize("imputer", IMPUTERS)
def test_ttest_two_sample_and_one_sample(imputer):
    sample = _impute(_sample(), y=IMPUTERS[imputer])
    w = DATA["w"].to_numpy().astype(float)
    rows = {c: DATA[c].to_numpy() for c in DATA.columns}
    rows["y"] = sample.data["y_imp"].to_numpy()

    # Two-sample ttest.
    res = sample.categorical.ttest("y", group="bin")
    assert res.variance == "Taylor + imputation"
    w0 = w[rows["bin"] == 0].sum()
    w1 = w[rows["bin"] == 1].sum()
    m0 = (w[rows["bin"] == 0] * rows["y"][rows["bin"] == 0]).sum() / w0
    m1 = (w[rows["bin"] == 1] * rows["y"][rows["bin"] == 1]).sum() / w1

    def eval_means(rd):
        g0 = (rd["bin"] == 0).astype(float)
        g1 = (rd["bin"] == 1).astype(float)
        return np.column_stack([g0 * (rd["y"] - m0) / w0, g1 * (rd["y"] - m1) / w1])

    own = w[:, None] * eval_means(rows)
    added = _added_vector_scores(DATA, rows, w, {"y": IMPUTERS[imputer]}, eval_means)
    cov = _between_cov(own + added, DATA)
    assert [e.se for e in res.estimates] == pytest.approx(np.sqrt(np.diag(cov)), rel=1e-7)
    diff_se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    assert res.tests[0].se == pytest.approx(diff_se, rel=1e-7)

    # One-sample ttest matches estimation.mean SE.
    one = sample.categorical.ttest("y", mean_h0=20.0)
    mean_se = sample.estimation.mean("y").estimates[0].se
    assert one.estimates[0].se == pytest.approx(mean_se, rel=1e-12)
    assert one.tests[0].se == pytest.approx(mean_se, rel=1e-12)

    # Paired ttest (y - x).
    paired = sample.categorical.ttest("y", y_pair="x")
    diff_est = paired.estimates[0].est
    tot_w = w.sum()

    def eval_paired(rd):
        return ((rd["y"] - rd["x"] - diff_est) / tot_w)[:, None]

    own_p = w[:, None] * eval_paired(rows)
    added_p = _added_vector_scores(DATA, rows, w, {"y": IMPUTERS[imputer]}, eval_paired)
    se_p = np.sqrt(_between_cov(own_p + added_p, DATA)[0, 0])
    assert paired.tests[0].se == pytest.approx(se_p, rel=1e-7)


def test_ttest_imputed_by_group_and_where():
    sample = _impute(_sample(), e=HOTDECK2, y=HOTDECK)
    res = sample.categorical.ttest("x", group="bin", by="e", where=svy.col("e") < 3)
    assert res.variance == "Taylor + imputation"
    w = DATA["w"].to_numpy().astype(float)
    rows = {c: DATA[c].to_numpy() for c in DATA.columns}
    rows["e"] = sample.data["e_imp"].to_numpy()

    slots = [(e_lv, b_lv) for e_lv in (1, 2) for b_lv in (0, 1)]
    ws = [w[(rows["e"] == ev) & (rows["bin"] == bv)].sum() for ev, bv in slots]
    ms = [
        (
            w[(rows["e"] == ev) & (rows["bin"] == bv)]
            * rows["x"][(rows["e"] == ev) & (rows["bin"] == bv)]
        ).sum()
        / ws[i]
        for i, (ev, bv) in enumerate(slots)
    ]

    def eval_slots(rd):
        return np.column_stack(
            [
                ((rd["e"] == ev) & (rd["bin"] == bv)).astype(float) * (rd["x"] - ms[i]) / ws[i]
                for i, (ev, bv) in enumerate(slots)
            ]
        )

    own = w[:, None] * eval_slots(rows)
    added = _added_vector_scores(DATA, rows, w, {"e": HOTDECK2}, eval_slots)
    cov = _between_cov(own + added, DATA)
    assert [e.se for e in res.estimates] == pytest.approx(np.sqrt(np.diag(cov)), rel=1e-7)
    for t_idx, test in enumerate(res.tests):
        a, b = 2 * t_idx, 2 * t_idx + 1
        assert test.se == pytest.approx(np.sqrt(cov[a, a] + cov[b, b] - 2 * cov[a, b]), rel=1e-7)


# ── Categorical: Rank test ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("score_kw", "group_col"),
    [
        ({"score": "kruskal-wallis"}, "bin"),
        ({"score": "vander-waerden"}, "bin"),
        ({"score": "median"}, "bin"),
        ({"score_fn": lambda r, n: (r / n) ** 2}, "bin"),
        ({"score": "kruskal-wallis"}, "k"),
    ],
    ids=["kw_2", "vdw_2", "median_2", "custom_2", "kw_k"],
)
def test_ranktest_hotdeck_y_and_group(score_kw, group_col):
    from svy.categorical._reimputed import _MidRanks, _score

    sample = _impute(_sample(), y=HOTDECK, e=HOTDECK2)
    res = sample.categorical.ranktest("y", group=group_col, **score_kw)
    assert res.variance == "Taylor + imputation"

    w = DATA["w"].to_numpy().astype(float)
    rows = {c: DATA[c].to_numpy() for c in DATA.columns}
    rows["y"] = sample.data["y_imp"].to_numpy()
    ranks = _MidRanks(pl.DataFrame({"v": rows["y"], "w": w}))
    sc_fn = _score(res, score_kw)
    levels = list(res.tests[0].levels)
    r_base = np.asarray(sc_fn(ranks(rows["y"]), ranks.total), dtype=float)
    ws = [w[rows[group_col] == lv].sum() for lv in levels]
    ms = [
        (w[rows[group_col] == lv] * r_base[rows[group_col] == lv]).sum() / ws[i]
        for i, lv in enumerate(levels)
    ]

    def eval_rank_means(rd):
        rs_val = np.asarray(sc_fn(ranks(rd["y"]), ranks.total), dtype=float)
        return np.column_stack(
            [
                (rd[group_col] == lv).astype(float) * (rs_val - ms[i]) / ws[i]
                for i, lv in enumerate(levels)
            ]
        )

    own = w[:, None] * eval_rank_means(rows)
    added = _added_vector_scores(DATA, rows, w, {"y": HOTDECK}, eval_rank_means)
    cov = _between_cov(own + added, DATA)
    g_cnt = len(levels)
    contrast = np.hstack([-np.ones((g_cnt - 1, 1)), np.eye(g_cnt - 1)])
    cov_eff = contrast @ cov @ contrast.T
    if g_cnt == 2:
        assert res.tests[0].se == pytest.approx(np.sqrt(cov_eff[0, 0]), rel=1e-7)
    else:
        eff = np.array(ms[1:]) - ms[0]
        expected_f = float(eff @ np.linalg.solve(cov_eff, eff)) / (g_cnt - 1)
        assert res.tests[0].f == pytest.approx(expected_f, rel=1e-7)


def test_ranktest_hotdeck_group_and_by():
    sample = _impute(_sample(), e=HOTDECK2)
    res = sample.categorical.ranktest("x", group="e", by="sex")
    plain = sample.categorical.ranktest("x", group="e_imp", by="sex")
    assert res.variance == "Taylor + imputation"
    assert len(res.tests) == len(plain.tests) == 2
    for t_imp, t_plain in zip(res.tests, plain.tests, strict=True):
        assert t_imp.f != t_plain.f
        assert np.isfinite(t_imp.f) and np.isfinite(t_imp.p_value)


# ── Invariants & Edge Cases ──────────────────────────────────────────────────


def test_nothing_missing_matches_ordinary_taylor():
    frame = DATA.with_columns(
        y=pl.col("y").fill_null(22.0),
        e=pl.col("e").fill_null(1),
        N=9,
    )
    for pop_size in (None, "N"):
        base = _sample(frame, pop_size=pop_size)
        imp = _impute(base, y=IMPUTERS["regression"], e=HOTDECK2)

        # GLM
        f_imp = imp.glm.continuous("y", x=["x", svy.Cat("e")])
        f_ord = base.glm.continuous("y", x=["x", svy.Cat("e")])
        assert f_imp.variance == "Taylor + imputation"
        np.testing.assert_allclose(f_imp.covariance, f_ord.covariance, rtol=1e-11)

        # Tabulate
        t_imp = imp.categorical.tabulate("e", "bin")
        t_ord = base.categorical.tabulate("e", "bin")
        assert [c.se for c in t_imp.estimates] == pytest.approx(
            [c.se for c in t_ord.estimates], rel=1e-11
        )
        assert t_imp.stats.f.value == pytest.approx(t_ord.stats.f.value, rel=1e-11)

        # T-test
        tt_imp = imp.categorical.ttest("y", group="bin", by="e")
        tt_ord = base.categorical.ttest("y", group="bin", by="e")
        assert [t.se for t in tt_imp.tests] == pytest.approx(
            [t.se for t in tt_ord.tests], rel=1e-11
        )

        # Rank test (hotdeck y + hotdeck e)
        imp_hd = _impute(base, y=HOTDECK, e=HOTDECK2)
        rk_imp = imp_hd.categorical.ranktest("y", group="e", by="sex")
        rk_ord = base.categorical.ranktest("y", group="e", by="sex")
        assert [t.f for t in rk_imp.tests] == pytest.approx([t.f for t in rk_ord.tests], rel=1e-11)


def test_weight_scale_invariance():
    scaled = DATA.with_columns(w=pl.col("w") * 10.0)
    s1 = _impute(_sample(DATA), y=IMPUTERS["mean"], e=HOTDECK2)
    s10 = _impute(_sample(scaled), y=IMPUTERS["mean"], e=HOTDECK2)

    np.testing.assert_allclose(
        s1.glm.continuous("y", x=["x"]).covariance,
        s10.glm.continuous("y", x=["x"]).covariance,
        rtol=1e-11,
    )
    assert [c.se for c in s1.categorical.tabulate("e", "bin").estimates] == pytest.approx(
        [c.se for c in s10.categorical.tabulate("e", "bin").estimates], rel=1e-11
    )
    assert s1.categorical.ttest("y", group="bin").tests[0].se == pytest.approx(
        s10.categorical.ttest("y", group="bin").tests[0].se, rel=1e-11
    )
    assert s1.categorical.ranktest("x", group="e").tests[0].f == pytest.approx(
        s10.categorical.ranktest("x", group="e").tests[0].f, rel=1e-11
    )


def test_unweighted_and_no_strata_designs():
    for design_kw in ({}, {"wgt": "w"}):
        frame = DATA if design_kw else DATA.with_columns(w=1.0)
        sample = _impute(
            svy.Sample(frame, svy.Design(**design_kw)), y=IMPUTERS["mean"], e=HOTDECK2
        )
        fit = sample.glm.continuous("y", x=["x"])
        assert fit.variance == "Taylor + imputation"
        assert all(np.isfinite(c.se) and c.se > 0 for c in fit.coefs)
        assert sample.categorical.ttest("y", group="bin").tests[0].se > 0
        assert sample.categorical.tabulate("e", "bin").stats.f.value > 0


# ── Refusals ─────────────────────────────────────────────────────────────────


def _chained_sample():
    return _impute(_sample(), e=HOTDECK2, y={"method": "regression", "x": ["x", svy.Cat("e")]})


def _model_sample():
    frame = DATA.with_columns(k_imp_col=pl.col("y").round())
    return _impute(_sample(frame), y=IMPUTERS["random"], k_imp_col=IMPUTERS["mean"])


REFUSED = {
    "glm_chained": (
        _chained_sample,
        lambda s: s.glm.continuous("y", x=["x"]),
        "from another imputed",
    ),
    "glm_knn": (
        lambda: _impute(_sample(), y={"method": "knn", "x": "x", "rng": 1}),
        lambda s: s.glm.continuous("y", x=["x"]),
        "k-nearest-neighbour",
    ),
    "ttest_knn": (
        lambda: _impute(_sample(), y={"method": "knn", "x": "x", "rng": 1}),
        lambda s: s.categorical.ttest("y", group="bin"),
        "k-nearest-neighbour",
    ),
    "tabulate_knn": (
        lambda: _impute(_sample(), e={"method": "knn", "x": "x", "rng": 1}),
        lambda s: s.categorical.tabulate("e", "bin"),
        "k-nearest-neighbour",
    ),
    "glm_ordinal": (
        lambda: _impute(_sample(), y=IMPUTERS["mean"]),
        lambda s: s.glm.ordinal("k", x=["y"]),
        "'y' was imputed",
    ),
    "glm_multinomial": (
        lambda: _impute(_sample(), y=IMPUTERS["mean"]),
        lambda s: s.glm.multinomial("k", x=["y"]),
        "'y' was imputed",
    ),
    "glm_nb_unknown_theta": (
        lambda: _impute(_sample(), y=IMPUTERS["mean"]),
        lambda s: s.glm.count("k", x=["y"], family="negative_binomial"),
        "dispersion is estimated",
    ),
    "glm_model_where": (
        _model_sample,
        lambda s: s.glm.continuous("x", x=["g"], where=svy.col("y") > 20),
        "from a model and defines a domain",
    ),
    "glm_model_cat": (
        _model_sample,
        lambda s: s.glm.continuous("x", x=[svy.Cat("k_imp_col")]),
        "categorical predictor",
    ),
    "glm_relative_where": (
        lambda: _impute(_sample(), y=HOTDECK),
        lambda s: s.glm.continuous("x", x=["g"], where=pl.col("y") > pl.col("y").mean()),
        "where= compares it with other rows",
    ),
    "tabulate_chained": (
        _chained_sample,
        lambda s: s.categorical.tabulate("e", where=svy.col("y") > 20),
        "from another imputed",
    ),
    "tabulate_model": (
        _model_sample,
        lambda s: s.categorical.tabulate("k_imp_col", "bin"),
        "from a model, and this is a table",
    ),
    "tabulate_model_where": (
        _model_sample,
        lambda s: s.categorical.tabulate("bin", where=svy.col("y") > 20),
        "from a model and defines a domain",
    ),
    "ttest_chained": (
        _chained_sample,
        lambda s: s.categorical.ttest("y", group="bin"),
        "from another imputed",
    ),
    "ttest_model_where": (
        _model_sample,
        lambda s: s.categorical.ttest("x", group="bin", where=svy.col("y") > 20),
        "from a model and defines a domain",
    ),
    "ranktest_model_y": (
        _model_sample,
        lambda s: s.categorical.ranktest("y", group="bin"),
        "from a model, and this is a rank test",
    ),
    "ranktest_chained": (
        _chained_sample,
        lambda s: s.categorical.ranktest("y", group="bin"),
        "from another imputed",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_taylor_refusals(case):
    make_sample, call, pattern = REFUSED[case]
    sample = make_sample()
    with pytest.raises(DataError, match=pattern) as err:
        call(sample)
    assert err.value.code == "IMPUTATION_NEEDS_REPLICATION"
    for way_out in ('method="replication"', "n_imputations=5"):
        assert way_out in err.value.hint
