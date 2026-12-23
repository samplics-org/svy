"""Fay-Herriot with log, arcsin and logit transformations of the direct estimates.

References: tests/svy_sae/data/emdi_fh_transformations*.R (emdi 2.2.3 at the exact
sigma_u^2; where emdi is unusable or differs on purpose, the bias-corrected
back-transform and its analytical MSE computed in R from emdi's fit).
"""

import warnings

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scipy import integrate, special, stats

from svy.errors import ModelError, ModelWarning, UsageError
from svy_sae import ArcsinTransform, AreaLevel, LogitTransform, LogTransform
from svy_sae.kernels.area.mse_transformed import _logit_terms, estimate_mse_transformed
from svy_sae.kernels.area.scale import expected_inverse


DATA_DIR = Path(__file__).parents[1] / "data"
MEAN = dict(y="Mean", x=["cash", "self_empl"], variance="Var_Mean")
RATE = dict(y="MTMED", x=["age_ben", "self_empl"], variance="Var_MTMED")
# Both sides at the exact optimum; what remains is our optimizer moving sigma_u^2 by
# up to 1e-5, which the predictions and MSEs inherit.
RTOL = 5e-5

CASES = {
    "log_bc_ml": (MEAN, "log", dict(method="ml")),
    "log_bc": (MEAN, "log", {}),
    "log_crude": (MEAN, LogTransform(backtransform="crude"), {}),
    "arcsin_naive": (
        RATE,
        ArcsinTransform(eff_size="n", backtransform="naive"),
        dict(mse="bootstrap", n_reps=2),
    ),
    "arcsin_bc": (RATE, ArcsinTransform(eff_size="n"), {}),
    "arcsin_bc_ml": (RATE, ArcsinTransform(eff_size="n"), dict(method="ml")),
    "logit_naive": (
        RATE,
        LogitTransform(backtransform="naive"),
        dict(mse="bootstrap", n_reps=2),
    ),
    "logit_bc": (RATE, "logit", {}),
    "logit_bc_ml": (RATE, "logit", dict(method="ml")),
}


@pytest.fixture(scope="module")
def smp():
    return pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")


@pytest.fixture(scope="module")
def pop():
    return pl.read_csv(DATA_DIR / "eusilcA_popAgg.csv")


@pytest.fixture(scope="module")
def reference():
    return pl.read_csv(DATA_DIR / "eusilcA_fh_transformations_emdi.csv", null_values="NA")


@pytest.fixture(scope="module")
def boot_reference():
    return pl.read_csv(DATA_DIR / "eusilcA_fh_transformations_boot_emdi.csv")


def _unsampled(ref, case):
    return ref.filter((pl.col("case") == case) & pl.col("out_of_sample"))["Domain"].to_list()


def _fit(smp, pop, model, transformation, unsampled=(), **kw):
    direct = smp.filter(~pl.col("Domain").is_in(list(unsampled)))
    return AreaLevel(direct).fh(
        area="Domain", pop_data=pop, transformation=transformation, **model, **kw
    )


def _preds(res):
    return res.to_polars("predictions").sort("area")


@pytest.mark.parametrize("case", list(CASES))
def test_matches_reference(smp, pop, reference, case):
    model, transformation, kw = CASES[case]
    ref = reference.filter(pl.col("case") == case).sort("Domain")
    res = _fit(
        smp,
        pop,
        model,
        transformation,
        _unsampled(reference, case),
        tol=1e-10,
        max_iter=1000,
        rng=1,
        **kw,
    )
    got = _preds(res)

    assert got["area"].to_list() == ref["Domain"].to_list()
    assert (got["in_sample"] == ~ref["out_of_sample"]).all()
    np.testing.assert_allclose(res.component("area").est, ref["sigmau2"][0], rtol=RTOL)
    np.testing.assert_allclose(got["pred"], ref["pred"], rtol=RTOL)
    if ref["mse"].null_count() == 0:
        np.testing.assert_allclose(got["mse"], ref["mse"], rtol=RTOL)


def test_emdi_arcsin_bc_is_far_off_near_one(reference):
    # Recorded so the deliberate difference stays visible: emdi integrates over
    # [0, pi/2] without renormalising.
    w = reference.filter(pl.col("case").is_in(["arcsin_bc", "arcsin_bc_emdi"])).pivot(
        on="case", index="Domain", values="pred"
    )
    row = w.filter(pl.col("Domain") == "Eisenstadt (Stadt)")
    assert row["arcsin_bc"][0] > 0.9 and row["arcsin_bc_emdi"][0] < 0.1


@pytest.mark.parametrize(
    "case, transformation",
    [
        ("arcsin_naive", ArcsinTransform(eff_size="n", backtransform="naive")),
        ("logit_naive", LogitTransform(backtransform="naive")),
    ],
)
def test_bootstrap_mse_matches_emdi(smp, pop, boot_reference, case, transformation):
    ref = boot_reference.filter(pl.col("case") == case).sort("Domain")
    unsampled = ref.filter(pl.col("out_of_sample"))["Domain"].to_list()
    res = _fit(smp, pop, RATE, transformation, unsampled, mse="bootstrap", n_reps=4000, rng=5)
    ratio = (_preds(res)["mse"] / ref["mse"]).to_numpy()
    # Two independent B=4000 bootstraps differ by ~5% per area; over ~94 areas the
    # mean ratio has sd ~0.5%, so 3% is six of them.
    assert abs(ratio.mean() - 1) < 0.03


@pytest.mark.slow
def test_log_bootstrap_mse_tracks_slud_maiti(smp, pop):
    kw = dict(method="ml", tol=1e-10, max_iter=1000)
    analytical = _preds(_fit(smp, pop, MEAN, "log", **kw))["mse"]
    boot = _preds(_fit(smp, pop, MEAN, "log", mse="bootstrap", n_reps=4000, rng=2, **kw))
    ratio = (boot["mse"] / analytical).to_numpy()
    # A brute-force Monte Carlo of the true MSE here puts the bootstrap at 0.997 of it
    # and Slud-Maiti 3% above, as it also corrects for plugging in the estimates. On the
    # log scale the ratio would be ~1e-9.
    assert 0.9 < ratio.mean() < 1.0


def _fits(X, D, Y, start, method):
    """sigma_u^2, beta and Cov(beta) of each row of Y, by Fisher scoring."""
    s2 = np.full(len(Y), start)
    for _ in range(100):
        w = 1 / (s2[:, None] + D)
        cov = np.linalg.inv(np.einsum("rm,mi,mj->rij", w, X, X))
        beta = np.einsum("rij,mj,rm->ri", cov, X, w * Y)
        score = np.sum(w**2 * (Y - beta @ X.T) ** 2 - w, axis=1)
        if method == "REML":
            score += np.einsum("rm,mi,rij,mj->r", w**2, X, cov, X, optimize=True)
        s2 = np.maximum(s2 + score / np.sum(w**2, axis=1), 0)
    return s2, beta, cov


INVERSE = {"log": np.exp, "arcsin": lambda t: np.sin(t) ** 2, "logit": special.expit}
# center of x'beta, sigma_u^2, sampling variances
DESIGNS = {
    "log": (0.5, 0.3, [0.1, 0.2, 0.3, 0.4, 0.5]),
    "arcsin": (0.6, 0.01, [0.001, 0.002, 0.004, 0.006, 0.008]),
    "logit": (-0.8, 0.2, [0.05, 0.1, 0.15, 0.2, 0.3]),
}


@pytest.mark.parametrize("method", ["ML", "REML"])
@pytest.mark.parametrize("kind", list(DESIGNS))
def test_analytical_mse_is_unbiased(kind, method):
    rng = np.random.default_rng(20261223)
    center, s2_true, variances = DESIGNS[kind]
    m, m_out, reps = 100, 3, 1500
    X = np.column_stack([np.ones(m + m_out), rng.normal(size=(m + m_out, 2))])
    # Infinite sampling variance: no direct estimate.
    D = np.concatenate([np.resize(variances, m), np.full(m_out, np.inf)])
    mu = X @ [center, *[0.4 * np.sqrt(s2_true)] * 2]
    Y = np.tile(mu, (reps, 1))
    Y[:, :m] += rng.normal(size=(reps, m)) * np.sqrt(s2_true + D[:m])

    def given_y(mu, s2):
        gamma = s2 / (s2 + D)
        return mu + gamma * (Y - mu), s2 * (1 - gamma)

    def predict(mu, s2):
        return np.asarray(expected_inverse(kind, *np.broadcast_arrays(*given_y(mu, s2))))

    s2, beta, cov = _fits(X[:m], D[:m], Y[:, :m], s2_true, method)
    # MSE = E Var(g^-1(theta) | y) + E(predictor - best predictor)^2, the first by quadrature.
    z, w = np.polynomial.hermite_e.hermegauss(60)
    w = w / w.sum()
    gamma = s2_true / (s2_true + D)
    means = mu[:, None] + np.sqrt(gamma * s2_true)[:, None] * z
    draws = INVERSE[kind](means[..., None] + np.sqrt(s2_true * (1 - gamma))[:, None, None] * z)
    floor = ((draws - (draws @ w)[..., None]) ** 2 @ w) @ w
    truth = floor + ((predict(beta @ X.T, s2[:, None]) - predict(mu, s2_true)) ** 2).mean(axis=0)

    got = np.mean(
        [
            estimate_mse_transformed(kind, X[:m], D[:m], b, s, c, method, X[m:])[0]
            for b, s, c in zip(beta, s2, cov)
        ],
        axis=0,
    )
    # Four Monte Carlo standard errors under the log, the noisiest.
    assert abs((got[:m] / truth[:m]).mean() - 1) < 0.02
    assert abs((got[m:] / truth[m:]).mean() - 1) < 0.03


@pytest.fixture(scope="module")
def few_areas():
    # Twelve sampled areas and three without a direct estimate; crude_bootstrap_reference.R.
    return pl.read_csv(DATA_DIR / "crude_sim.csv")


def _fit_few(few_areas, backtransform="crude", **kw):
    return AreaLevel(few_areas.drop_nulls()).fh(
        y="y", x="x", area="area", variance="v", pop_data=few_areas.select("area", "x"),
        transformation=LogTransform(backtransform=backtransform), **kw,
    )  # fmt: skip


@pytest.mark.parametrize("method", ["reml", "ml"])
def test_crude_bootstrap_mse_matches_an_r_bootstrap(few_areas, method):
    ref = pl.read_csv(DATA_DIR / "crude_bootstrap_reference.csv").filter(
        pl.col("method") == method
    )
    n_reps = 4000
    mse = {}
    for bt in ("crude", "bc"):
        res = _fit_few(few_areas, bt, method=method, mse="bootstrap", n_reps=n_reps, rng=4)
        preds = res.to_polars("predictions").filter(pl.col("area").is_in(ref["area"].implode()))
        mse[bt] = preds.sort("area")["mse"]
    # Two independent Monte Carlo means: R's standard error, and ours scaled to n_reps.
    scale = np.sqrt(1 + ref["reps"][0] / n_reps)
    z = (mse["crude"] - ref["mse"]) / (ref["mse_se"] * scale)
    assert z.abs().max() < 5
    # Same draws for both, so the excess over bc is measured far more precisely than the MSE.
    z = (mse["crude"] - mse["bc"] - ref["excess"]) / (ref["excess_se"] * scale)
    assert z.abs().max() < 5


@pytest.mark.parametrize("method", ["reml", "ml"])
def test_crude_estimates_do_not_depend_on_the_mse(few_areas, method):
    analytical = _fit_few(few_areas, method=method)
    boot = _fit_few(few_areas, method=method, mse="bootstrap", n_reps=2, rng=1)
    assert boot.model_type == "Fay-Herriot, log (crude) (MSE: Bootstrap)"
    a, b = (r.to_polars("predictions").sort("area")["pred"] for r in (analytical, boot))
    assert len(b) == 15
    np.testing.assert_array_equal(a, b)


def test_crude_bootstrap_mse_is_finite_with_no_area_variance(few_areas):
    flat = few_areas.with_columns(
        y=pl.when(pl.col("y").is_not_null()).then((1 + 0.5 * pl.col("x")).exp())
    )
    res = _fit_few(flat, mse="bootstrap", n_reps=200, rng=1)
    assert res.component("area").est < 1e-6
    mse = res.to_polars("predictions")["mse"]
    assert mse.is_finite().all() and (mse > 0).all()


@pytest.mark.parametrize("kind", ["log", "arcsin", "logit"])
@pytest.mark.parametrize("m, s2", [(-0.4, 0.3), (0.2, 1e-4), (0.7, 0.05), (1.4, 0.8), (2.5, 4.0)])
def test_expected_inverse_matches_quadrature(kind, m, s2):
    g_inv = {"log": np.exp, "arcsin": lambda t: np.sin(t) ** 2, "logit": special.expit}[kind]
    sd = np.sqrt(s2)
    expected = integrate.quad(
        lambda t: g_inv(t) * stats.norm.pdf(t, m, sd),
        m - 40 * sd,
        m + 40 * sd,
        epsabs=0,
        epsrel=1e-12,
        limit=500,
    )[0]
    got = float(expected_inverse(kind, np.array([m]), np.array([s2]))[0])
    np.testing.assert_allclose(got, expected, rtol=1e-10)


@pytest.mark.parametrize("sd", [3.0, 8.0, 20.0])
def test_logit_expectation_holds_at_large_variance(sd):
    m = 1.5
    expected = integrate.quad(
        lambda t: special.expit(t) * stats.norm.pdf(t, m, sd),
        m - 40 * sd,
        m + 40 * sd,
        epsabs=0,
        epsrel=1e-12,
        limit=500,
    )[0]
    got = float(expected_inverse("logit", np.array([m]), np.array([sd**2]))[0])
    np.testing.assert_allclose(got, expected, atol=1e-12)


@pytest.mark.parametrize("kind", ["log", "arcsin", "logit"])
def test_bias_correction_direction(smp, pop, kind):
    model = MEAN if kind == "log" else RATE
    unsampled = ["Eisenstadt (Stadt)", "Rust (Stadt)", "Amstetten"]

    def spec(bt):
        if kind == "log":
            return LogTransform(backtransform=bt)
        if kind == "arcsin":
            return ArcsinTransform(eff_size="n", backtransform=bt)
        return LogitTransform(backtransform=bt)

    kw = dict(mse="bootstrap", n_reps=2)
    bc = _preds(_fit(smp, pop, model, spec("bc"), unsampled, **kw))["pred"].to_numpy()
    naive = _preds(_fit(smp, pop, model, spec("naive"), unsampled, **kw))["pred"].to_numpy()
    if kind == "log":
        assert (bc > naive).all()  # exp is convex
    else:
        assert (np.abs(bc - 0.5) <= np.abs(naive - 0.5) + 1e-15).all()  # pulled to 1/2


# --- Specification ------------------------------------------------------------


@pytest.mark.parametrize(
    "name, cls", [("LOG", LogTransform), (" arcsine ", ArcsinTransform), ("Logit", LogitTransform)]
)
def test_names_give_the_default_spec(smp, pop, name, cls):
    model = MEAN if cls is LogTransform else RATE
    unsampled = ["Eisenstadt (Stadt)", "Rust (Stadt)"]
    kw = dict(mse="bootstrap", n_reps=2, rng=1)
    by_name = _preds(_fit(smp, pop, model, name, unsampled, **kw))
    by_spec = _preds(_fit(smp, pop, model, cls(), unsampled, **kw))
    np.testing.assert_array_equal(by_name["pred"], by_spec["pred"])


@pytest.mark.parametrize("name", ["none", "identity", "NONE"])
def test_none_is_no_transformation(smp, pop, name):
    plain = _preds(_fit(smp, pop, MEAN, "none"))
    other = _preds(_fit(smp, pop, MEAN, name))
    np.testing.assert_array_equal(other["pred"], plain["pred"])
    np.testing.assert_array_equal(other["mse"], plain["mse"])


def test_unknown_name_raises(smp, pop):
    with pytest.raises(ValueError, match="'sqrt' is not recognised"):
        _fit(smp, pop, MEAN, "sqrt")


def test_wrong_type_raises(smp, pop):
    with pytest.raises(TypeError, match="got int"):
        _fit(smp, pop, MEAN, 3)


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda: LogTransform(backtransform="bogus"), r"\['bc', 'crude', 'naive'\]"),
        (lambda: ArcsinTransform(backtransform="crude"), r"\['bc', 'naive'\]"),
        (lambda: LogitTransform(backtransform="crude"), r"\['bc', 'naive'\]"),
    ],
)
def test_backtransform_outside_the_spec_raises(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_backtransform_is_case_insensitive():
    assert LogTransform(backtransform=" BC ").backtransform == "bc"


def test_options_belong_to_their_spec():
    with pytest.raises(TypeError):
        LogTransform(eff_size="n")


# --- MSE combinations -------------------------------------------------------------


def _usage(err, param, got, expected):
    assert (err.param, err.got, err.expected) == (param, got, expected)
    assert err.hint


@pytest.mark.parametrize("spec", [LogTransform, ArcsinTransform, LogitTransform])
def test_naive_has_no_analytical_mse(smp, pop, spec):
    with pytest.raises(UsageError, match="is for the bias-corrected one") as e:
        _fit(smp, pop, MEAN if spec is LogTransform else RATE, spec(backtransform="naive"))
    _usage(e.value, "mse", "analytical", "bootstrap")


@pytest.mark.parametrize(
    "model, transformation, expected",
    [
        (MEAN, "log", "Fay-Herriot, log (bc) (MSE: Slud-Maiti)"),
        (RATE, ArcsinTransform(eff_size="n"), "Fay-Herriot, arcsin (bc) (MSE: second-order)"),
    ],
)
def test_model_type_names_the_transformation(smp, pop, model, transformation, expected):
    assert _fit(smp, pop, model, transformation).model_type == expected


# --- Analytical MSE at the edges --------------------------------------------------


@pytest.fixture(scope="module")
def few():
    """Covariates, sampling variances and Cov(beta) as a function of sigma_u^2, for 12 areas."""
    rng = np.random.default_rng(11)
    X = np.column_stack([np.ones(12), rng.normal(size=12)])
    D = np.linspace(0.002, 0.02, 12)
    return X, D, lambda s2: np.linalg.inv((X.T / (s2 + D)) @ X)


@pytest.mark.parametrize("kind", ["log", "arcsin", "logit"])
@pytest.mark.parametrize("method", ["ML", "REML"])
def test_unsampled_area_is_the_limit_of_a_large_sampling_variance(few, kind, method):
    X, D, cov = few
    # The thirteenth area carries no information, sampled or not.
    x_new = np.array([[1.0, 0.7]])
    args = ([0.4, 0.1], 0.05, cov(0.05), method)
    out, _ = estimate_mse_transformed(kind, X, D, *args, x_new)
    sampled, _ = estimate_mse_transformed(kind, np.vstack([X, x_new]), np.append(D, 1e9), *args)
    np.testing.assert_allclose(sampled, out, rtol=1e-6)


@pytest.mark.parametrize("kind, reflect", [("logit", 0.0), ("arcsin", np.pi / 2)])
def test_mse_of_a_proportion_and_its_complement_agree(few, kind, reflect):
    X, D, cov = few
    beta = np.array([0.3, 0.2])
    mirrored = np.array([reflect, 0.0]) - beta
    mse, _ = estimate_mse_transformed(kind, X, D, beta, 0.05, cov(0.05))
    other, _ = estimate_mse_transformed(kind, X, D, mirrored, 0.05, cov(0.05))
    np.testing.assert_allclose(other, mse, rtol=1e-12)


@pytest.mark.parametrize("nu", [20.0, -20.0])
def test_logit_mse_keeps_its_digits_near_zero_and_one(few, nu):
    X, D, cov = few
    # So far out, expit is exp(-|x'beta|) to 1e-9.
    logit, _ = estimate_mse_transformed("logit", X, D, [nu, 0.0], 0.05, cov(0.05))
    log, _ = estimate_mse_transformed("log", X, D, [-20.0, 0.0], 0.05, cov(0.05))
    np.testing.assert_allclose(logit, log, rtol=1e-7)


@pytest.mark.parametrize("s2", [1e-6, 0.3, 4.0, 50.0])
def test_logit_leading_term_matches_quadrature(s2):
    # Without a direct estimate the best predictor is E[p], and its MSE Var(p).
    got = _logit_terms(np.array([-1.0]), s2, np.array([np.inf])).m1[0]
    sd = np.sqrt(s2)

    def mean(f):
        return integrate.quad(
            lambda t: f(special.expit(t)) * stats.norm.pdf(t, -1.0, sd),
            -1.0 - 40 * sd,
            -1.0 + 40 * sd,
            epsabs=0,
            epsrel=1e-12,
            limit=1000,
        )[0]

    center = mean(lambda p: p)
    np.testing.assert_allclose(got, mean(lambda p: (p - center) ** 2), rtol=1e-9)


@pytest.mark.parametrize("kind", ["log", "arcsin", "logit"])
@pytest.mark.parametrize("method", ["ML", "REML"])
@pytest.mark.parametrize("s2", [0.0, 1e-8, 1e-4])
def test_mse_stays_positive_and_is_flagged_at_the_boundary(few, kind, method, s2):
    X, D, cov = few
    # Near zero is where the arcsin correction exceeds what it corrects.
    beta = {"log": [0.5, 0.1], "arcsin": [0.03, 0.01], "logit": [-5.0, 0.3]}[kind]
    mse, reliable = estimate_mse_transformed(
        kind, X, D, beta, s2, cov(s2), method, np.array([[1.0, 2.0]])
    )
    assert np.isfinite(mse).all() and (mse > 0).all()
    assert not reliable.any()


def test_unreliable_mse_warns_and_names_the_areas(smp, pop):
    # Eisenstadt's covariates put its predicted rate past 0.999.
    unsampled = ["Eisenstadt (Stadt)", "Rust (Stadt)"]
    with pytest.warns(ModelWarning, match="Eisenstadt") as record:
        _fit(smp, pop, RATE, "logit", unsampled)
    assert [w.message.hint for w in record] == ["Pass mse='bootstrap'."]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelWarning)
        _fit(smp, pop, RATE, "logit", unsampled, mse="bootstrap", n_reps=2)
        _fit(smp, pop, RATE, ArcsinTransform(eff_size="n"), unsampled)


# --- Domains ----------------------------------------------------------------------


def test_log_rejects_non_positive_estimates(smp, pop):
    s = smp.with_columns(
        Mean=pl.when(pl.col("Domain") == "Baden").then(0.0).otherwise(pl.col("Mean"))
    )
    with pytest.raises(ModelError, match=r"positive direct estimates; areas \['Baden'\]"):
        _fit(s, pop, MEAN, "log", method="ml")


def test_logit_rejects_zero_and_one(smp, pop):
    with pytest.raises(ModelError, match=r"\['Eisenstadt \(Stadt\)', 'Rust \(Stadt\)'\]") as e:
        _fit(smp, pop, RATE, "logit", mse="bootstrap", n_reps=2)
    assert "ArcsinTransform(eff_size=...)" in e.value.hint


def test_arcsin_delta_variance_rejects_zero_and_one(smp, pop):
    with pytest.raises(ModelError, match="delta-method variance") as e:
        _fit(smp, pop, RATE, "arcsin", mse="bootstrap", n_reps=2)
    assert "ArcsinTransform(eff_size=...)" in e.value.hint


def test_arcsin_with_effective_sizes_takes_zero_and_one(smp, pop):
    res = _fit(smp, pop, RATE, ArcsinTransform(eff_size="n"), mse="bootstrap", n_reps=2)
    got = _preds(res).filter(pl.col("area").is_in(["Eisenstadt (Stadt)", "Rust (Stadt)"]))
    assert got.height == 2 and got["pred"].is_between(0, 1).all()


def test_arcsin_rejects_values_outside_unit_interval(smp, pop):
    s = smp.with_columns(
        MTMED=pl.when(pl.col("Domain") == "Baden").then(1.2).otherwise(pl.col("MTMED"))
    )
    with pytest.raises(ModelError, match=r"in \[0, 1\]; areas \['Baden'\]"):
        _fit(s, pop, RATE, ArcsinTransform(eff_size="n"), mse="bootstrap", n_reps=2)


def test_effective_sizes_must_be_positive(smp, pop):
    s = smp.with_columns(n=pl.when(pl.col("Domain") == "Baden").then(0).otherwise(pl.col("n")))
    with pytest.raises(ModelError, match=r"'n' is not positive for areas \['Baden'\]"):
        _fit(s, pop, RATE, ArcsinTransform(eff_size="n"), mse="bootstrap", n_reps=2)


def test_missing_effective_size_column_raises(smp, pop):
    with pytest.raises(ModelError, match="n_eff"):
        _fit(smp, pop, RATE, ArcsinTransform(eff_size="n_eff"), mse="bootstrap", n_reps=2)
