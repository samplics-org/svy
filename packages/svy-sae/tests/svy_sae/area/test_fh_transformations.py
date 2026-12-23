"""Fay-Herriot with log, arcsin and logit transformations of the direct estimates.

References: tests/svy_sae/data/emdi_fh_transformations*.R (emdi 2.2.3 at the exact
sigma_u^2; where emdi is unusable or differs on purpose, the bias-corrected
back-transform and the log's analytical MSE computed in R from emdi's fit).
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scipy import integrate, special, stats

from svy.errors import ModelError, UsageError
from svy_sae import ArcsinTransform, AreaLevel, LogitTransform, LogTransform
from svy_sae.kernels.area.mse import estimate_mse_slud_maiti
from svy_sae.kernels.area.scale import expected_inverse


DATA_DIR = Path(__file__).parents[1] / "data"
MEAN = dict(y="Mean", x=["cash", "self_empl"], variance="Var_Mean")
RATE = dict(y="MTMED", x=["age_ben", "self_empl"], variance="Var_MTMED")
# Both sides at the exact optimum; what remains is our optimizer moving sigma_u^2 by
# up to 1e-5, which the predictions and MSEs inherit.
RTOL = 5e-5

CASES = {
    "log_bc_ml": (MEAN, "log", dict(method="ml")),
    "log_bc": (MEAN, "log", dict(mse="bootstrap", n_reps=2)),
    "log_crude": (MEAN, LogTransform(backtransform="crude"), {}),
    "arcsin_naive": (
        RATE,
        ArcsinTransform(eff_size="n", backtransform="naive"),
        dict(mse="bootstrap", n_reps=2),
    ),
    "arcsin_bc": (RATE, ArcsinTransform(eff_size="n"), dict(mse="bootstrap", n_reps=2)),
    "logit_naive": (
        RATE,
        LogitTransform(backtransform="naive"),
        dict(mse="bootstrap", n_reps=2),
    ),
    "logit_bc": (RATE, "logit", dict(mse="bootstrap", n_reps=2)),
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


def _ml_fits(X, D, Y, start):
    """ML sigma_u^2, beta and Cov(beta) of each row of Y, by Fisher scoring."""
    s2 = np.full(len(Y), start)
    for _ in range(100):
        w = 1 / (s2[:, None] + D)
        cov = np.linalg.inv(np.einsum("rm,mi,mj->rij", w, X, X))
        beta = np.einsum("rij,mj,rm->ri", cov, X, w * Y)
        score = np.sum(w**2 * (Y - beta @ X.T) ** 2 - w, axis=1)
        s2 = np.maximum(s2 + score / np.sum(w**2, axis=1), 0)
    return s2, beta, cov


def test_slud_maiti_is_unbiased_under_ml():
    rng = np.random.default_rng(20261223)
    m, s2_true, reps = 60, 0.3, 4000
    X = np.column_stack([np.ones(m), rng.normal(size=(m, 3))])
    D = np.resize([0.1, 0.2, 0.3, 0.4, 0.5], m)
    mu = X @ [0.5, 0.2, 0.2, 0.2]
    Y = mu + rng.normal(size=(reps, m)) * np.sqrt(s2_true + D)

    def predict(mu, s2):
        gamma = s2 / (s2 + D)
        return np.exp(mu + gamma * (Y - mu) + gamma * D / 2)

    s2, beta, cov = _ml_fits(X, D, Y, s2_true)
    # MSE = E Var(exp(theta) | y) + E(predictor - best predictor)^2, the first exactly.
    gamma = s2_true / (s2_true + D)
    floor = np.exp(2 * (mu + s2_true)) * (1 - np.exp(-gamma * D))
    excess = (predict(beta @ X.T, s2[:, None]) - predict(mu, s2_true)) ** 2
    truth = floor + excess.mean(axis=0)

    got = np.mean([estimate_mse_slud_maiti(X, D, b, s, c) for b, s, c in zip(beta, s2, cov)], 0)
    # Doubling the bias of sigma_u^2 gives +11%; the Monte Carlo error is 0.7%.
    assert abs((got / truth).mean() - 1) < 0.02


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


@pytest.mark.parametrize(
    "transformation",
    [ArcsinTransform(eff_size="n"), "logit", LogTransform(backtransform="naive")],
)
def test_analytical_mse_unavailable_raises(smp, pop, transformation):
    model = MEAN if isinstance(transformation, LogTransform) else RATE
    with pytest.raises(UsageError, match="no closed-form MSE") as e:
        _fit(smp, pop, model, transformation, ["Eisenstadt (Stadt)", "Rust (Stadt)"])
    _usage(e.value, "mse", "analytical", "bootstrap")


def test_slud_maiti_requires_ml(smp, pop):
    with pytest.raises(UsageError, match="derived under ML") as e:
        _fit(smp, pop, MEAN, "log", method="reml")
    _usage(e.value, "method", "reml", "ml")


def test_slud_maiti_rejects_out_of_sample_areas(smp, pop):
    with pytest.raises(UsageError, match="covers sampled areas only") as e:
        _fit(smp, pop, MEAN, "log", ["Amstetten"], method="ml")
    _usage(e.value, "mse", "analytical", "bootstrap")


def test_model_type_names_the_transformation(smp, pop):
    res = _fit(smp, pop, MEAN, "log", method="ml")
    assert res.model_type == "Fay-Herriot, log (bc) (MSE: Slud-Maiti)"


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
