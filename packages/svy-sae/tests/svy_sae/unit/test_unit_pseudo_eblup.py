from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelError
from svy_sae import UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"
FIT = dict(y="y", x=["x1", "x2"], area="area", pop_size="N", progress_bar=False)
UNSAMPLED = 99


@pytest.fixture(scope="module")
def sample():
    """24 areas of 1 to 8 units, with weights that vary and favour large outcomes."""
    rng = np.random.default_rng(20261223)
    n = np.tile([1, 2, 3, 5, 6, 8], 4)
    area = np.repeat(np.arange(n.size), n)
    x = rng.normal(size=(area.size, 2)) + [2.0, 0.0]
    e = rng.normal(0, 1.5, area.size)
    y = 10 + x @ [1.0, -0.5] + rng.normal(0, 1.0, n.size)[area] + e
    w = np.exp(0.5 * e + rng.normal(0, 0.6, area.size))
    return pl.DataFrame({"area": area, "x1": x[:, 0], "x2": x[:, 1], "y": y, "w": w})


@pytest.fixture(scope="module")
def pop(sample):
    rng = np.random.default_rng(7)
    areas = [*sample["area"].unique().sort(), UNSAMPLED]
    x = rng.normal(size=(len(areas), 2)) + [2.0, 0.0]
    N = rng.integers(10, 60, len(areas))
    return pl.DataFrame({"area": areas, "N": N, "x1": x[:, 0], "x2": x[:, 1]})


def _by_area(result):
    return {p.area: p for p in result.prediction}


def _assert_same(got, expected, rel, fields=("pred", "mse")):
    got, expected = _by_area(got), _by_area(expected)
    assert got.keys() == expected.keys()
    for a, p in expected.items():
        for f in fields:
            assert getattr(got[a], f) == pytest.approx(getattr(p, f), rel=rel), (a, f)


class Dense:
    """The pseudo-EBLUP as a matrix L with estimates L y, and its MSE, from n x n matrices."""

    def __init__(self, sample, pop, s2e, s2u, intercept=True, predictor="ceb", finite=True):
        cols = ["x1", "x2"]
        X, Xbar = sample.select(cols).to_numpy(), pop.select(cols).to_numpy()
        if intercept:
            X = np.column_stack((np.ones(len(X)), X))
            Xbar = np.column_stack((np.ones(len(Xbar)), Xbar))
        w, N = sample["w"].to_numpy(), pop["N"].to_numpy()
        # One row per predicted area; the unsampled area's is zero.
        member = (pop["area"].to_numpy()[:, None] == sample["area"].to_numpy()).astype(float)
        n = member.sum(axis=1)
        same_area = member.T @ member
        self.kernels = np.eye(len(w)), same_area  # derivatives of V in s2e and s2u
        self.X, self.w, self.member, self.n = X, w, member, n

        V = s2e * np.eye(len(w)) + s2u * same_area
        share, gamma = self.shares(), self.gamma(s2e, s2u)
        # beta solves sum_ij w x (y - x'beta - u_i) = 0 with u_i = gamma_i (y_bar - x_bar'beta).
        own_mean = member.T @ (gamma[:, None] * share)
        XtW = X.T * w
        B = np.linalg.solve(XtW @ (X - own_mean @ X), XtW @ (np.eye(len(w)) - own_mean))
        f = n / N if predictor == "eb" else np.zeros(len(n))
        plain = member / np.maximum(n, 1)[:, None]
        L = (
            f[:, None] * plain
            + (Xbar - f[:, None] * (plain @ X)) @ B
            + ((1 - f) * gamma)[:, None] * share @ (np.eye(len(w)) - X @ B)
        )
        cov_target, var_target = s2u * member, np.full(len(n), s2u)
        if finite:
            cov_target, var_target = cov_target + s2e * member / N[:, None], s2u + s2e / N
        self.L = L
        self.mse_known = np.diag(L @ V @ L.T) - 2 * np.sum(L * cov_target, axis=1) + var_target

        V_inv = np.linalg.inv(V)
        self.P = V_inv - V_inv @ X @ np.linalg.solve(X.T @ V_inv @ X, X.T @ V_inv)
        info = [
            [0.5 * np.trace(V_inv @ a @ V_inv @ b) for b in self.kernels] for a in self.kernels
        ]
        self.var_cov = np.linalg.inv(info)
        self.ml_bias = self.var_cov @ [
            0.5 * np.trace(self.P @ k) - 0.5 * np.trace(V_inv @ k) for k in self.kernels
        ]
        self.V, self.s2, self.f = V, (s2e, s2u), f

    def shares(self):
        total = self.member @ self.w
        return self.member * self.w / np.where(total > 0, total, 1)[:, None]

    def gamma(self, s2e, s2u):
        d2 = np.sum(self.shares() ** 2, axis=1)
        return np.where(self.n > 0, s2u / (s2u + s2e * d2), 0.0)

    def _gradient(self, fn):
        s2e, s2u = self.s2
        h = 1e-4 * np.array([s2e, s2u])
        return (
            (fn(s2e + h[0], s2u) - fn(s2e - h[0], s2u)) / (2 * h[0]),
            (fn(s2e, s2u + h[1]) - fn(s2e, s2u - h[1])) / (2 * h[1]),
        )

    def variance_estimation(self):
        """What estimating the variances adds to the MSE, to order 1 / m.

        The estimate moves by b_k'u per unit of variance k, and a'u is its distance from
        the BLUP, the part of its error that depends on the variance estimates:
        E[(a'u)(b'u)(u'Qu - tr QV)] = 2 a'V Q V b.
        """
        s2e, s2u = self.s2
        a = self.gamma(s2e, s2u)[:, None] * self.shares()
        a = a - s2u * self.member / (s2e + s2u * self.n)[:, None]
        b = self._weight_gradients()
        out = self.plug_in_correction()
        for k in range(2):
            for m in range(2):
                out += self._scaled(
                    2 * self.var_cov[k, m] * np.sum((a @ self.kernels[m]) * b[k], axis=1)
                )
        return out

    def plug_in_correction(self, method="REML"):
        """Minus the bias of g1 at the estimated variances, to order 1 / m."""
        b = self._weight_gradients()
        out = np.zeros(len(self.n))
        for k in range(2):
            for m in range(2):
                out += self.var_cov[k, m] * np.sum((b[k] @ self.V) * b[m], axis=1)
        if method == "ML":
            grad = self._gradient(lambda e, u: (1 - self.gamma(e, u)) * u)
            out -= grad[0] * self.ml_bias[0] + grad[1] * self.ml_bias[1]
        return self._scaled(out)

    def mse(self, method="REML"):
        return self.mse_known + self.variance_estimation() + self.plug_in_correction(method)

    def _weight_gradients(self):
        return [g[:, None] * self.shares() for g in self._gradient(self.gamma)]

    def _scaled(self, v):
        return (1 - self.f) ** 2 * v


def _dense(result, sample, pop, **kw):
    s2e, s2u = result.component("residual").est, result.component("area").est
    return Dense(sample, pop, s2e, s2u, **kw)


@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("predictor", ["ceb", "eb"])
@pytest.mark.parametrize("method", ["REML", "ML"])
def test_estimates_and_mse_match_dense_matrices(sample, pop, method, predictor, intercept):
    args = dict(intercept=intercept, predictor=predictor)
    result = UnitLevel(sample).eblup(**FIT, **args, pop_data=pop, weights="w", method=method)
    ref = _dense(result, sample, pop, **args)

    pred = _by_area(result)
    areas = pop["area"].to_list()
    np.testing.assert_allclose(
        [pred[a].pred for a in areas], ref.L @ sample["y"].to_numpy(), rtol=1e-9
    )
    # The reference's gradients are central differences.
    np.testing.assert_allclose([pred[a].mse for a in areas], ref.mse(method), rtol=1e-7)


@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize(
    "predictor, sizes", [("ceb", True), ("ceb", False), ("eb", True)], ids=["ceb", "no-N", "eb"]
)
@pytest.mark.parametrize("method", ["REML", "ML"])
def test_unweighted_mse_matches_dense_matrices(sample, pop, method, predictor, sizes, intercept):
    args = dict(intercept=intercept, predictor=predictor)
    fit = {**FIT, "pop_size": "N" if sizes else None}
    data = pop if sizes else pop.drop("N")
    result = UnitLevel(sample).eblup(**fit, **args, pop_data=data, method=method)
    ref = _dense(result, sample.with_columns(w=pl.lit(1.0)), pop, finite=sizes, **args)

    pred = _by_area(result)
    np.testing.assert_allclose([pred[a].mse for a in pop["area"]], ref.mse(method), rtol=1e-7)


def test_mse_without_sizes_targets_the_area_mean(sample, pop):
    args = {**FIT, "pop_size": None}
    result = UnitLevel(sample).eblup(**args, pop_data=pop.drop("N"), weights="w")
    ref = _dense(result, sample, pop, finite=False)

    pred = _by_area(result)
    np.testing.assert_allclose([pred[a].mse for a in pop["area"]], ref.mse(), rtol=1e-7)


def test_coefficients_and_standard_errors_match_dense_matrices(sample, pop):
    result = UnitLevel(sample).eblup(**FIT, pop_data=pop, weights="w")
    # An unsampled area's estimate is x'beta: the intercept at zero, then one slope more each.
    probes = pl.DataFrame({"area": [101, 102, 103], "N": 1, "x1": [0.0, 1, 0], "x2": [0.0, 0, 1]})
    ref = _dense(result, sample, pl.concat([pop, probes.cast(pop.schema)]))
    L = ref.L[-3:] - [[0], [1], [1]] * ref.L[-3]

    est = [f.est for f in result.fixed_effects]
    np.testing.assert_allclose(est, L @ sample["y"].to_numpy(), rtol=1e-9)
    se = [f.se for f in result.fixed_effects]
    np.testing.assert_allclose(se, np.sqrt(np.diag(L @ ref.V @ L.T)), rtol=1e-9)


# emdi 2.2.3's pseudo-EB fit, REML; see data/weighted_ebp_reference.R.
@pytest.fixture(scope="module")
def emdi():
    census = pl.read_csv(DATA_DIR / "sae_census_20251230.csv")
    result = UnitLevel(pl.read_csv(DATA_DIR / "sae_sample_20251230.csv")).eblup(
        y="income", x=["age", "education"], area="county_id", pop_data=census,
        weights="survey_weight", progress_bar=False,
    )  # fmt: skip
    ref = {n: pl.read_csv(DATA_DIR / f"weighted_ebp_{n}.csv") for n in ("params", "areas", "mse")}
    return census, result, ref


def test_estimates_match_emdi(emdi):
    census, result, ref = emdi
    beta = ref["params"].filter(pl.col("transformation") == "no")["beta"].to_numpy()
    u = ref["areas"].filter(pl.col("transformation") == "no").select("county_id", "u_hat")
    means = census.group_by("county_id").agg(pl.col("age", "education").mean())
    expected = {
        a: beta @ [1.0, age, edu] + u_hat
        for a, age, edu, u_hat in means.join(u, on="county_id").iter_rows()
    }

    # Both sides use the REML variance components, equal to ~1e-6.
    assert {p.area: p.pred for p in result.prediction} == pytest.approx(expected, rel=1e-6)
    assert [f.est for f in result.fixed_effects] == pytest.approx(beta, rel=1e-6)


def test_analytical_mse_matches_emdis_bootstrap_out_of_sample(emdi):
    # In sampled areas emdi draws the bootstrap sample's errors apart from its census.
    _, result, ref = emdi
    boot = dict(ref["mse"].select("county_id", "mean").iter_rows())
    ratio = np.array([p.mse / boot[p.area] for p in result.prediction if not p.in_sample])
    assert len(ratio) == 21
    # emdi's B = 200 leaves sqrt(2 / 200) = 10% of noise per area.
    assert ratio.mean() == pytest.approx(1.0, abs=3 * 0.10 / np.sqrt(len(ratio)))


@pytest.mark.parametrize("predictor", ["ceb", "eb"])
@pytest.mark.parametrize("mse", ["analytical", "bootstrap"])
def test_equal_weights_reproduce_the_unweighted_eblup(sample, pop, mse, predictor):
    args = dict(pop_data=pop, mse=mse, predictor=predictor, n_reps=50, rng=1)
    plain = UnitLevel(sample).eblup(**FIT, **args)
    equal = UnitLevel(sample.with_columns(w=pl.lit(3))).eblup(**FIT, **args, weights="w")

    _assert_same(equal, plain, rel=1e-9, fields=["pred"])
    # The unweighted bootstrap's beta is off by its 1e-6 guard against a constant outcome.
    _assert_same(equal, plain, rel=1e-9 if mse == "analytical" else 1e-5, fields=["mse"])
    for got, expected in zip(equal.fixed_effects, plain.fixed_effects, strict=True):
        assert (got.est, got.se) == pytest.approx((expected.est, expected.se), rel=1e-9)


@pytest.mark.parametrize("predictor", ["ceb", "eb"])
def test_equal_weights_reproduce_the_unweighted_ml_mse(sample, pop, predictor):
    args = dict(pop_data=pop, method="ML", predictor=predictor)
    plain = UnitLevel(sample).eblup(**FIT, **args)
    equal = UnitLevel(sample.with_columns(w=pl.lit(3))).eblup(**FIT, **args, weights="w")
    _assert_same(equal, plain, rel=1e-9)


@pytest.mark.parametrize("mse", ["analytical", "bootstrap"])
def test_rescaling_the_weights_changes_nothing(sample, pop, mse):
    args = dict(pop_data=pop, weights="w", mse=mse, n_reps=50, rng=1)
    base = UnitLevel(sample).eblup(**FIT, **args)
    scaled = UnitLevel(sample.with_columns(pl.col("w") * 1234.5)).eblup(**FIT, **args)
    _assert_same(scaled, base, rel=1e-9)


def test_row_order_does_not_matter(sample, pop):
    base = UnitLevel(sample).eblup(**FIT, pop_data=pop, weights="w")
    shuffled = sample.sample(fraction=1.0, shuffle=True, seed=3)
    _assert_same(UnitLevel(shuffled).eblup(**FIT, pop_data=pop, weights="w"), base, rel=1e-9)


def test_estimates_add_up_to_the_survey_regression_total(sample, pop):
    calibrated = (
        sample.join(pop.select("area", "N"), on="area", how="left")
        .with_columns(w=pl.col("w") * pl.col("N") / pl.col("w").sum().over("area"))
        .drop("N")
    )
    result = UnitLevel(calibrated).eblup(**FIT, pop_data=pop, weights="w")

    N, pred = pop["N"].to_numpy(), _by_area(result)
    beta = np.array([f.est for f in result.fixed_effects])
    w, x = calibrated["w"].to_numpy(), calibrated.select(pl.lit(1.0), "x1", "x2").to_numpy()
    X_total = N @ pop.select(pl.lit(1.0), "x1", "x2").to_numpy()
    total = w @ calibrated["y"].to_numpy() + (X_total - w @ x) @ beta
    assert sum(n * pred[a].pred for a, n in zip(pop["area"], N)) == pytest.approx(total, rel=1e-9)


def test_no_area_variance_gives_the_weighted_regression(sample, pop):
    # Centering each area's errors on zero puts the area variance on its boundary.
    x = sample.select(pl.lit(1.0), "x1", "x2").to_numpy()
    e = np.random.default_rng(5).normal(size=len(x))
    flat = sample.with_columns(e=e).with_columns(e=pl.col("e") - pl.col("e").mean().over("area"))
    flat = flat.with_columns(y=pl.Series(x @ [10.0, 1.0, -0.5]) + pl.col("e"))
    result = UnitLevel(flat).eblup(**FIT, pop_data=pop, weights="w")
    s2e, s2u = result.component("residual").est, result.component("area").est
    assert s2u < 1e-6 * s2e

    root = np.sqrt(flat["w"].to_numpy())
    beta = np.linalg.lstsq(x * root[:, None], flat["y"].to_numpy() * root, rcond=None)[0]
    pred = _by_area(result)
    expected = pop.select(pl.lit(1.0), "x1", "x2").to_numpy() @ beta
    np.testing.assert_allclose([pred[a].pred for a in pop["area"]], expected, rtol=1e-6)
    ref = _dense(result, flat, pop)
    np.testing.assert_allclose([pred[a].mse for a in pop["area"]], ref.mse(), rtol=1e-6)


@pytest.mark.parametrize("mse", ["analytical", "bootstrap"])
def test_a_sampled_area_without_population_data_still_informs_the_fit(sample, pop, mse):
    # The bootstrap draws one random number per predicted area, so only the estimates agree.
    args = dict(weights="w", mse=mse, n_reps=2, rng=1)
    full = _by_area(UnitLevel(sample).eblup(**FIT, **args, pop_data=pop))
    part = _by_area(
        UnitLevel(sample).eblup(**FIT, **args, pop_data=pop.filter(pl.col("area") != 5))
    )
    assert full.keys() - part.keys() == {5}
    for a, p in part.items():
        assert p.pred == pytest.approx(full[a].pred, rel=1e-12)
        if mse == "analytical":
            assert p.mse == pytest.approx(full[a].mse, rel=1e-12)


@pytest.mark.parametrize("predictor", ["ceb", "eb"])
def test_bootstrap_mse_matches_dense_matrices(sample, pop, predictor):
    args = dict(predictor=predictor, weights="w", mse="bootstrap", n_reps=4000, rng=4)
    result = UnitLevel(sample).eblup(**FIT, **args, pop_data=pop)
    ref = _dense(result, sample, pop, predictor=predictor)

    pred = _by_area(result)
    # At its own parameters the bootstrap needs no plug-in correction.
    ratio = [pred[a].mse for a in pop["area"]] / (ref.mse_known + ref.variance_estimation())
    # Noise is sqrt(2 / 4000) = 2.2% per area; the reference drops terms of order 1 / m^2.
    assert ratio.mean() == pytest.approx(1.0, abs=0.02)
    assert np.abs(ratio - 1).max() < 0.1


def test_the_weights_can_also_be_a_covariate(sample, pop):
    pop = pop.with_columns(w=pl.lit(2.0))
    args = {**FIT, "x": ["x1", "x2", "w"], "pop_data": pop}
    result = UnitLevel(sample).eblup(**args, weights="w")
    renamed = UnitLevel(sample.with_columns(v=pl.col("w"))).eblup(**args, weights="v")
    _assert_same(result, renamed, rel=1e-12)


def _with_weight(sample, value):
    return sample.with_columns(w=pl.when(pl.int_range(pl.len()) == 3).then(value).otherwise("w"))


@pytest.mark.parametrize("value", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_weights_must_be_positive_and_finite(sample, pop, value):
    with pytest.raises(ModelError, match="'w' must be positive and finite for every sampled unit"):
        UnitLevel(_with_weight(sample, value)).eblup(**FIT, pop_data=pop, weights="w")


def test_drop_nulls_drops_units_without_a_weight(sample, pop):
    args = dict(pop_data=pop, weights="w")
    got = UnitLevel(_with_weight(sample, None)).eblup(**FIT, **args, drop_nulls=True)
    kept = UnitLevel(sample.filter(pl.int_range(pl.len()) != 3)).eblup(**FIT, **args)
    _assert_same(got, kept, rel=1e-12)


def test_missing_weight_column(sample, pop):
    with pytest.raises(ModelError, match="Missing columns"):
        UnitLevel(sample).eblup(**FIT, pop_data=pop, weights="no_such_column")


def test_the_model_label_names_the_weights(sample, pop):
    result = UnitLevel(sample).eblup(**FIT, pop_data=pop, weights="w")
    assert result.model_type == "BHF (EBLUP, weighted) - MSE: Analytical"
