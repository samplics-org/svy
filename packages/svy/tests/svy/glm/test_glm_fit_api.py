"""fit() returns the fit; predict, margins and contrast hang off it."""

import numpy as np
import polars as pl
import pytest

from scipy import stats

import svy

from svy.core.enumerations import DistFamily
from svy.errors import Code
from svy.glm import GLMFit, GLMMargins, ResultList


N = 240


@pytest.fixture(scope="module")
def sample() -> svy.Sample:
    rng = np.random.default_rng(20261130)
    x = rng.normal(size=N)
    g = rng.choice(["a", "b", "c"], N)
    eta = -0.3 + 0.8 * x + np.where(g == "b", 0.5, 0.0)
    df = pl.DataFrame(
        {
            "st": np.repeat([1, 2, 3], N // 3),
            "psu": np.arange(N) // 4,
            "w": rng.uniform(1, 3, N),
            "x": x,
            "z": rng.normal(size=N),
            "g": g,
            "y": eta + rng.normal(size=N),
            "b": rng.binomial(1, 1 / (1 + np.exp(-eta))),
            # Overdispersed, so a negative binomial fit has a finite theta.
            "c": rng.negative_binomial(2, 2 / (2 + np.exp(0.2 + 0.3 * x))),
        }
    )
    return svy.Sample(df, svy.Design(stratum="st", psu="psu", wgt="w"))


@pytest.fixture(scope="module")
def fit(sample) -> GLMFit:
    return sample.glm.binary("b", x=["x", "z", svy.Cat("g")], alpha=0.1)


class TestReturnsTheFit:
    def test_fit_is_a_glmfit(self, fit):
        assert type(fit) is GLMFit

    @pytest.mark.parametrize("name", ["predict", "margins", "contrast", "coefs", "fitted"])
    def test_accessor_points_to_the_fit(self, sample, name):
        with pytest.raises(AttributeError, match=r"sample\.glm\.continuous\(\.\.\.\)"):
            getattr(sample.glm, name)

    def test_refit_leaves_the_first_fit_alone(self, sample):
        glm = sample.glm
        first = glm.continuous("y", x=["x"])
        glm.continuous("y", x=["z"])
        assert first.keys() == ["_intercept_", "x"]

    def test_fit_built_by_hand_has_no_rows_for_margins(self, fit):
        bare = GLMFit(
            y=fit.y, family=fit.family, link=fit.link, stats=fit.stats, coefs=fit.coefs,
            covariance=fit.covariance, _term_info=fit._term_info,
        )  # fmt: skip
        with pytest.raises(ValueError) as exc:
            bare.margins(variables="x")
        assert exc.value.code == Code.MODEL_NOT_FITTED


class TestAdjustedWald:
    """Adjusted F = F (d - p + 1) / d on (p, d - p + 1); its p-value is read on those df."""

    @pytest.mark.parametrize("y, family", [("y", "gaussian"), ("b", "binomial"), ("c", "poisson")])
    def test_df_and_p_value_agree(self, sample, fit_family, y, family):
        st = fit_family(sample, y, x=["x", "z", svy.Cat("g")], family=family).stats
        d, p = st.wald.df_den, st.wald.df_num
        assert p == 4
        assert st.wald_adj.df_num == p
        assert st.wald_adj.df_den == d - p + 1
        assert st.wald_adj.value == pytest.approx(st.wald.value * (d - p + 1) / d, rel=1e-12)
        assert st.wald_adj.p_value == pytest.approx(
            stats.f.sf(st.wald_adj.value, p, d - p + 1), rel=1e-12
        )
        assert st.wald.p_value == pytest.approx(stats.f.sf(st.wald.value, p, d), rel=1e-12)

    def test_too_few_design_df_falls_back_to_the_unadjusted_test(self):
        rng = np.random.default_rng(3)
        n = 60
        cols = {f"x{j}": rng.normal(size=n) for j in range(1, 5)}
        df = pl.DataFrame({"y": rng.normal(size=n), **cols, "psu": np.arange(n) // 10})
        s = svy.Sample(df.with_columns(w=pl.lit(1.0)), svy.Design(psu="psu", wgt="w"))
        st = s.glm.continuous("y", x=list(cols)).stats
        assert st.wald.df_den - 4 + 1 <= 0
        assert st.wald_adj == st.wald


class TestMargins:
    def test_one_variable_named_is_one_result(self, fit):
        m = fit.margins(variables="x")
        assert type(m) is GLMMargins
        assert m.term == "x"
        assert m.y == "b"

    def test_a_list_of_variables_is_a_list(self, fit):
        assert type(fit.margins(variables=["x"])) is ResultList

    def test_every_variable_is_a_list(self, fit):
        assert [m.term for m in fit.margins()] == ["x", "z", "g"]

    def test_one_at_key_is_one_result(self, fit):
        assert type(fit.margins(at={"x": [0.0, 1.0]})) is GLMMargins

    def test_several_at_keys_are_a_list(self, fit):
        res = fit.margins(at={"x": [0.0], "g": None})
        assert [m.term for m in res] == ["x", "g"]

    def test_effect_at_one_key_is_one_result(self, fit):
        m = fit.margins(at={"g": None}, variables="x")
        assert type(m) is GLMMargins
        assert m.at["g"].tolist() == ["a", "b", "c"]

    def test_effect_at_several_keys_is_a_list(self, fit):
        res = fit.margins(at={"g": None, "z": [0.0]}, variables="x")
        assert type(res) is ResultList and len(res) == 2

    def test_frame_names_the_response(self, fit):
        assert fit.margins(variables="x").to_polars()["y_var"].to_list() == ["b"]


class TestAlphaInherits:
    def test_predict(self, fit, sample):
        assert fit.predict(sample.data.head(3)).alpha == 0.1

    def test_margins(self, fit):
        m = fit.margins(variables="x")
        t = stats.t.ppf(0.95, m.df)
        assert m.alpha == 0.1
        np.testing.assert_allclose(m.uci - m.est, t * m.se, rtol=1e-12)

    def test_contrast(self, fit):
        c = fit.contrast({"x": 1})
        coef = next(k for k in fit.coefs if k.term == "x")
        assert c.alpha == 0.1
        assert c.estimates[0].lci == pytest.approx(coef.lci, rel=1e-12)

    @pytest.mark.parametrize("call", ["predict", "margins", "contrast"])
    def test_explicit_alpha_is_validated(self, fit, sample, call):
        args = {"predict": (sample.data.head(2),), "margins": (), "contrast": ({"x": 1},)}
        with pytest.raises(ValueError, match="INVALID_RANGE"):
            getattr(fit, call)(*args[call], alpha=1.5)


class TestPrediction:
    def test_rows_join_back_to_new_data(self, fit, sample):
        new = sample.data.sample(7, seed=1)
        frame = fit.predict(new).to_polars()
        assert frame["row"].to_list() == list(range(7))
        assert frame["y_var"].unique().to_list() == ["b"]
        joined = new.with_row_index("row").join(frame, on="row")
        np.testing.assert_allclose(
            joined["residuals"].to_numpy(), joined["b"].to_numpy() - joined["est"].to_numpy()
        )

    def test_empty_new_data(self, fit, sample):
        frame = fit.predict(sample.data.head(0)).to_polars()
        assert frame.height == 0
        assert frame.schema["row"] == pl.UInt32


class TestStatsComponent:
    def test_one_row_of_model_statistics(self, fit):
        row = fit.to_polars(component="stats").row(0, named=True)
        st = fit.stats
        assert row["y_var"] == "b"
        assert row["n"] == N
        assert (row["f"], row["df_num"], row["df_den"]) == (
            st.wald.value, st.wald.df_num, st.wald.df_den
        )  # fmt: skip
        assert row["adj_df_den"] == st.wald.df_den - 4 + 1
        assert row["theta"] is None
        assert (row["family"], row["link"], row["alpha"]) == ("binomial", "logit", 0.1)

    def test_where_is_a_setting(self, sample):
        f = sample.glm.continuous("y", x=["x"], where=svy.col("g") == "a")
        assert f.to_polars()["where"].unique().to_list() == [f.where]
        assert f.to_polars(component="stats")["where"].to_list() == [f.where]

    def test_saved_fit_gives_the_same_stats(self, fit):
        data = svy.serialize.from_json(svy.serialize.to_json(fit))
        saved = svy.serialize.to_polars(data, component="stats")
        assert saved.equals(fit.to_polars(component="stats"))

    def test_unknown_component(self, fit):
        with pytest.raises(ValueError, match="INVALID_CHOICE"):
            fit.to_polars(component="tests")


class TestFamily:
    @pytest.mark.parametrize(
        "given, stored",
        [
            ("negative_binomial", "negative_binomial"),
            ("Negative_Binomial", "negative_binomial"),
            (DistFamily.NEGATIVE_BINOMIAL, "negative_binomial"),
            (DistFamily.POISSON, "poisson"),
        ],
    )
    def test_stored_as_the_argument_spells_it(self, sample, given, stored):
        f = sample.glm.count("c", x=["x"], family=given)
        assert f.family == stored
        assert f.to_polars()["family"].unique().to_list() == [stored]

    def test_round_trips_into_fit(self, sample):
        f = sample.glm.count("c", x=["x"], family="negative_binomial")
        again = sample.glm.count("c", x=["x"], family=f.family)
        assert again.coefs == f.coefs

    @pytest.mark.parametrize(
        "given, spelling",
        [("nb", "negative_binomial"), ("inversegaussian", "inverse_gaussian")],
    )
    def test_other_spellings_name_the_one_to_use(self, sample, given, spelling):
        with pytest.raises(ValueError, match="INVALID_CHOICE") as exc:
            sample.glm.fit("c", x=["x"], family=given)
        assert exc.value.hint == f"Spell it family={spelling!r}."

    def test_printed_name(self, sample):
        f = sample.glm.count("c", x=["x"], family="negative_binomial")
        assert f.__plain_str__().startswith("GLM: NegativeBinomial (log)")
