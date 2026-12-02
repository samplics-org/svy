"""Fay-Herriot predictions for areas outside the sample, via `pop_data`.

Reference values: emdi 2.2.3 fh() on the eusilcA aggregates with ten domains
blanked out (tests/svy_sae/data/eusilcA_fh_oos_emdi.csv). For ML out-of-sample
MSEs the reference is emdi's value with the sign of the sigma_u^2 bias term
corrected (emdi adds +b; the correction is -b), computed in R.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import ModelError
from svy_sae import AreaLevel


DATA_DIR = Path(__file__).parents[1] / "data"
X = ["cash", "self_empl"]
# Agreement is limited by the variance-component optimizers on both sides
# (tol 1e-4 on the score); observed differences are about 2e-5.
RTOL = 1e-4


@pytest.fixture(scope="module")
def smp():
    return pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")


@pytest.fixture(scope="module")
def pop():
    return pl.read_csv(DATA_DIR / "eusilcA_popAgg.csv")


@pytest.fixture(scope="module")
def reference():
    return pl.read_csv(DATA_DIR / "eusilcA_fh_oos_emdi.csv")


@pytest.fixture(scope="module")
def oos(reference):
    return reference.filter(pl.col("out_of_sample"))["Domain"].unique().sort().to_list()


@pytest.fixture(scope="module")
def direct(smp, oos):
    return smp.filter(~pl.col("Domain").is_in(oos)).select("Domain", "Mean", "Var_Mean")


def _fit(direct, pop=None, x=X, **kw):
    return AreaLevel(direct).fh(
        y="Mean", x=x, area="Domain", variance="Var_Mean", pop_data=pop, **kw
    )


def _preds(res):
    return res.to_polars("predictions").sort("area")


@pytest.mark.parametrize("method", ["reml", "ml"])
def test_predictions_match_reference(direct, pop, reference, method):
    got = _preds(_fit(direct, pop, method=method))
    ref = reference.filter(pl.col("method") == method).sort("Domain")

    assert got["area"].to_list() == ref["Domain"].to_list()
    assert (got["in_sample"] == ~ref["out_of_sample"]).all()
    np.testing.assert_allclose(got["pred"], ref["pred"], rtol=RTOL)
    np.testing.assert_allclose(got["mse"], ref["mse_expected"], rtol=RTOL)


def test_ml_out_of_sample_mse_differs_from_emdi_by_twice_the_bias(direct, pop, reference):
    got = _preds(_fit(direct, pop, method="ml")).filter(~pl.col("in_sample"))
    ref = reference.filter((pl.col("method") == "ml") & pl.col("out_of_sample")).sort("Domain")
    # b < 0, so the corrected MSE is larger; the gap is ~13% here, not rounding.
    assert (got["mse"].to_numpy() > ref["mse_emdi"].to_numpy() * 1.05).all()


@pytest.mark.parametrize("layout", ["x_in_direct", "x_from_pop", "x_mixed", "pop_only_oos_rows"])
def test_layouts_give_identical_results(direct, pop, oos, layout):
    joined = direct.join(pop, on="Domain")
    expected = _preds(_fit(joined, pop))

    if layout == "x_in_direct":
        res = _fit(joined, pop)
    elif layout == "x_from_pop":
        res = _fit(direct, pop)
    elif layout == "x_mixed":
        res = _fit(direct.join(pop.select("Domain", "cash"), on="Domain"), pop)
    else:
        res = _fit(joined, pop.filter(pl.col("Domain").is_in(oos)))

    got = _preds(res)
    assert got["area"].to_list() == expected["area"].to_list()
    np.testing.assert_array_equal(got["pred"], expected["pred"])
    np.testing.assert_array_equal(got["mse"], expected["mse"])


def test_in_sample_results_unchanged_by_pop_data(direct, pop):
    joined = direct.join(pop, on="Domain")
    without = _preds(_fit(joined))
    with_pop = _preds(_fit(joined, pop)).filter(pl.col("in_sample"))

    assert without["in_sample"].all()
    np.testing.assert_array_equal(with_pop["pred"], without["pred"])
    np.testing.assert_array_equal(with_pop["mse"], without["mse"])


def test_pop_data_with_only_sampled_areas_adds_nothing(direct, pop):
    joined = direct.join(pop, on="Domain")
    res = _fit(joined, pop.join(direct.select("Domain"), on="Domain"))

    assert res.area_match.n_out_of_sample == 0
    np.testing.assert_array_equal(_preds(res)["pred"], _preds(_fit(joined))["pred"])


def test_match_report(direct, pop):
    res = _fit(direct.join(pop.select("Domain", "cash"), on="Domain"), pop)
    m = res.area_match

    assert (m.keys, m.n_data, m.n_pop, m.n_both, m.n_out_of_sample) == (["Domain"], 84, 94, 84, 10)
    assert m.from_data == ["cash"]
    assert m.from_pop == ["self_empl"]
    assert m.shadowed == ["cash"]
    assert "out-of-sample 10" in str(res)


def test_no_report_without_pop_data(direct, pop):
    assert _fit(direct.join(pop, on="Domain")).area_match is None


@pytest.mark.parametrize("method", ["reml", "ml"])
def test_out_of_sample_mse_exceeds_sigma_u2(direct, pop, method):
    res = _fit(direct, pop, method=method)
    out = _preds(res).filter(~pl.col("in_sample"))
    assert (out["mse"] > res.component("area").est).all()


def test_single_out_of_sample_area(smp, pop):
    one = smp["Domain"].sort()[0]
    res = _fit(smp.filter(pl.col("Domain") != one), pop)
    out = _preds(res).filter(~pl.col("in_sample"))
    assert out["area"].to_list() == [one]


def test_integer_key_widths_are_reconciled(direct, pop):
    codes = {d: i for i, d in enumerate(pop["Domain"].sort().to_list(), start=1)}
    enc = pl.col("Domain").replace_strict(codes)
    d = direct.with_columns(enc.cast(pl.Int32))
    p = pop.with_columns(enc.cast(pl.Int64))

    res = _fit(d, p)
    got = res.to_polars("predictions")
    assert got.schema["area"] == pl.Int32
    assert got.height == 94


def test_bootstrap_covers_out_of_sample_areas(direct, pop):
    analytical = _preds(_fit(direct, pop)).filter(~pl.col("in_sample"))
    boot = _preds(_fit(direct, pop, mse="bootstrap", n_reps=2000, rstate=11)).filter(
        ~pl.col("in_sample")
    )
    # Per-area Monte Carlo sd of a mean of B squared normal errors is sqrt(2/B) ~ 3%;
    # the mean ratio over 10 independent areas has sd ~1%.
    ratio = (boot["mse"] / analytical["mse"]).to_numpy()
    assert abs(ratio.mean() - 1) < 0.05


def test_bootstrap_in_sample_draws_unchanged_by_pop_data(direct, pop):
    joined = direct.join(pop, on="Domain")
    kw = dict(mse="bootstrap", n_reps=200, rstate=3)
    without = _preds(_fit(joined, **kw))
    with_pop = _preds(_fit(joined, pop, **kw)).filter(pl.col("in_sample"))
    # Same draws; the larger compiled graph can differ in the last bit.
    np.testing.assert_allclose(with_pop["mse"], without["mse"], rtol=1e-12)


# --- Guards -----------------------------------------------------------------


def test_key_type_mismatch_raises(direct, pop):
    codes = {d: i for i, d in enumerate(pop["Domain"].sort().to_list(), start=1)}
    p = pop.with_columns(pl.col("Domain").replace_strict(codes))
    with pytest.raises(ModelError, match="Area key types differ"):
        _fit(direct, p)


def test_key_missing_from_pop_data_raises(direct, pop):
    with pytest.raises(ModelError, match="'Domain' is not in pop_data"):
        _fit(direct, pop.rename({"Domain": "district"}))


def test_duplicate_keys_in_pop_data_raise(direct, pop):
    dup = pl.concat([pop, pop.head(2)])
    with pytest.raises(ModelError, match="one row per area; repeated"):
        _fit(direct, dup)


def test_duplicate_keys_in_data_raise_when_matching(direct, pop):
    with pytest.raises(ModelError, match="data must have one row per area"):
        _fit(pl.concat([direct, direct.head(1)]), pop)


def test_null_key_in_pop_data_raises(direct, pop):
    p = pop.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("Domain")).alias("Domain")
    )
    with pytest.raises(ModelError, match="null area key"):
        _fit(direct, p)


def test_sampled_area_missing_from_pop_data_raises_when_covariates_are_there(direct, pop):
    first = direct["Domain"].sort()[0]
    with pytest.raises(ModelError, match=f"sampled areas \\['{first}'\\]"):
        _fit(direct, pop.filter(pl.col("Domain") != first))


def test_sampled_area_missing_from_pop_data_is_fine_when_covariates_are_in_data(direct, pop):
    joined = direct.join(pop, on="Domain")
    first = direct["Domain"].sort()[0]
    res = _fit(joined, pop.filter(pl.col("Domain") != first))
    assert res.area_match.n_both == 83
    assert first in _preds(res).filter(pl.col("in_sample"))["area"].to_list()


def test_covariate_in_neither_frame_raises(direct, pop):
    with pytest.raises(ModelError, match=r"\['nope'\] are in neither"):
        _fit(direct, pop, x=["cash", "nope"])


def test_pop_data_lacking_a_covariate_for_out_of_sample_areas_raises(direct, pop):
    joined = direct.join(pop, on="Domain")
    with pytest.raises(ModelError, match=r"lacks covariates \['self_empl'\]"):
        _fit(joined, pop.drop("self_empl"))


def test_covariate_type_mismatch_raises(direct, pop):
    joined = direct.join(pop, on="Domain")
    with pytest.raises(ModelError, match="'cash' is Float64 for sampled areas but String"):
        _fit(joined, pop.with_columns(pl.col("cash").cast(pl.Utf8)))


def test_null_covariate_out_of_sample_raises_or_is_dropped(direct, pop, oos):
    p = pop.with_columns(
        pl.when(pl.col("Domain") == oos[0]).then(None).otherwise(pl.col("cash")).alias("cash")
    )
    with pytest.raises(ModelError, match=f"Out-of-sample areas \\['{oos[0]}'\\]"):
        _fit(direct, p)

    res = _fit(direct, p, drop_nulls=True)
    assert oos[0] not in _preds(res)["area"].to_list()
    assert res.area_match.n_out_of_sample == 9


def test_category_only_out_of_sample_raises(direct, pop, oos):
    p = pop.with_columns(
        grp=pl.when(pl.col("Domain") == oos[0])
        .then(pl.lit("c"))
        .otherwise(
            pl.when(pl.int_range(pl.len()) % 2 == 0).then(pl.lit("a")).otherwise(pl.lit("b"))
        )
    )
    with pytest.raises(ModelError, match="zero in every sampled area"):
        _fit(direct, p, x=["cash", svy.Cat("grp", ref="a")])


def test_category_present_in_sample_predicts_out_of_sample(direct, pop):
    p = pop.with_columns(
        grp=pl.when(pl.int_range(pl.len()) % 2 == 0).then(pl.lit("a")).otherwise(pl.lit("b"))
    )
    res = _fit(direct, p, x=["cash", svy.Cat("grp", ref="a")])
    assert [fe.term for fe in res.fixed_effects] == ["Intercept", "cash", "grp_b"]
    assert _preds(res).filter(~pl.col("in_sample")).height == 10
