import warnings

from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest

from scipy import optimize

from svy.errors import ModelWarning, UsageError
from svy_sae import (
    AR1,
    SAR,
    AreaLevel,
    Independent,
    Indicator,
    LogTransform,
    PairsProx,
    Poverty,
    SAEResults,
    UnitLevel,
    compare,
)
from svy_sae.results import FixedEffect, SAEPred, SAEStats, VarianceComponent, enc_hook


DATA_DIR = Path(__file__).parent / "data"
MILK = dict(area="SmallArea", variance="variance", tol=1e-10, max_iter=1000)
CORN = dict(y="CornHec", area="County", pop_size="PopnSegments", drop_nulls=True)


@pytest.fixture(scope="module")
def milk():
    return pl.read_csv(DATA_DIR / "milk.csv").with_columns(variance=pl.col("SD") ** 2)


@pytest.fixture(scope="module")
def fh(milk):
    return AreaLevel(milk).fh(y="yi", x="MajorArea", **MILK)


@pytest.fixture(scope="module")
def fh_ml(milk):
    return {
        "major": AreaLevel(milk).fh(y="yi", x="MajorArea", method="ml", **MILK),
        "none": AreaLevel(milk).fh(y="yi", x=[], method="ml", **MILK),
    }


@pytest.fixture(scope="module")
def corn():
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv")
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")
    return UnitLevel(smp), pop


def _ml_criteria(y, X, D):
    """Fay-Herriot ML log-likelihood maximized over sigma_u^2 by profiling out beta."""

    def negll(s2):
        V = s2 + D
        beta = np.linalg.solve((X.T / V) @ X, (X.T / V) @ y)
        r = y - X @ beta
        return 0.5 * np.sum(np.log(2 * np.pi * V) + r**2 / V)

    best = optimize.minimize_scalar(negll, bounds=(1e-8, 1.0), method="bounded",
                                    options={"xatol": 1e-12})  # fmt: skip
    ll, k, m = -best.fun, X.shape[1] + 1, len(y)
    return {"log_likelihood": ll, "aic": -2 * ll + 2 * k, "bic": -2 * ll + k * np.log(m),
            "kic": -2 * ll + 3 * k}  # fmt: skip


def _no_warning(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelWarning)
        return fn(*args, **kw)


def _criteria_null(table):
    return all(
        table[c].null_count() == table.height for c in ("log_likelihood", "aic", "bic", "kic")
    )


def test_ml_criteria_match_a_hand_maximized_likelihood(fh_ml, milk):
    table = _no_warning(compare, fh_ml["major"], fh_ml["none"], labels=["major", "none"])
    y, D = milk["yi"].to_numpy(), milk["variance"].to_numpy()
    ones = np.ones((milk.height, 1))
    designs = {"major": np.column_stack([ones, milk["MajorArea"].to_numpy()]), "none": ones}
    for row in table.iter_rows(named=True):
        expected = _ml_criteria(y, designs[row["label"]], D)
        for name, value in expected.items():
            # The likelihood is flat at its maximum, so 1e-6 is far above optimizer error.
            assert row[name] == pytest.approx(value, abs=1e-6)


def test_one_row_per_fit_with_components_and_r2(fh_ml):
    table = compare(fh_ml["major"], fh_ml["none"], labels=["major", "none"])
    assert table["label"].to_list() == ["major", "none"]
    assert table["method"].to_list() == ["ML", "ML"]
    assert table["n_obs"].to_list() == [43, 43]
    assert table["n_areas"].to_list() == [43, 43]
    for row, fit in zip(table.iter_rows(named=True), fh_ml.values()):
        assert row["var_area"] == fit.component("area").est
        assert row["fh_r2"] == fit.diagnostics.test("fh_r2").statistic
        assert row["n_findings"] == len(fit.diagnostics.findings())
    # With only an intercept, x'b explains nothing.
    assert table.filter(pl.col("label") == "none")["adj_r2"].item() == pytest.approx(0, abs=1e-12)


def _hand_fit(cvs, data_key="k", method="ML"):
    return SAEResults(
        level="Area Level",
        y="y",
        model_type="hand",
        stats=SAEStats(method, 3, 3, -1.0, 4.0, 5.0, 6.0, data_key=data_key),
        fixed_effects=[FixedEffect("Intercept", 1.0, 0.1, 10.0, 0.0, 0.8, 1.2)],
        variance_components=[VarianceComponent("area", "variance", 0.5)],
        prediction=[
            SAEPred(
                area=i,
                pred=1.0,
                mse=float("nan") if cv is None else cv**2,
                cv=cv,
                lci=0.0,
                uci=2.0,
            )  # fmt: skip
            for i, cv in enumerate(float("nan") if c is None else c for c in cvs)
        ],
    )


@pytest.mark.parametrize(
    "cvs, cv_max, mean, max_, above",
    [
        ([0.1, 0.25, -0.4], 0.3, 0.25, 0.4, 1),  # a negative estimate has a negative CV
        ([0.1, 0.25, -0.4], 0.2, 0.25, 0.4, 2),
        ([0.1, 0.25, -0.4], 0.25, 0.25, 0.4, 1),  # strictly above, as the CV finding
        ([0.2, None, 0.4], 0.3, 0.3, 0.4, 1),  # an MSE that failed is left out
        ([None, None, None], 0.3, None, None, None),
        ([0.0, 0.0, 0.0], 0.0, 0.0, 0.0, 0),
    ],
)
def test_cv_summary(cvs, cv_max, mean, max_, above):
    row = compare(_hand_fit(cvs), cv_max=cv_max).row(0, named=True)
    if mean is None:
        assert row["mean_cv"] is None and row["max_cv"] is None
    else:
        assert row["mean_cv"] == pytest.approx(mean) and row["max_cv"] == pytest.approx(max_)
    assert row["n_cv_above"] == above
    assert row["n_findings"] is None  # no diagnostics


def test_a_single_fit_has_its_criteria(fh):
    row = _no_warning(compare, fh).row(0, named=True)
    assert row["aic"] == fh.stats.aic and row["label"] == fh.model_type


@pytest.mark.parametrize(
    "change, comparable",
    [
        (dict(mse="bootstrap", n_reps=20, rng=1), True),
        (dict(x=[]), False),  # REML, other fixed effects
        (dict(method="ml"), False),
        (dict(transformation=LogTransform(backtransform="crude")), False),
    ],
)
def test_reml_criteria_need_the_same_model_scale_and_method(fh, change, comparable):
    other = fh.refit(**change)
    if comparable:
        table = _no_warning(compare, fh, other)
        assert table["aic"].to_list() == [fh.stats.aic, other.stats.aic]
        return
    with pytest.warns(ModelWarning, match="not comparable"):
        table = compare(fh, other)
    assert _criteria_null(table)
    assert table["var_area"].null_count() == 0  # the rest of the table stays


@pytest.mark.parametrize(
    "edit, reason",
    [
        (pl.col("variance") * 1.1, "different data"),  # e.g. smoothed variances
        (pl.col("yi") + 1e-12, "different data"),
    ],
)
def test_different_data_is_not_comparable(fh, milk, edit, reason):
    column = edit.meta.output_name()
    other = AreaLevel(milk.with_columns(edit.alias(column))).fh(y="yi", x="MajorArea", **MILK)
    with pytest.warns(ModelWarning, match=reason):
        assert _criteria_null(compare(fh, other))


def test_row_order_does_not_change_the_data(fh, milk):
    shuffled = milk.sample(fraction=1.0, shuffle=True, seed=3)
    other = AreaLevel(shuffled).fh(y="yi", x="MajorArea", **MILK)
    assert other.stats.data_key == fh.stats.data_key
    _no_warning(compare, fh, other)


def test_same_values_on_other_areas_are_other_data(fh, milk):
    swapped = milk.with_columns(pl.col("SmallArea").reverse())
    other = AreaLevel(swapped).fh(y="yi", x="MajorArea", **MILK)
    assert other.stats.data_key != fh.stats.data_key


def test_ml_with_other_covariates_is_comparable_at_unit_level(corn):
    model, pop = corn
    both = model.eblup(x=["CornPix", "SoyBeansPix"], pop_data=pop, method="ml", **CORN)
    one = both.refit(x=["CornPix"])
    table = _no_warning(compare, both, one)
    assert table["aic"].null_count() == 0
    assert {"var_area", "var_residual", "r2_marginal", "r2_conditional"} <= set(table.columns)
    with pytest.warns(ModelWarning, match="different fixed effects"):
        compare(both.refit(method="reml"), one.refit(method="reml"))


def test_unit_and_area_fits_are_not_comparable(fh, corn):
    model, pop = corn
    unit = model.eblup(x=["CornPix"], pop_data=pop, **CORN)
    with pytest.warns(ModelWarning, match="different data"):
        table = compare(fh, unit, labels=["area", "unit"])
    assert _criteria_null(table)
    assert table.filter(pl.col("label") == "unit")["fh_r2"].item() is None
    assert table.filter(pl.col("label") == "area")["var_residual"].item() is None


def test_fits_decoded_from_an_earlier_version_are_not_comparable(fh):
    old = msgspec.structs.replace(fh, stats=msgspec.structs.replace(fh.stats, data_key=None))
    with pytest.warns(ModelWarning, match="do not record"):
        assert _criteria_null(compare(fh, old, labels=["a", "b"]))


def test_ebp_has_a_row_per_indicator():
    smp = pl.read_csv(DATA_DIR / "sae_sample_20251230.csv")
    pop = pl.read_csv(DATA_DIR / "sae_census_20251230.csv")
    fit = UnitLevel(smp).ebp(
        y="income", x=["age", "education"], area="county_id", pop_data=pop,
        indicators=[Indicator.MEAN, Poverty(line=30000.0, measures="headcount")],
        n_mc=5, n_reps=0,
    )  # fmt: skip
    table = compare(fit, fit.refit(transformation="log"), labels=["boxcox", "log"])
    indicators = sorted({p.indicator for p in fit.prediction})
    assert table.height == 4
    assert table.filter(pl.col("label") == "log")["indicator"].sort().to_list() == indicators
    areas = compare(fit, labels=["boxcox"], by="area")
    assert areas.columns[:2] == ["area", "indicator"]
    assert areas.height == len(fit.prediction)


def test_n_areas_counts_fitted_areas_and_n_predicted_all():
    smp = pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")
    pop = pl.read_csv(DATA_DIR / "eusilcA_popAgg.csv")
    fit = AreaLevel(smp).fh(
        y="Mean", x=["cash", "self_empl"], area="Domain", variance="Var_Mean", pop_data=pop
    )
    table = compare(fit)
    assert table.columns[5:7] == ["n_areas", "n_predicted"]
    assert table["n_areas"].item() == smp["Domain"].n_unique() == fit.stats.n_areas
    assert table["n_predicted"].item() == pl.concat([smp["Domain"], pop["Domain"]]).n_unique()


def test_by_area_joins_all_predicted_areas():
    smp = pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")
    pop = pl.read_csv(DATA_DIR / "eusilcA_popAgg.csv")
    model = dict(y="Mean", x=["cash", "self_empl"], area="Domain", variance="Var_Mean")
    sampled = AreaLevel(smp).fh(pop_data=pop.join(smp, on="Domain", how="semi"), **model)
    full = AreaLevel(smp).fh(pop_data=pop, **model)
    table = compare(full, sampled, labels=["full", "sampled"], by="area")
    assert table.columns == ["area", "pred_full", "mse_full", "cv_full",
                             "pred_sampled", "mse_sampled", "cv_sampled"]  # fmt: skip
    assert table.height == pop["Domain"].n_unique()
    assert table["pred_sampled"].null_count() == table.height - smp.height
    assert table["pred_full"].null_count() == 0
    pred = full.to_polars("predictions").sort("area")
    assert table.sort("area")["mse_full"].to_list() == pred["mse"].to_list()


def test_panels_keep_their_periods():
    df = pl.read_csv(DATA_DIR / "rao_yu_panel.csv")
    spec = dict(y="y", x=["x1", "x2"], area="area", time="time", variance="vardir")
    panel = AreaLevel(df).fh(**spec, random=AR1())
    table = compare(panel, panel.refit(x=["x1"]), labels=["both", "x1"], by="area")
    assert table.columns[:2] == ["area", "time"]
    assert table.height == df.height
    row = compare(panel).row(0, named=True)
    assert row["n_areas"] == df["area"].n_unique() and row["n_findings"] is None
    assert {"var_area", "var_area_time", "rho_time"} <= set(row)
    cross = AreaLevel(df.filter(pl.col("time") == df["time"].min())).fh(
        **{k: v for k, v in spec.items() if k != "time"}
    )
    with pytest.raises(UsageError, match="periods"):
        compare(panel, cross, by="area")


def test_spatial_fits_compare_with_independent_ones():
    m = 30
    rng = np.random.default_rng(3)
    x, D = rng.normal(size=m), rng.uniform(0.3, 1.0, m)
    y = 1 + x + rng.normal(size=m) + rng.normal(size=m) * np.sqrt(D)
    ring = pl.DataFrame({"a": np.arange(m), "b": (np.arange(m) + 1) % m})
    ring = pl.concat([ring, ring.select(a="b", b="a")])
    sar = SAR(PairsProx(neighbors=ring, area="a", neighbor="b"))
    data = pl.DataFrame({"a": np.arange(m), "y": y, "x": x, "D": D})
    spatial = AreaLevel(data).fh(y="y", x="x", area="a", variance="D", random=sar, method="ml")
    independent = spatial.refit(random=Independent())
    table = _no_warning(compare, spatial, independent, labels=["sar", "independent"])
    assert table["aic"].null_count() == 0
    assert table.filter(pl.col("label") == "sar")["n_findings"].item() is None
    assert table.filter(pl.col("label") == "sar")["rho_spatial"].item() is not None


def test_area_ids_of_different_types(fh, milk):
    text = milk.with_columns(pl.col("SmallArea").cast(pl.Utf8))
    other = AreaLevel(text).fh(y="yi", x="MajorArea", **MILK)
    with pytest.raises(UsageError, match="different types"):
        compare(fh, other, by="area")


def test_default_labels_tell_equal_models_apart(fh):
    table = compare(fh, fh)
    assert table["label"].to_list() == [fh.model_type, f"{fh.model_type} (2)"]


@pytest.mark.parametrize(
    "args, kw, error, match",
    [
        ((), {}, UsageError, "at least one fit"),
        (("fit",), {}, TypeError, "takes SAEResults, got str"),
        ((None,), {"labels": ["a", "b"]}, UsageError, "1 fits but 2 labels"),
        ((None, None), {"labels": ["a", "a"]}, UsageError, "Repeated labels: \\['a'\\]"),
        ((None,), {"by": "unit"}, UsageError, "by='unit'"),
    ],
)
def test_errors(fh, args, kw, error, match):
    fits = [fh if a is None else a for a in args]
    with pytest.raises(error, match=match):
        compare(*fits, **kw)


def test_the_call_is_not_encoded(fh):
    assert "_call" not in fh.to_dict()
    decoded = msgspec.json.decode(msgspec.json.encode(fh, enc_hook=enc_hook), type=SAEResults)
    assert decoded.stats == fh.stats
