# tests/svy/imputation/test_reimputed_estimates.py
"""Estimates of a variable svy imputed: their variance comes from imputing again in each replicate.

Values, estimates and standard errors come from R (scripts/gen_r_reimputation_reference.R).
The data are simulated (scripts/build_imputation_test_data.py): 5 strata of 4 PSUs.
"""

import json

from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal

import svy

from svy.errors import DataError, EstimationError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

HERE = Path(__file__).parent
DATA = pl.read_csv(HERE.parents[1] / "test_data" / "imputation_24122026.csv")
R = json.loads((HERE / "reimputation_r_reference.json").read_text())
CROSSED = ["x", svy.Cat("g"), svy.Cross("x", svy.Cat("g"))]
REP = {"method": "replication"}

IMPUTERS = {
    "mean": {"method": "mean", "cells": "g"},
    "ratio": {"method": "ratio", "x": "x", "cells": "g"},
    "regression": {"method": "regression", "x": CROSSED},
    "regression_by_g": {"method": "regression", "x": "x", "cells": "g"},
    "hotdeck": {"method": "hotdeck", "cells": "g", "rng": 1},
    "random_regression": {"method": "regression", "x": CROSSED, "add_residual": True, "rng": 1},
}
STATISTICS = {
    "mean": lambda e: e.mean("y", **REP),
    "total_by_g": lambda e: e.total("y", by="g", **REP),
    "mean_where": lambda e: e.mean("y", where=svy.col("x") > 8, **REP),
    "ratio": lambda e: e.ratio("y", "x", **REP),
}


def _sample(replicates, data=DATA):
    sample = svy.Sample(data, svy.Design(stratum="st", psu="psu", wgt="w"))
    if replicates == "jackknife":
        return sample.weighting.create_jk_wgts()
    return sample.update_design(rep_wgts=svy.BootstrapWgts(prefix="b", n_reps=20))


@pytest.fixture
def bootstrap():
    return _sample("bootstrap")


def _in_turn(sample):
    """``e`` drawn within g, then ``y`` predicted from the completed ``e``."""
    x = ["x", svy.Cat("e"), svy.Cross("x", svy.Cat("e"))]
    sample = sample.imputation.impute("e", method="hotdeck", cells="g", rng=2)
    return sample.imputation.impute("y", method="regression", x=x)


def _check(result, reference):
    assert [p.est for p in result.estimates] == pytest.approx(reference["est"], rel=1e-10)
    assert [p.se for p in result.estimates] == pytest.approx(reference["se"], rel=1e-9)


# ── Against R ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("imputer", IMPUTERS)
def test_the_values_are_those_of_r(bootstrap, imputer):
    out = bootstrap.imputation.impute("y", **IMPUTERS[imputer]).data
    assert out["y_imp"].to_list() == pytest.approx(R["values"][imputer], rel=1e-12)


def test_the_random_numbers_are_kept(bootstrap):
    out = bootstrap.imputation.impute("y", **IMPUTERS["hotdeck"]).data
    assert out["__svy_draw_y"].to_list() == DATA["u1"].to_list()


@pytest.mark.parametrize("statistic", STATISTICS)
@pytest.mark.parametrize("imputer", IMPUTERS)
@pytest.mark.parametrize("replicates", ["bootstrap", "jackknife"])
def test_the_standard_errors_are_those_of_r(replicates, imputer, statistic):
    sample = _sample(replicates).imputation.impute("y", **IMPUTERS[imputer])
    result = STATISTICS[statistic](sample.estimation)
    _check(result, R[replicates][imputer][statistic])


@pytest.mark.parametrize("imputer", IMPUTERS)
def test_a_domain_defined_by_the_imputed_variable(imputer):
    sample = _sample("bootstrap", DATA.with_columns(one=1.0)).imputation.impute(
        "y", **IMPUTERS[imputer]
    )
    above = sample.estimation.total("one", where=svy.col("y") > 25, **REP)
    _check(above, R["bootstrap"][imputer]["weight_above"])


@pytest.mark.parametrize("statistic", STATISTICS)
def test_a_variable_imputed_from_an_imputed_one(bootstrap, statistic):
    sample = _in_turn(bootstrap)
    assert sample.data["e_imp"].to_list() == R["values"]["e"]
    assert sample.data["y_imp"].to_list() == pytest.approx(R["values"]["in_turn"], rel=1e-12)
    _check(STATISTICS[statistic](sample.estimation), R["bootstrap"]["in_turn"][statistic])


def test_an_imputed_category(bootstrap):
    est = _in_turn(bootstrap).estimation
    _check(est.prop("e", **REP), R["bootstrap"]["category"]["share_of_e"])
    _check(est.mean("y", by="e", **REP), R["bootstrap"]["category"]["mean_by_e"])


# ── The rest of the result ───────────────────────────────────────────────────


def test_the_result_differs_from_the_ordinary_one_only_in_its_variance(bootstrap):
    sample = bootstrap.imputation.impute("y", **IMPUTERS["mean"])
    ours, naive = (sample.estimation.mean(v, by="g", **REP) for v in ("y", "y_imp"))
    assert ours.variance == "Bootstrap + imputation"
    assert naive.variance == "Bootstrap"
    for a, b in zip(ours.estimates, naive.estimates, strict=True):
        assert (a.est, a.df, a.n, a.by_level) == (b.est, b.df, b.n, b.by_level)
        assert a.fmi is None
        t = (a.uci - a.est) / a.se
        assert t == pytest.approx((b.uci - b.est) / b.se, rel=1e-10)
        assert a.est - a.lci == pytest.approx(a.uci - a.est, rel=1e-10)
        assert a.cv == pytest.approx(a.se / a.est)
    assert ours.design_df == naive.design_df
    assert np.sqrt(np.diag(ours.covariance)) == pytest.approx([p.se for p in ours.estimates])


def test_contrasts_use_the_covariance_of_the_replicates(bootstrap):
    result = _in_turn(bootstrap).estimation.mean("y", by="g", **REP)
    difference = result.contrast({"d": svy.estd(3) - svy.estd(1)}).estimates[0]
    v = result.covariance
    assert v[0, 2] != 0
    assert difference.se == pytest.approx(np.sqrt(v[0, 0] + v[2, 2] - 2 * v[0, 2]))


CALLS = {
    "mean": lambda e, y, **k: e.mean(y, **k),
    "mean by": lambda e, y, **k: e.mean(y, by=["g", "st"], **k),
    "several": lambda e, y, **k: e.mean([y, "x"], where=svy.col("g") < 3, **k),
    "total": lambda e, y, **k: e.total(y, **k),
    "ratio": lambda e, y, **k: e.ratio("x", y, by="g", **k),
    "median": lambda e, y, **k: e.median(y, by="g", **k),
    "quantile": lambda e, y, **k: e.quantile(y, p=[0.1, 0.9], **k),
    "corr": lambda e, y, **k: e.corr([y, "x"], by="g", **k),
    "cov": lambda e, y, **k: e.cov([y, "x"], **k),
    "prop": lambda e, y, **k: e.prop("g", by="st", where=svy.col(y) > 20, **k),
}


@pytest.mark.parametrize("center", ["rep_mean", "estimate"])
@pytest.mark.parametrize("replicates", ["bootstrap", "jackknife"])
@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_nothing_missing_is_the_ordinary_estimate(call, replicates, center):
    # Unequal strata give the jackknife's replicates different coefficients.
    full = DATA.with_columns(y=pl.col("y").fill_null(20.0)).filter(pl.col("psu") != 1)
    sample = _sample(replicates, full)
    rep = sample.design.rep_wgts
    rep = msgspec.structs.replace(rep, variance_center=center)
    sample = sample.update_design(rep_wgts=rep)
    imputed = sample.imputation.impute("y", method="mean")
    assert not imputed.data["y_flag"].any()
    ours, ordinary = call(imputed.estimation, "y", **REP), call(sample.estimation, "y", **REP)
    ours = [ours] if hasattr(ours, "estimates") else list(ours)
    ordinary = [ordinary] if hasattr(ordinary, "estimates") else list(ordinary)
    for a, b in zip(ours, ordinary, strict=True):
        a.variance = b.variance
        assert_frame_equal(a.to_polars(), b.to_polars(), check_exact=False, rel_tol=1e-9)
        assert a.covariance == pytest.approx(b.covariance, rel=1e-8, abs=1e-12, nan_ok=True)
        assert (a._cov_filled, a.design_df) == (b._cov_filled, b.design_df)


def test_other_variables_keep_their_ordinary_estimate(bootstrap):
    sample = bootstrap.imputation.impute("y", **IMPUTERS["mean"])
    y, x = sample.estimation.mean(["y", "x"], **REP)
    ordinary = bootstrap.estimation.mean("x", **REP)
    assert (y.variance, x.variance) == ("Bootstrap + imputation", "Bootstrap")
    assert x.estimates[0].se == ordinary.estimates[0].se
    assert sample.estimation.mean("x").variance == "Taylor"


def test_only_the_rows_asked(bootstrap):
    # Outside where=, the variable stays missing and its rows are no donors.
    asked = svy.col("g") > 1
    sample = bootstrap.imputation.impute("y", method="mean", cells="st", where=asked)
    inside = DATA["g"] > 1
    assert sample.data["y_flag"].to_list() == (inside & DATA["y"].is_null()).to_list()
    assert sample.data["y_imp"].filter(~inside).equals(DATA["y"].filter(~inside).alias("y_imp"))
    first = DATA.filter(inside, pl.col("st") == 1, pl.col("y").is_not_null())
    value = (first["y"] * first["w"]).sum() / first["w"].sum()
    imputed = sample.data.filter(pl.col("y_flag"), pl.col("st") == 1)["y_imp"]
    assert imputed.to_list() == pytest.approx([value] * imputed.len())
    result = sample.estimation.mean("y", where=asked, **REP)
    dropped = sample.estimation.mean("y", by="g", drop_nulls=True, **REP)
    assert result.estimates[0].n == inside.sum()
    assert [p.by_level for p in dropped.estimates][-2:] == [(2,), (3,)]


# ── Replicates without donors ────────────────────────────────────────────────

SMALL = pl.DataFrame(
    {
        "psu": [1, 1, 2, 2, 3, 3],
        "c": [1, 1, 1, 2, 2, 2],
        "y": [1.0, 2.0, None, 6.0, None, 9.0],
        "w": [1.0, 1.0, 2.0, 1.0, 1.0, 3.0],
        "r1": [0.0, 0.0, 3.0, 2.0, 2.0, 4.0],  # cell 1 has no donor left
        "r2": [2.0, 1.0, 1.0, 1.0, 3.0, 0.0],
        "r3": [1.0, 2.0, 2.0, 0.0, 1.0, 5.0],
    }
)


@pytest.mark.parametrize("method", ["mean", "hotdeck"])
def test_a_cell_without_donors_keeps_its_value_and_says_so(method):
    design = svy.Design(wgt="w", rep_wgts=svy.BootstrapWgts(prefix="r", n_reps=3))
    sample = svy.Sample(SMALL, design).imputation.impute("y", method=method, cells="c", rng=3)
    with pytest.warns(svy.errors.EstimationWarning, match="In 1 of the 3 replicates") as caught:
        result = sample.estimation.mean("y", **REP)
    assert [w.message.code for w in caught] == ["IMPUTATION_DONORS_LOST"]
    assert [f.code for f in result.findings] == ["IMPUTATION_DONORS_LOST"]
    full, draws = sample.data["y_imp"], sample.data["__svy_draw_y"]

    def value(row, low, high, w_low, w_high):
        if w_low + w_high == 0:
            return full[row]
        share = w_low / (w_low + w_high)
        if method == "mean":
            return low * share + high * (1 - share)
        return low if draws[row] < share else high

    theta = []
    for r in ("r1", "r2", "r3"):
        w, y = SMALL[r].to_numpy(), SMALL["y"].to_numpy().copy()
        y[2], y[4] = value(2, 1, 2, w[0], w[1]), value(4, 6, 9, w[3], w[5])
        theta.append(w @ y / w.sum())
    assert result.estimates[0].se == pytest.approx(np.std(theta), rel=1e-12)


@pytest.mark.parametrize("method", ["mean", "hotdeck"])
def test_a_cell_without_any_weight_is_no_loss(method, recwarn):
    # In r1 the rows to impute in cell 1 have no weight either.
    data = SMALL.with_columns(r1=pl.when(pl.col("c") == 1).then(0.0).otherwise("r1"))
    design = svy.Design(wgt="w", rep_wgts=svy.BootstrapWgts(prefix="r", n_reps=3))
    sample = svy.Sample(data, design).imputation.impute("y", method=method, cells="c", rng=3)
    assert sample.estimation.mean("y", **REP).findings == []
    assert not [w for w in recwarn if "respondent" in str(w.message)]


def test_a_coefficient_a_replicate_does_not_determine_stays_as_it_was():
    # In r1, level 1 of c keeps its full-sample effect while level 2 is fitted again.
    design = svy.Design(wgt="w", rep_wgts=svy.BootstrapWgts(prefix="r", n_reps=3))
    by_cell = svy.Sample(SMALL, design).imputation.impute("y", method="mean", cells="c")
    by_term = svy.Sample(SMALL, design).imputation.impute("y", method="regression", x=svy.Cat("c"))
    assert by_term.data["y_imp"].to_list() == pytest.approx(by_cell.data["y_imp"].to_list())
    with pytest.warns(svy.errors.EstimationWarning, match="no respondent left"):
        term, cell = (s.estimation.mean("y", by="c", **REP) for s in (by_term, by_cell))
    assert term.estimates[1].se == pytest.approx(cell.estimates[1].se, rel=1e-10)


GONE = pl.DataFrame(
    {
        "c": ["a", "a", "b", "b", "a", "a"],
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "w": [1.0] * 6,
        "r1": [1.0, 2.0, 0.0, 0.0, 1.0, 1.0],  # nobody in b
        "r2": [1.0, 1.0, 1.0, 2.0, 0.0, 1.0],
        "r3": [0.0, 1.0, 2.0, 1.0, 1.0, 1.0],
    }
)


@pytest.mark.parametrize(
    "call",
    [
        lambda e: e.mean("x", by="c", **REP),
        lambda e: e.total("x", by="c", **REP),
        lambda e: e.ratio("x", "w", by="c", **REP),
        lambda e: e.median("x", by="c", **REP),
        lambda e: e.prop("c", **REP),
        lambda e: e.total("c", as_factor=True, **REP),
        lambda e: e.total("x", where=svy.col("c") == "b", **REP),
        lambda e: e.mean("x", where=svy.col("c") == "b", **REP),
    ],
    ids=["mean", "total", "ratio", "median", "prop", "as_factor", "total where", "mean where"],
)
def test_a_level_absent_from_a_replicate_is_as_in_the_ordinary_estimate(call):
    # Nothing is missing, so the ordinary replicate estimate is the reference.
    design = svy.Design(wgt="w", rep_wgts=svy.BootstrapWgts(prefix="r", n_reps=3))
    ordinary = svy.Sample(GONE, design)
    ours = call(ordinary.imputation.impute("c", method="hotdeck").estimation)
    expected = [p.se for p in call(ordinary.estimation).estimates]
    assert [p.se for p in ours.estimates] == pytest.approx(expected, nan_ok=True)
    assert any(se > 0 for se in expected) or np.isnan(expected).all()


def test_a_level_nobody_was_imputed_to_in_a_replicate():
    # Among the last two rows, both imputed, the levels depend on the replicate alone.
    data = GONE.with_columns(c=pl.Series(["a", "a", "b", "b", None, None]))
    design = svy.Design(wgt="w", rep_wgts=svy.BootstrapWgts(prefix="r", n_reps=3))
    sample = svy.Sample(data, design).imputation.impute("c", method="hotdeck", rng=1)
    first, second = sample.data["__svy_draw_c"][4:]
    assert first < 0.25 and 0.5 < second  # a then b in the full sample
    # The share of a among the donors is 1, 0.4 and 0.25 in the three replicates.
    last = {"where": svy.col("x") > 4, **REP}
    in_b = [0, 6, 6]
    in_a = [5 + 6, 0, 5]
    total = sample.estimation.total("x", by="c", **last)
    assert [p.est for p in total.estimates] == [5, 6]
    assert [p.se for p in total.estimates] == pytest.approx([np.std(in_a), np.std(in_b)])
    share = sample.estimation.prop("c", **last)
    assert [p.se for p in share.estimates] == pytest.approx([np.std([1, 0, 0.5])] * 2)
    assert np.isnan(sample.estimation.mean("x", by="c", **last).estimates[1].se)


def test_a_share_of_one_is_noted_once():
    data = GONE.with_columns(c=pl.Series(["a", "a", "a", "a", None, None]))
    design = svy.Design(wgt="w", rep_wgts=svy.BootstrapWgts(prefix="r", n_reps=3))
    sample = svy.Sample(data, design).imputation.impute("c", method="hotdeck", rng=1)
    for _ in range(2):
        result = sample.estimation.prop("c", **REP)
        assert [f.code for f in result.findings] == ["PROP_CI_BOUNDARY"]
    assert [w.var for w in sample.warnings] == ["c"]
    # So is that of another variable in the same call.
    sample = sample.wrangling.mutate({"k": 1})
    for result in sample.estimation.prop(["c", "k"], **REP):
        (finding,) = result.findings
        assert finding.code == "PROP_CI_BOUNDARY"
        assert finding.state in [w.state for w in sample.warnings if w.var == finding.var]
    assert {w.var for w in sample.warnings} == {"c", "k"}


# ── Refusals ─────────────────────────────────────────────────────────────────


# Quantiles of means, and a domain defined by them.
TAYLOR_REFUSES = ("median", "quantile", "prop")


@pytest.mark.parametrize("call", TAYLOR_REFUSES)
def test_taylor_is_refused(bootstrap, call):
    sample = bootstrap.imputation.impute("y", **IMPUTERS["mean"])
    with pytest.raises(EstimationError, match='method="replication"') as err:
        CALLS[call](sample.estimation, "y")
    assert err.value.code == "IMPUTATION_NEEDS_REPLICATION"
    assert err.value.where.startswith("Sample.estimation.")
    assert CALLS[call](sample.estimation, "y_imp") is not None


@pytest.mark.parametrize("call", [c for c in CALLS if c not in TAYLOR_REFUSES])
def test_taylor_accounts_for_the_imputation(bootstrap, call):
    estimation = bootstrap.imputation.impute("y", **IMPUTERS["mean"]).estimation
    result, completed = (CALLS[call](estimation, y) for y in ("y", "y_imp"))
    if call == "several":
        result, completed = result[0], completed[0]
    assert (result.variance, completed.variance) == ("Taylor + imputation", "Taylor")
    assert [p.est for p in result.estimates] == [p.est for p in completed.estimates]
    assert [p.se for p in result.estimates] != [p.se for p in completed.estimates]


def test_a_design_without_replicate_weights_says_how_to_make_them():
    sample = svy.Sample(DATA, svy.Design(wgt="w")).imputation.impute("y", **IMPUTERS["mean"])
    with pytest.raises(svy.errors.DesignError, match="create_") as err:
        sample.estimation.mean("y", **REP)
    assert err.value.code == "REP_WGTS_MISSING"


def test_a_design_effect_is_refused(bootstrap):
    sample = bootstrap.imputation.impute("y", **IMPUTERS["mean"])
    with pytest.raises(EstimationError, match="'y' is imputed") as err:
        sample.estimation.mean("y", deff="wr", **REP)
    assert err.value.code == "IMPUTATION_DEFF_UNDEFINED"


JACKKNIFE_REFUSED = {
    "median": lambda e: e.median("y", **REP),
    "corr": lambda e: e.corr(["y", "x"], **REP),
    "by": lambda e: e.mean("x", by="e", **REP),
    "where": lambda e: e.mean("x", where=svy.col("y") > 20, **REP),
    "prop": lambda e: e.prop("e", **REP),
    "as a factor": lambda e: e.total("e", as_factor=True, **REP),
    "imputed from it": lambda e: e.mean("z", **REP),
}


@pytest.mark.parametrize("call", JACKKNIFE_REFUSED.values(), ids=JACKKNIFE_REFUSED)
def test_what_a_jackknife_cannot_follow_is_refused(call):
    data = DATA.with_columns(z=pl.when(pl.col("e").is_not_null()).then("x"))
    sample = _sample("jackknife", data).imputation.impute("y", **IMPUTERS["hotdeck"])
    sample = sample.imputation.impute("e", method="hotdeck", rng=2)
    sample = sample.imputation.impute("z", method="mean", cells="e")
    with pytest.raises(EstimationError, match="create_bs_wgts") as err:
        call(sample.estimation)
    assert err.value.code == "METHOD_NOT_APPLICABLE"


def test_a_jackknife_refuses_a_variable_imputed_from_a_random_one():
    sample = _sample("jackknife").imputation.impute("y", **IMPUTERS["hotdeck"])
    sample = sample.wrangling.mutate({"z": pl.when(pl.col("st") > 1).then("x")})
    sample = sample.imputation.impute("z", method="regression", x="y")
    with pytest.raises(EstimationError, match="'y' was imputed at random"):
        sample.estimation.ratio("z", "y", **REP)


def test_a_jackknife_follows_any_deterministic_imputation():
    sample = _sample("jackknife").imputation.impute("y", **IMPUTERS["regression"])
    for call in (JACKKNIFE_REFUSED[k] for k in ("median", "corr", "where")):
        assert call(sample.estimation).variance == "Jackknife + imputation"


def test_an_imputed_and_a_declared_variable_do_not_mix(bootstrap):
    sample = bootstrap.imputation.impute("y", **IMPUTERS["mean"])
    sample = sample.imputation.declare("z", y_imputed=["x", "u1"])
    with pytest.raises(DataError, match="'y' was imputed by svy and 'z' was declared") as err:
        sample.estimation.ratio("y", "z", **REP)
    assert err.value.code == "IMPUTATION_COUNT_MISMATCH"


ANALYSES = {
    "GLM.continuous": lambda s: s.glm.continuous("x", x=["g"], where=svy.col("y") > 9),
    "GLM.binary": lambda s: s.glm.binary("bin", x=["y"], **REP),
    "Sample.categorical.ttest": lambda s: s.categorical.ttest("y", group="bin", **REP),
    "Sample.categorical.tabulate": lambda s: s.categorical.tabulate("bin", where=svy.col("y") > 9),
}


@pytest.mark.parametrize("where", ["GLM.continuous", "Sample.categorical.tabulate"])
def test_other_analyses_refuse_taylor(where):
    data = DATA.with_columns(bin=(pl.col("x") > 8).cast(pl.Int8))
    sample = _sample("bootstrap", data).imputation.impute("y", **IMPUTERS["mean"])
    with pytest.raises(DataError, match="name 'y_imp'") as err:
        ANALYSES[where](sample)
    assert (err.value.code, err.value.where) == ("IMPUTATION_NEEDS_REPLICATION", where)


@pytest.mark.parametrize("where", ["GLM.binary", "Sample.categorical.ttest"])
def test_other_analyses_take_it_with_replicate_weights(where):
    data = DATA.with_columns(bin=(pl.col("x") > 8).cast(pl.Int8))
    sample = _sample("bootstrap", data).imputation.impute("y", **IMPUTERS["mean"])
    assert ANALYSES[where](sample).variance == "Bootstrap + imputation"


CHANGES = {
    "rows": lambda s: s.wrangling.filter_records(svy.col("st") > 1),
    "completed values": lambda s: s.wrangling.mutate({"y_imp": svy.col("y_imp") + 0.01}),
    "imputed values": lambda s: s.wrangling.mutate(
        {"y_imp": svy.when(svy.col("y_flag")).then(0.0).otherwise(svy.col("y_imp"))}
    ),
    "observed values": lambda s: s.wrangling.mutate({"y": svy.col("y") + 0.01}),
    "flag": lambda s: s.wrangling.mutate({"y_flag": False}),
    "cells": lambda s: s.wrangling.mutate({"g": 1}),
    "weight": lambda s: s.update_design(wgt="b1", rep_wgts=None).weighting.create_bs_wgts(
        5, rng=1
    ),
}


@pytest.mark.filterwarnings("ignore::svy.errors.SvyWarning")
@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES)
def test_an_imputation_the_data_no_longer_give_is_refused(bootstrap, change):
    sample = change(bootstrap.imputation.impute("y", **IMPUTERS["mean"]))
    with pytest.raises(DataError, match="impute\\(\\) again") as err:
        sample.estimation.mean("y", **REP)
    assert err.value.code == "IMPUTATION_OUTDATED"


@pytest.mark.parametrize("imputer", IMPUTERS)
def test_the_order_of_the_rows_and_the_scale_of_the_weights_do_not_matter(imputer):
    sample = _sample("bootstrap").imputation.impute("y", **IMPUTERS[imputer])
    expected = sample.estimation.mean("y", by="g", **REP)
    moved = sample.wrangling.order_by("x")
    assert moved.data["x"].is_sorted()
    result = moved.estimation.mean("y", by="g", **REP)
    assert [p.se for p in result.estimates] == pytest.approx([p.se for p in expected.estimates])
