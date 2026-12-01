"""combine_samples — stacking repeated cross-sections and panel waves."""

from __future__ import annotations

import warnings

import msgspec
import polars as pl
import pytest

import svy

from svy.core.enumerations import MeasurementType, MetadataSource
from svy.errors import DesignError, UsageError, WeightingError
from svy.metadata import LabellingCatalog


def _cycle(strat, wgt_scale=1.0, extra=None, wgt_name="w"):
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "strat": strat,
            "psu": [1, 2, 1, 2, 3, 3],
            wgt_name: [x * wgt_scale for x in [10.0, 12.0, 8.0, 9.0, 11.0, 7.0]],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    if extra:
        df = df.with_columns(**extra)
    return df


def _sample(df, wgt_name="w", stratum="strat", psu="psu"):
    return svy.Sample(df, svy.Design(stratum=stratum, psu=psu, wgt=wgt_name))


@pytest.fixture()
def two_cycles():
    return _sample(_cycle([1, 1, 2, 2, 1, 2])), _sample(_cycle([3, 3, 4, 4, 3, 4], 2.0))


# ── basics ──────────────────────────────────────────────────────────────────


def test_average_default_and_design(two_cycles):
    s1, s2 = two_cycles
    c = svy.combine_samples([s1, s2])
    assert c.design.stratum == ("wave", "strat")
    assert c.design.psu == ("psu",)
    assert c.design.wgt == "combined_wgt"
    pop1, pop2 = s1.data["w"].sum(), s2.data["w"].sum()
    assert c.data["combined_wgt"].sum() == pytest.approx((pop1 + pop2) / 2)
    assert sorted(c.data["wave"].unique().to_list()) == [1, 2]


def test_wave_metadata(two_cycles):
    s1, s2 = two_cycles
    c = svy.combine_samples({"2017-2018": s1, "2019-2020": s2})
    meta = c.meta.get("wave")
    assert meta.mtype == MeasurementType.ORDINAL
    assert meta.labels == {1: "2017-2018", 2: "2019-2020"}


def test_default_wave_labels(two_cycles):
    c = svy.combine_samples(list(two_cycles))
    assert c.meta.get("wave").labels == {1: "wave 1", 2: "wave 2"}


def test_average_wgts_false_keeps_weight(two_cycles):
    c = svy.combine_samples(list(two_cycles), average_wgts=False)
    assert c.design.wgt == "combined_wgt"
    assert c.data["combined_wgt"].to_list() == c.data["w"].to_list()


def test_wgt_name_names_the_created_weight(two_cycles):
    c = svy.combine_samples(list(two_cycles), wgt_name="pooled")
    assert c.design.wgt == "pooled"
    assert c.data["pooled"].to_list() == pytest.approx((c.data["w"] / 2).to_list())


def test_waves_may_name_their_weights_differently():
    df1 = _cycle([1, 1, 2, 2, 1, 2])
    df2 = _cycle([1, 1, 2, 2, 1, 2], 2.0, wgt_name="w2")
    with pytest.warns(svy.SvyWarning, match=r"\[COMBINE_COLUMNS_NULL_FILLED\]"):
        c = svy.combine_samples(
            [_sample(df1), _sample(df2, wgt_name="w2")],
            kind="panel",
            case_id="id",
            wgt_name="comb",
        )
    assert c.design.wgt == "comb"
    got = c.data.select("wave", "comb", "w", "w2")
    assert got.filter(pl.col("wave") == 1)["comb"].to_list() == df1["w"].to_list()
    assert got.filter(pl.col("wave") == 2)["comb"].to_list() == df2["w2"].to_list()
    assert got.filter(pl.col("wave") == 2)["w"].null_count() == 6  # null-filled, untouched


def test_mean_invariant_to_averaging(two_cycles):
    ca = svy.combine_samples(list(two_cycles))
    cn = svy.combine_samples(list(two_cycles), average_wgts=False)
    ma = ca.estimation.mean("x").to_polars()
    mn = cn.estimation.mean("x").to_polars()
    assert ma["est"][0] == pytest.approx(mn["est"][0])
    assert ma["se"][0] == pytest.approx(mn["se"][0])


# ── the statistical core: wave-qualified strata ─────────────────────────────


def test_matches_manual_interaction_declaration_with_colliding_codes():
    # DHS-style code reuse: same stratum codes in both rounds.
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([1, 1, 2, 2, 1, 2], 2.0)
    c = svy.combine_samples([_sample(df1), _sample(df2)])

    manual = pl.concat(
        [df1.with_columns(pl.lit(1).alias("wv")), df2.with_columns(pl.lit(2).alias("wv"))]
    ).with_columns((pl.col("w") / 2).alias("w2"))
    ms = svy.Sample(manual, svy.Design(stratum=["wv", "strat"], psu="psu", wgt="w2"))

    for fn in ("mean", "total"):
        got = getattr(c.estimation, fn)("x").to_polars()
        want = getattr(ms.estimation, fn)("x").to_polars()
        assert got["est"][0] == pytest.approx(want["est"][0])
        assert got["se"][0] == pytest.approx(want["se"][0])

    # naive stacking on colliding codes merges unrelated PSUs: different variance
    naive = svy.Sample(manual, svy.Design(stratum="strat", psu="psu", wgt="w2"))
    assert naive.estimation.mean("x").to_polars()["se"][0] != pytest.approx(
        c.estimation.mean("x").to_polars()["se"][0]
    )


# ── design-role alignment ───────────────────────────────────────────────────


def test_differing_design_names_error_with_rename_hint():
    df1 = _cycle([1, 1, 2, 2, 1, 2])
    df2 = _cycle([3, 3, 4, 4, 3, 4]).rename({"strat": "SDMVSTRA"})
    s2 = _sample(df2, stratum="SDMVSTRA")
    with pytest.raises(DesignError, match="rename_columns"):
        svy.combine_samples([_sample(df1), s2])


def test_upfront_rename_then_combine():
    df1 = _cycle([1, 1, 2, 2, 1, 2])
    df2 = _cycle([3, 3, 4, 4, 3, 4]).rename({"strat": "SDMVSTRA"})
    s2 = _sample(df2, stratum="SDMVSTRA").wrangling.rename_columns({"SDMVSTRA": "strat"})
    c = svy.combine_samples([_sample(df1), s2])
    assert c.design.stratum == ("wave", "strat")
    assert "SDMVSTRA" not in c.data.columns


def test_missing_role_errors(two_cycles):
    s1, _ = two_cycles
    no_stratum = svy.Sample(_cycle([3, 3, 4, 4, 3, 4]), svy.Design(psu="psu", wgt="w"))
    with pytest.raises(DesignError, match="role 'stratum'"):
        svy.combine_samples([s1, no_stratum])


def test_mixed_clustering_errors_by_default(two_cycles):
    s1, _ = two_cycles
    unclustered = svy.Sample(
        _cycle([3, 3, 4, 4, 3, 4], 2.0).drop("psu"), svy.Design(stratum="strat", wgt="w")
    )
    with pytest.raises(DesignError, match="on_mixed_design"):
        svy.combine_samples([s1, unclustered])


# The lacking wave has no column for the missing role, so it is null-filled.
NULL_FILLED_EXPECTED = pytest.mark.filterwarnings(
    r"ignore:\[COMBINE_COLUMNS_NULL_FILLED\]:svy.SvyWarning"
)


@NULL_FILLED_EXPECTED
def test_mixed_clustering_opt_in(two_cycles):
    # a wave with no PSU is a complete design (element sampling); independent
    # stacking keeps each wave's variance structure self-contained
    s1, _ = two_cycles
    df2 = _cycle([3, 3, 4, 4, 3, 4], 2.0)
    unclustered = svy.Sample(df2.drop("psu"), svy.Design(stratum="strat", wgt="w"))
    with pytest.warns(UserWarning, match="element-sampled"):
        c = svy.combine_samples([s1, unclustered], on_mixed_design="warn")

    manual = _sample(
        df2.drop("psu").with_row_index("psu").with_columns(pl.col("psu").cast(pl.Int64))
    )
    ref = svy.combine_samples([s1, manual])

    got = c.estimation.mean("x").to_polars()
    want = ref.estimation.mean("x").to_polars()
    assert got["est"][0] == pytest.approx(want["est"][0])
    assert got["se"][0] == pytest.approx(want["se"][0])

    quiet = svy.combine_samples([s1, unclustered], on_mixed_design="ignore")
    assert quiet.estimation.mean("x").to_polars()["se"][0] == pytest.approx(want["se"][0])


@NULL_FILLED_EXPECTED
def test_mixed_stratification_opt_in(two_cycles):
    # stratified vs not: an unstratified wave is one stratum, materialized as a
    # constant column (design columns cannot hold nulls)
    s1, _ = two_cycles
    df2 = _cycle([3, 3, 4, 4, 3, 4], 2.0)
    unstratified = svy.Sample(df2.drop("strat"), svy.Design(psu="psu", wgt="w"))
    with pytest.warns(UserWarning, match="no stratum"):
        c = svy.combine_samples([s1, unstratified], on_mixed_design="warn")

    # self-describing String encoding: real codes as strings, "__single__" fill
    strat_vals = c.data.filter(pl.col("wave") == 2)["combined_strat"].unique().to_list()
    assert strat_vals == ["__single__"]
    assert set(c.data.filter(pl.col("wave") == 1)["combined_strat"].to_list()) == {"1", "2"}

    manual = _sample(df2.with_columns(pl.lit(9, dtype=pl.Int64).alias("strat")))
    ref = svy.combine_samples([s1, manual])

    got = c.estimation.mean("x").to_polars()
    want = ref.estimation.mean("x").to_polars()
    assert got["est"][0] == pytest.approx(want["est"][0])
    assert got["se"][0] == pytest.approx(want["se"][0])


def test_mixed_design_writes_new_columns_never_clobbers(two_cycles):
    # the wave declares no psu but its DATA has a psu column — the combined
    # encoding goes into combined_psu; the user's psu column stays untouched
    s1, _ = two_cycles
    df2 = _cycle([3, 3, 4, 4, 3, 4], 2.0)
    undeclared = svy.Sample(df2, svy.Design(stratum="strat", wgt="w"))
    with pytest.warns(UserWarning, match="combined_psu"):
        c = svy.combine_samples([s1, undeclared], on_mixed_design="warn")
    assert c.design.psu == ("combined_psu",)
    assert c.data.filter(pl.col("wave") == 2)["psu"].to_list() == df2["psu"].to_list()

    # the new name is subject to the usual no-overwrite rule
    colliding = svy.Sample(
        df2.drop("psu").with_columns(pl.lit(0).alias("combined_psu")),
        svy.Design(stratum="strat", wgt="w"),
    )
    with pytest.raises(DesignError, match="already has"):
        svy.combine_samples([s1, colliding], on_mixed_design="warn")


def test_column_playing_two_roles_across_waves_errors():
    # 'psu' is the PSU in wave 1 but a stratum component in wave 2 — one name,
    # two meanings; caught before the combined_<col> names could collide
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([3, 3, 4, 4, 3, 4], 2.0)
    s1 = svy.Sample(df1, svy.Design(psu="psu", wgt="w"))
    s2 = svy.Sample(df2, svy.Design(stratum=("strat", "psu"), wgt="w"))
    with pytest.raises(DesignError, match="different design roles"):
        svy.combine_samples([s1, s2], on_mixed_design="warn")


def test_missing_psu_shared_mode_errors():
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([1, 1, 2, 2, 1, 2], 2.0)
    unclustered = svy.Sample(df2.drop("psu"), svy.Design(stratum="strat", wgt="w"))
    with pytest.raises(DesignError, match="role 'psu'"):
        svy.combine_samples([_sample(df1), unclustered], kind="panel", case_id="id")


def test_knob_does_not_relax_shared_mode():
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([1, 1, 2, 2, 1, 2], 2.0)
    unclustered = svy.Sample(df2.drop("psu"), svy.Design(stratum="strat", wgt="w"))
    with pytest.raises(DesignError, match="role 'psu'"):
        svy.combine_samples(
            [_sample(df1), unclustered], kind="panel", case_id="id", on_mixed_design="warn"
        )


@NULL_FILLED_EXPECTED
def test_srs_wave_missing_both_roles(two_cycles):
    # one wave is a plain SRS: no strata, no PSU — both translations at once
    s1, _ = two_cycles
    df2 = _cycle([3, 3, 4, 4, 3, 4], 2.0)
    srs = svy.Sample(df2.drop("strat", "psu"), svy.Design(wgt="w"))
    with pytest.warns(UserWarning, match="no stratum.*no psu"):
        c = svy.combine_samples([s1, srs], on_mixed_design="warn")

    manual = _sample(
        df2.drop("strat", "psu")
        .with_columns(pl.lit(9, dtype=pl.Int64).alias("strat"))
        .with_row_index("psu")
        .with_columns(pl.col("psu").cast(pl.Int64))
    )
    ref = svy.combine_samples([s1, manual])
    got = c.estimation.mean("x").to_polars()
    want = ref.estimation.mean("x").to_polars()
    assert got["est"][0] == pytest.approx(want["est"][0])
    assert got["se"][0] == pytest.approx(want["se"][0])


@NULL_FILLED_EXPECTED
def test_first_sample_is_the_lacking_wave():
    # canonical names and the donor frame come from a LATER sample
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([3, 3, 4, 4, 3, 4], 2.0)
    unclustered = svy.Sample(df1.drop("psu"), svy.Design(stratum="strat", wgt="w"))
    with pytest.warns(UserWarning, match=r"sample\(s\) \[1\]"):
        c = svy.combine_samples([unclustered, _sample(df2)], on_mixed_design="warn")
    assert c.design.psu == ("combined_psu",)

    manual = _sample(
        df1.drop("psu").with_row_index("psu").with_columns(pl.col("psu").cast(pl.Int64))
    )
    ref = svy.combine_samples([manual, _sample(df2)])
    assert c.estimation.mean("x").to_polars()["se"][0] == pytest.approx(
        ref.estimation.mean("x").to_polars()["se"][0]
    )


@NULL_FILLED_EXPECTED
def test_three_waves_lacking_different_roles(two_cycles):
    s1, _ = two_cycles
    unclustered = svy.Sample(
        _cycle([3, 3, 4, 4, 3, 4], 2.0).drop("psu"), svy.Design(stratum="strat", wgt="w")
    )
    unstratified = svy.Sample(
        _cycle([5, 5, 6, 6, 5, 6], 3.0).drop("strat"), svy.Design(psu="psu", wgt="w")
    )
    with pytest.warns(UserWarning, match=r"no stratum.*no psu"):
        c = svy.combine_samples([s1, unclustered, unstratified], on_mixed_design="warn")
    assert sorted(c.data["wave"].unique().to_list()) == [1, 2, 3]
    assert c.estimation.mean("x").to_polars()["se"][0] > 0


@NULL_FILLED_EXPECTED
def test_string_psu_codes_get_string_element_ids(two_cycles):
    df1 = _cycle([1, 1, 2, 2, 1, 2]).with_columns(pl.col("psu").cast(pl.String))
    df2 = _cycle([3, 3, 4, 4, 3, 4], 2.0)
    unclustered = svy.Sample(df2.drop("psu"), svy.Design(stratum="strat", wgt="w"))
    with pytest.warns(UserWarning, match="element-sampled"):
        c = svy.combine_samples([_sample(df1), unclustered], on_mixed_design="warn")
    assert c.data.schema["combined_psu"] == pl.String


def test_knob_does_not_relax_other_roles(two_cycles):
    s1, _ = two_cycles
    df2 = _cycle([3, 3, 4, 4, 3, 4], 2.0).with_columns(pl.lit(1).alias("ssu"))
    with_ssu = svy.Sample(df2, svy.Design(stratum="strat", psu="psu", ssu="ssu", wgt="w"))
    with pytest.raises(DesignError, match="role 'ssu'"):
        svy.combine_samples([s1, with_ssu], on_mixed_design="warn")

    no_wgt = svy.Sample(_cycle([3, 3, 4, 4, 3, 4]), svy.Design(stratum="strat", psu="psu"))
    with pytest.raises(DesignError, match="role 'wgt'"):
        svy.combine_samples([s1, no_wgt], on_mixed_design="warn")


def test_name_mismatch_among_declaring_waves_still_errors(two_cycles):
    s1, _ = two_cycles
    unclustered = svy.Sample(
        _cycle([3, 3, 4, 4, 3, 4], 2.0).drop("psu"), svy.Design(stratum="strat", wgt="w")
    )
    renamed = _sample(_cycle([5, 5, 6, 6, 5, 6], 3.0).rename({"psu": "cluster"}), psu="cluster")
    with pytest.raises(DesignError, match="rename_columns"):
        svy.combine_samples([s1, unclustered, renamed], on_mixed_design="warn")


@NULL_FILLED_EXPECTED
def test_multicolumn_stratum_with_lacking_wave():
    df1 = _cycle([1, 1, 2, 2, 1, 2]).with_columns(pl.lit(1, dtype=pl.Int64).alias("region"))
    s1 = svy.Sample(df1, svy.Design(stratum=["region", "strat"], psu="psu", wgt="w"))
    df2 = _cycle([3, 3, 4, 4, 3, 4], 2.0).drop("strat")
    unstratified = svy.Sample(df2, svy.Design(psu="psu", wgt="w"))
    with pytest.warns(UserWarning, match="no stratum"):
        c = svy.combine_samples([s1, unstratified], on_mixed_design="warn")
    assert c.design.stratum == ("wave", "combined_region", "combined_strat")
    assert c.data.filter(pl.col("wave") == 2)["combined_region"].null_count() == 0
    assert c.data.filter(pl.col("wave") == 2)["combined_strat"].null_count() == 0


def test_all_waves_unclustered_no_warning():
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([3, 3, 4, 4, 3, 4], 2.0)
    a = svy.Sample(df1.drop("psu"), svy.Design(stratum="strat", wgt="w"))
    b = svy.Sample(df2.drop("psu"), svy.Design(stratum="strat", wgt="w"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = svy.combine_samples([a, b])  # no mixing, no knob needed
    assert c.design.psu is None
    assert c.design.stratum == ("wave", "strat")


def test_no_mismatch_no_false_warning(two_cycles):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        svy.combine_samples(list(two_cycles), on_mixed_design="warn")


def test_invalid_on_mixed_design_value(two_cycles):
    with pytest.raises(UsageError, match="on_mixed_design"):
        svy.combine_samples(list(two_cycles), on_mixed_design="warning")


# ── wave-column reuse ───────────────────────────────────────────────────────


def test_reuses_existing_wave_column():
    s1 = _sample(_cycle([1, 1, 2, 2, 1, 2], extra={"cycle": pl.lit(5)}))
    s2 = _sample(_cycle([3, 3, 4, 4, 3, 4], extra={"cycle": pl.lit(6)}))
    c = svy.combine_samples([s1, s2], wave_name="cycle")
    assert sorted(c.data["cycle"].unique().to_list()) == [5, 6]
    assert c.design.stratum == ("cycle", "strat")
    assert c.meta.get("cycle").mtype == MeasurementType.ORDINAL


def test_reused_wave_column_must_increase_with_caller_order():
    s1 = _sample(_cycle([1, 1, 2, 2, 1, 2], extra={"cycle": pl.lit(6)}))
    s2 = _sample(_cycle([3, 3, 4, 4, 3, 4], extra={"cycle": pl.lit(5)}))
    with pytest.raises(DesignError, match="not increasing"):
        svy.combine_samples([s1, s2], wave_name="cycle")


def test_wave_column_in_some_inputs_errors(two_cycles):
    _, s2 = two_cycles
    s1 = _sample(_cycle([1, 1, 2, 2, 1, 2], extra={"cycle": pl.lit(5)}))
    with pytest.raises(DesignError, match="some inputs"):
        svy.combine_samples([s1, s2], wave_name="cycle")


def test_nonconstant_wave_column_errors():
    df1 = _cycle([1, 1, 2, 2, 1, 2]).with_columns(pl.Series("cycle", [5, 5, 5, 6, 5, 5]))
    s2 = _sample(_cycle([3, 3, 4, 4, 3, 4], extra={"cycle": pl.lit(6)}))
    with pytest.raises(DesignError, match="one non-null value"):
        svy.combine_samples([_sample(df1), s2], wave_name="cycle")


def test_numeric_labels_out_of_order_warn(two_cycles):
    with pytest.warns(UserWarning, match="not increasing"):
        svy.combine_samples(dict(zip(["2024", "2023"], two_cycles)))


# ── column harmonization ────────────────────────────────────────────────────


def test_diagonal_concat_warns_on_null_filled(two_cycles):
    s1, _ = two_cycles
    s2 = _sample(_cycle([3, 3, 4, 4, 3, 4], extra={"newvar": pl.lit(9)}))
    with pytest.warns(UserWarning, match="null-filled"):
        c = svy.combine_samples([s1, s2])
    assert c.data.filter(pl.col("wave") == 1)["newvar"].null_count() == 6


def test_dtype_conflict_errors(two_cycles):
    s1, _ = two_cycles
    s2 = _sample(_cycle([3, 3, 4, 4, 3, 4], extra={"x": pl.col("x").cast(pl.Int64)}))
    with pytest.raises(DesignError, match="conflicting dtypes"):
        svy.combine_samples([s1, s2])


def test_value_label_conflict_drops_and_warns(two_cycles):
    s1, s2 = two_cycles
    s1.meta.set_value_labels({"x": {1: "low", 2: "high"}})
    s2.meta.set_value_labels({"x": {1: "bottom", 2: "top"}})
    with pytest.warns(UserWarning, match="Value labels conflict"):
        c = svy.combine_samples([s1, s2])
    meta = c.meta.get("x")
    assert meta is None or not meta.labels


def test_full_variable_meta_carried(two_cycles):
    # mtype, unit, notes, categories survive the combine — not just labels
    s1, s2 = two_cycles
    s1.meta.set_type("x", MeasurementType.NOMINAL)
    s1.meta.set(
        "x",
        msgspec.structs.replace(
            s1.meta.get("x"), unit="kg", notes="measured twice", source=MetadataSource.USER
        ),
    )
    c = svy.combine_samples([s1, s2])
    assert c.meta.get("x").mtype == MeasurementType.NOMINAL
    assert c.meta.get("x").unit == "kg"
    assert c.meta.get("x").notes == "measured twice"


def test_mtype_conflict_warns_first_wins(two_cycles):
    s1, s2 = two_cycles
    s1.meta.set_type("x", MeasurementType.NOMINAL)
    s2.meta.set_type("x", MeasurementType.ORDINAL)
    with pytest.warns(UserWarning, match="Measurement types disagree"):
        c = svy.combine_samples([s1, s2])
    assert c.meta.get("x").mtype == MeasurementType.NOMINAL


def test_shared_catalog_and_scheme_refs_carried(two_cycles):
    s1, s2 = two_cycles
    catalog = LabellingCatalog().add_scheme(concept="yn", mapping={1: "yes", 2: "no"})
    s1.meta.catalog = catalog
    s2.meta.catalog = catalog
    s1.meta.set_scheme({"x": "yn"})
    s2.meta.set_scheme({"x": "yn"})
    c = svy.combine_samples([s1, s2])
    assert c.meta.catalog is catalog
    assert c.meta.value_labels["x"] == {1: "yes", 2: "no"}
    assert c.meta.get("x").scheme_ref is not None


def test_differing_catalogs_materialize_labels(two_cycles):
    s1, s2 = two_cycles
    cat1 = LabellingCatalog().add_scheme(concept="yn", mapping={1: "yes", 2: "no"})
    cat2 = LabellingCatalog().add_scheme(concept="yn", mapping={1: "yes", 2: "no"})
    s1.meta.catalog = cat1
    s2.meta.catalog = cat2
    s1.meta.set_scheme({"x": "yn"})
    s2.meta.set_scheme({"x": "yn"})
    with pytest.warns(UserWarning, match="different labelling catalogs"):
        c = svy.combine_samples([s1, s2])
    assert c.meta.catalog is None
    assert c.meta.get("x").scheme_ref is None
    assert c.meta.get("x").labels == {1: "yes", 2: "no"}


def test_scheme_vs_direct_label_conflict_dropped(two_cycles):
    # scheme-resolved labels count in conflict detection, not just direct ones
    s1, s2 = two_cycles
    catalog = LabellingCatalog().add_scheme(concept="yn", mapping={1: "YES", 2: "NO"})
    s1.meta.catalog = catalog
    s1.meta.set_scheme({"x": "yn"})
    s2.meta.set_value_labels({"x": {1: "male", 2: "female"}})
    with pytest.warns(UserWarning, match="Value labels conflict"):
        c = svy.combine_samples([s1, s2])
    assert "x" not in c.meta.value_labels


def test_sample_names_propagate(two_cycles):
    s1, s2 = two_cycles
    s1.name = "nhanes-2017"
    c = svy.combine_samples([s1, s2])
    assert c.name == "nhanes-2017 + s2"


def test_identical_value_labels_merge(two_cycles):
    s1, s2 = two_cycles
    s1.meta.set_value_labels({"x": {1: "low", 2: "high"}})
    s2.meta.set_value_labels({"x": {1: "low", 2: "high"}})
    s1.meta.set_var_labels({"x": "The X"})
    c = svy.combine_samples([s1, s2])
    assert c.meta.get("x").labels == {1: "low", 2: "high"}
    assert c.meta.get("x").label == "The X"


# ── panel mode ──────────────────────────────────────────────────────────────


def test_panel_identical_units():
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([1, 1, 2, 2, 1, 2], 2.0)
    c = svy.combine_samples([_sample(df1), _sample(df2)], kind="panel", case_id="id")
    assert c.design.stratum == ("strat",)  # NOT wave-qualified
    assert c.design.wgt == "combined_wgt"  # average_wgts resolves to False: each wave's own w
    assert c.design.case_id == "id"
    assert c.design.wave == "wave"
    assert c.design.psu == ("psu",)


def test_panel_units_absent_from_wave1_error(two_cycles):
    with pytest.raises(DesignError, match="absent from sample 1"):
        svy.combine_samples(list(two_cycles), kind="panel", case_id="id")


def test_panel_rejects_average(two_cycles):
    with pytest.raises(DesignError, match="half a person"):
        svy.combine_samples(list(two_cycles), kind="panel", average_wgts=True)


def test_panel_requires_case_id():
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([1, 1, 2, 2, 1, 2], 2.0)
    with pytest.raises(DesignError, match="case_id"):
        svy.combine_samples([_sample(df1), _sample(df2)], kind="panel")


def test_panel_case_id_taken_from_designs():
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([1, 1, 2, 2, 1, 2], 2.0)
    d = svy.Design(stratum="strat", psu="psu", wgt="w", case_id="id")
    c = svy.combine_samples([svy.Sample(df1, d), svy.Sample(df2, d)], kind="panel")
    assert c.design.case_id == "id"


def test_case_id_not_kept_on_cross_sections(two_cycles):
    s1, s2 = two_cycles
    c = svy.combine_samples([s1, s2], kind="cross_sectional", case_id="id")
    assert c.design.case_id is None  # ids repeat across the stacked waves
    assert c.design.wave == "wave"
    assert c.design.stratum == ("wave", "strat")


def test_cross_sections_keep_a_unique_declared_case_id():
    df1 = _cycle([1, 1, 2, 2, 1, 2])
    df2 = _cycle([3, 3, 4, 4, 3, 4]).with_columns(pl.col("id") + 10)
    d = svy.Design(stratum="strat", psu="psu", wgt="w", case_id="id")
    c = svy.combine_samples([svy.Sample(df1, d), svy.Sample(df2, d)])
    assert c.design.case_id == "id"


def test_units_keyword_removed(two_cycles):
    with pytest.raises(TypeError):
        svy.combine_samples(list(two_cycles), units="shared")  # type: ignore[call-arg]


def test_invalid_kind(two_cycles):
    with pytest.raises(DesignError, match="kind"):
        svy.combine_samples(list(two_cycles), kind="shared")  # type: ignore[arg-type]


def test_panel_case_id_missing_from_a_wave():
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([1, 1, 2, 2, 1, 2], 2.0).drop("id")
    with pytest.raises(DesignError, match="missing from sample"):
        svy.combine_samples([_sample(df1), _sample(df2)], kind="panel", case_id="id")


def test_panel_case_id_dtype_conflict():
    df1 = _cycle([1, 1, 2, 2, 1, 2])
    df2 = _cycle([1, 1, 2, 2, 1, 2], 2.0).with_columns(pl.col("id").cast(pl.String))
    with pytest.raises(DesignError, match="conflicting dtypes"):
        svy.combine_samples([_sample(df1), _sample(df2)], kind="panel", case_id="id")


def test_panel_case_id_nulls():
    df1 = _cycle([1, 1, 2, 2, 1, 2])
    df2 = _cycle([1, 1, 2, 2, 1, 2], 2.0).with_columns(
        pl.when(pl.col("id") == 3).then(None).otherwise(pl.col("id")).alias("id")
    )
    with pytest.raises(DesignError, match="nulls"):
        svy.combine_samples([_sample(df1), _sample(df2)], kind="panel", case_id="id")


def test_panel_case_id_duplicated_within_wave():
    df1 = _cycle([1, 1, 2, 2, 1, 2])
    df2 = _cycle([1, 1, 2, 2, 1, 2], 2.0).with_columns(pl.Series("id", [1, 1, 3, 4, 5, 6]))
    with pytest.raises(DesignError, match="not unique in sample 2"):
        svy.combine_samples([_sample(df1), _sample(df2)], kind="panel", case_id="id")


def test_panel_empty_overlap_errors():
    df1 = _cycle([1, 1, 2, 2, 1, 2])
    df2 = _cycle([1, 1, 2, 2, 1, 2], 2.0).with_columns(pl.col("id") + 10)
    with pytest.raises(DesignError, match="no case of wave"):
        svy.combine_samples([_sample(df1), _sample(df2)], kind="panel", case_id="id")


def test_panel_small_overlap_warns():
    df1 = _cycle([1, 1, 2, 2, 1, 2])
    # only ids 1 and 2 continue: 2 of 6 < 50%
    df2 = _cycle([1, 1, 2, 2, 1, 2], 2.0).with_columns(pl.Series("id", [1, 2, 13, 14, 15, 16]))
    with pytest.warns(UserWarning, match="Small panel overlap"):
        c = svy.combine_samples([_sample(df1), _sample(df2)], kind="panel", case_id="id")
    assert c.n_records == 12


def test_panel_design_column_varies_within_case():
    df1 = _cycle([1, 1, 2, 2, 1, 2])
    df2 = _cycle([1, 1, 2, 2, 1, 2], 2.0).with_columns(pl.Series("psu", [2, 1, 1, 2, 3, 3]))
    with pytest.raises(DesignError, match="vary within case_id"):
        svy.combine_samples([_sample(df1), _sample(df2)], kind="panel", case_id="id")


def test_panel_lost_psu_warns():
    df1 = _cycle([1, 1, 2, 2, 1, 2])
    df2 = _cycle([1, 1, 2, 2, 1, 2], 2.0).filter(pl.col("psu") != 3)
    with pytest.warns(UserWarning, match="have no row in sample 2"):
        c = svy.combine_samples([_sample(df1), _sample(df2)], kind="panel", case_id="id")
    assert c.n_records == 10


def test_panel_accepts_identical_replicate_designs():
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([1, 1, 2, 2, 1, 2], 2.0)
    s1 = _sample(df1).weighting.create_jk_wgts()
    rep_cols = s1.design.rep_wgts.columns
    reps = s1.data.select(["id", *rep_cols])
    s2 = svy.Sample(df2.join(reps, on="id"), s1.design)
    c = svy.combine_samples([s1, s2], kind="panel", case_id="id")
    # Same replicates, now paired with the combined weight.
    assert c.design.rep_wgts == msgspec.structs.replace(s1.design.rep_wgts, wgt=c.design.wgt)


def test_panel_rejects_replicates_varying_within_case():
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([1, 1, 2, 2, 1, 2], 2.0)
    s1 = _sample(df1).weighting.create_jk_wgts()
    s2 = _sample(df2).weighting.create_jk_wgts()
    with pytest.raises(DesignError, match="replicate weight columns vary"):
        svy.combine_samples([s1, s2], kind="panel", case_id="id")


def test_panel_rejects_differing_replicate_designs(two_cycles):
    df1, df2 = _cycle([1, 1, 2, 2, 1, 2]), _cycle([1, 1, 2, 2, 1, 2], 2.0)
    s1 = _sample(df1).weighting.create_jk_wgts()
    with pytest.raises(DesignError, match="different replicate-weight designs"):
        svy.combine_samples([s1, _sample(df2)], kind="panel", case_id="id")


# ── guards ──────────────────────────────────────────────────────────────────


def test_needs_two_samples(two_cycles):
    with pytest.raises(DesignError, match="at least 2"):
        svy.combine_samples([two_cycles[0]])


def test_wgt_name_collision(two_cycles):
    s1, _ = two_cycles
    s2 = _sample(_cycle([3, 3, 4, 4, 3, 4], extra={"combined_wgt": pl.lit(1.0)}))
    with pytest.raises(DesignError, match="combined_wgt"):
        svy.combine_samples([s1, s2])


def test_replicate_designs_rejected(two_cycles):
    s1, s2 = two_cycles
    s1r = s1.weighting.create_jk_wgts()
    with pytest.raises(DesignError, match="replicate"):
        svy.combine_samples([s1r, s2])


# ── normalize(factor=) companion ────────────────────────────────────────────


def test_normalize_factor_scales_weights(two_cycles):
    s1, _ = two_cycles
    out = s1.weighting.normalize(factor=4 / 6)
    assert out.data["norm_wgt"].sum() == pytest.approx(s1.data["w"].sum() * 4 / 6)
    assert out.design.wgt == "norm_wgt"
    assert out.design.wgt_adjustment.kind == "normalization"


def test_normalize_factor_exclusive(two_cycles):
    s1, _ = two_cycles
    with pytest.raises(WeightingError, match="factor"):
        s1.weighting.normalize(factor=0.5, cells="strat")
    with pytest.raises(WeightingError):
        s1.weighting.normalize(factor=0.0)


def test_nchs_multispan_recipe(two_cycles):
    s1, s2 = two_cycles
    a = s1.weighting.normalize(factor=4 / 6)
    b = s2.weighting.normalize(factor=2 / 6)
    c = svy.combine_samples([a, b], average_wgts=False)
    want = s1.data["w"].sum() * 4 / 6 + s2.data["w"].sum() * 2 / 6
    assert c.data["norm_wgt"].sum() == pytest.approx(want)


# ── R parity ────────────────────────────────────────────────────────────────


def test_nhanes_two_cycle_stack_matches_r_svydesign():
    """nhanes.csv split into two cycle-distinct pseudo-cycles (lower/upper
    strata halves), combined with the default WTMEC2YR/2. Reference from
    R survey 4.5 on the manually stacked frame:

        stacked$wtc <- stacked$WTMEC2YR / 2
        d <- svydesign(ids=~SDMVPSU, strata=~interaction(cycle, SDMVSTRA),
                       weights=~wtc, data=stacked, nest=TRUE)
        svymean(~HI_CHOL, d, na.rm=TRUE); svytotal(~HI_CHOL, d, na.rm=TRUE)
    """
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "test_data" / "nhanes.csv"
    df = pl.read_csv(path, null_values=["NA"])
    strata = sorted(df["SDMVSTRA"].unique().to_list())
    half = strata[: len(strata) // 2]
    design = svy.Design(stratum="SDMVSTRA", psu="SDMVPSU", wgt="WTMEC2YR")
    s1 = svy.Sample(df.filter(pl.col("SDMVSTRA").is_in(half)), design)
    s2 = svy.Sample(df.filter(~pl.col("SDMVSTRA").is_in(half)), design)
    c = svy.combine_samples([s1, s2])

    m = c.estimation.mean("HI_CHOL", drop_nulls=True).to_polars()
    assert m["est"][0] == pytest.approx(0.112142956350, abs=1e-9)
    assert m["se"][0] == pytest.approx(0.005445839699, abs=1e-9)
    t = c.estimation.total("HI_CHOL", drop_nulls=True).to_polars()
    assert t["est"][0] == pytest.approx(14317622.627336, abs=1e-3)
    assert t["se"][0] == pytest.approx(1010355.371850, abs=1e-3)


# ── labelled waves and weight averaging ────────────────────────────────────


def test_mapping_keys_label_a_reused_wave_column():
    s1 = _sample(_cycle([1, 1, 2, 2, 1, 2], extra={"cycle": pl.lit(9)}))
    s2 = _sample(_cycle([3, 3, 4, 4, 3, 4], extra={"cycle": pl.lit(10)}))
    c = svy.combine_samples({"2015-16": s1, "2017-18": s2}, wave_name="cycle")
    assert c.meta.get("cycle").labels == {9: "2015-16", 10: "2017-18"}


def test_mapping_and_list_give_the_same_estimates(two_cycles):
    s1, s2 = two_cycles
    by_list = svy.combine_samples([s1, s2]).estimation.total("x").to_polars()
    by_map = svy.combine_samples({"a": s1, "b": s2}).estimation.total("x").to_polars()
    assert by_map["est"][0] == by_list["est"][0]
    assert by_map["se"][0] == by_list["se"][0]


@pytest.mark.parametrize("key", [1, ""])
def test_mapping_keys_must_be_text(two_cycles, key):
    s1, s2 = two_cycles
    with pytest.raises(DesignError, match="samples"):
        svy.combine_samples({key: s1, "b": s2})


def test_average_wgts_true_is_the_cross_sectional_default(two_cycles):
    default = svy.combine_samples(list(two_cycles))
    explicit = svy.combine_samples(list(two_cycles), average_wgts=True)
    assert explicit.data["combined_wgt"].to_list() == default.data["combined_wgt"].to_list()


@pytest.mark.parametrize("bad", ["average", "none", 1])
def test_average_wgts_takes_only_a_bool(two_cycles, bad):
    with pytest.raises(DesignError, match="average_wgts"):
        svy.combine_samples(list(two_cycles), average_wgts=bad)


def test_averaging_without_weights_errors():
    d = svy.Design(stratum="strat", psu="psu")
    a = svy.Sample(_cycle([1, 1, 2, 2, 1, 2]), d)
    b = svy.Sample(_cycle([3, 3, 4, 4, 3, 4]), d)
    with pytest.raises(DesignError, match="average_wgts=False"):
        svy.combine_samples([a, b])
    assert svy.combine_samples([a, b], average_wgts=False).design.wgt is None


@pytest.mark.parametrize(
    "legacy, new",
    [
        ({"adjust": "average"}, "average_wgts"),
        ({"adjust": "none"}, "average_wgts"),
        ({"adjust": None}, "average_wgts"),
        ({"wave_labels": ["a", "b"]}, "mapping"),
    ],
)
def test_removed_parameters_name_their_replacement(two_cycles, legacy, new):
    with pytest.raises(DesignError, match=new) as e:
        svy.combine_samples(list(two_cycles), **legacy)
    assert e.value.code == "PARAM_RENAMED"


def test_unknown_keyword_is_a_type_error(two_cycles):
    with pytest.raises(TypeError, match="nope"):
        svy.combine_samples(list(two_cycles), nope=1)


def test_cs_alias_removed(two_cycles):
    with pytest.raises(DesignError, match="cross_sectional") as e:
        svy.combine_samples(list(two_cycles), kind="cs")
    assert "alias was removed" in (e.value.hint or "")
