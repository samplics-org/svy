"""A design column that holds codes declared as missing raises wherever svy uses the design."""

from __future__ import annotations

import polars as pl
import pytest
import svy_io as sio

from svy_io import TaggedNA

import svy

from svy.errors import Code, DataError


pytestmark = [
    pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning"),
    pytest.mark.filterwarnings(r"ignore:\[PSU_IGNORED_IN_REPLICATES\]:svy.SvyWarning"),
]

DOT_I = 2147483630  # Stata's file format documentation: a long holds .a as 2147483622, so .i is +8

# Rows 4 and 9 hold the code; they are in different strata and PSUs.
CODED = (4, 9)
DATA = {
    "h": [1.0] * 6 + [2.0] * 6,
    "c": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0] * 2,
    "k": [1.0, 2.0] * 6,
    "pop": [30.0] * 12,
    "w": [10.0, 12.0, 9.0, 11.0, 10.0, 8.0, 14.0, 13.0, 9.0, 10.0, 12.0, 11.0],
    "r1": [15.0, 18.0, 4.5, 5.5, 15.0, 12.0, 7.0, 6.5, 13.5, 15.0, 6.0, 5.5],
    "r2": [5.0, 6.0, 13.5, 16.5, 5.0, 4.0, 21.0, 19.5, 4.5, 5.0, 18.0, 16.5],
    "y": [1.0, 3.0, 2.0, 5.0, 4.0, 2.0, 6.0, 3.0, 5.0, 4.0, 2.0, 1.0],
    "x": [2.0, 1.0, 3.0, 2.0, 1.0, 4.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0],
    "g": [1.0, 2.0] * 6,
}
DESIGN = {"stratum": "h", "psu": "c", "wgt": "w"}


def _weighted_mean(rows, y=DATA["y"], w=DATA["w"]):
    return sum(w[i] * y[i] for i in rows) / sum(w[i] for i in rows)


KEPT = [i for i in range(12) if i not in CODED]


def _with(col, value, rows=CODED):
    return {**DATA, col: [value if i in rows else v for i, v in enumerate(DATA[col])]}


def _dta(tmp_path, col):
    values = pl.Series(_with(col, TaggedNA("i"))[col], dtype=pl.Object)
    path = tmp_path / "coded.dta"
    sio.write_stata(pl.DataFrame({**DATA, col: values}), path)
    return path


def _sav(tmp_path, col, *, value=99.0, **declared):
    path = tmp_path / "coded.sav"
    spec = {"col": col, **(declared or {"na_values": [99]})}
    sio.write_sav(pl.DataFrame(_with(col, value)), path, user_missing=[spec])
    return path


def _stata(tmp_path, col, **opts):
    return svy.io.read_stata(_dta(tmp_path, col), user_missing=True, **opts)


def _spss(tmp_path, col, **opts):
    return svy.io.read_spss(_sav(tmp_path, col), user_missing=True, **opts)


def _assert_refused(exc, col, n_rows=2, codes="99"):
    err = exc.value
    assert err.code == Code.MISSING_VALUES
    assert err.got == [col]
    assert f"'{col}' ({n_rows} rows: {codes})" in err.detail
    assert "codes for missing values" in err.detail
    assert "filter_records" in err.hint and "mutate" in err.hint


@pytest.fixture
def coded(tmp_path):
    """The weight holds the declared code 99."""
    return _spss(tmp_path, "w", design=svy.Design(**DESIGN))


# ---- how the design is declared ----

DECLARE = {
    "at read": lambda read, path, col, d: read(path, col, design=svy.Design(**d)),
    "set_design": lambda read, path, col, d: read(path, col).set_design(svy.Design(**d)),
    "update_design": lambda read, path, col, d: read(path, col).update_design(**d),
}


@pytest.mark.parametrize("how", DECLARE)
@pytest.mark.parametrize("col", ["w", "h", "c", "k", "pop"])
@pytest.mark.parametrize(
    "read, codes", [(_stata, str(DOT_I)), (_spss, "99")], ids=["stata", "spss"]
)
def test_codes_in_a_design_column_raise(tmp_path, read, codes, col, how):
    extra = {"k": {"ssu": "k"}, "pop": {"pop_size": "pop"}}.get(col, {})
    sample = DECLARE[how](read, tmp_path, col, {**DESIGN, **extra})
    with pytest.raises(DataError.ValueError) as exc:
        sample.estimation.mean("y", drop_nulls=True)
    _assert_refused(exc, col, codes=codes)


@pytest.mark.parametrize(
    "value, declared, codes",
    [
        (-1.0, {"na_values": [-1]}, "-1"),
        (85.0, {"na_range": (80, 90)}, "85"),
        (80.0, {"na_range": (80, 90)}, "80"),
        (90.0, {"na_range": (80, 90)}, "90"),
        (-3.0, {"na_values": [99], "na_range": (-9, -1)}, "-3"),
    ],
)
def test_every_kind_of_spss_declaration(tmp_path, value, declared, codes):
    path = _sav(tmp_path, "w", value=value, **declared)
    sample = svy.io.read_spss(path, user_missing=True, design=svy.Design(**DESIGN))
    with pytest.raises(DataError.ValueError) as exc:
        sample.estimation.mean("y")
    _assert_refused(exc, "w", codes=codes)


@pytest.mark.parametrize("limits, value", [((None, 0), -7.5), ((900, None), 999.0)])
def test_an_open_range_imported_after_the_design(limits, value):
    sample = svy.Sample(pl.DataFrame(_with("w", value)), svy.Design(**DESIGN))
    sample.estimation.mean("y")
    declared = [{"col": "w", "na_values": [], "na_range": limits}]
    sample.meta.import_labels(
        {"vars": [{"name": "w"}], "value_labels": [], "user_missing": declared}
    )
    with pytest.raises(DataError.ValueError) as exc:
        sample.estimation.mean("y")
    _assert_refused(exc, "w", codes=f"{value:g}")


def test_a_text_code_in_the_stratum(tmp_path):
    region = ["a"] * 4 + ["zz"] * 4 + ["b"] * 4
    sio.write_sav(
        pl.DataFrame({**DATA, "region": region}),
        tmp_path / "t.sav",
        user_missing=[{"col": "region", "na_values": ["zz"]}],
    )
    design = svy.Design(stratum="region", psu="c", wgt="w")
    sample = svy.io.read_spss(tmp_path / "t.sav", user_missing=True, design=design)
    with pytest.raises(DataError.ValueError) as exc:
        sample.estimation.mean("y")
    _assert_refused(exc, "region", n_rows=4, codes="zz")


def test_every_coded_column_is_listed(tmp_path):
    data = {**_with("w", 99.0), "h": [9.0] + DATA["h"][1:]}
    missing = [{"col": "h", "na_values": [9]}, {"col": "w", "na_range": (90, 99)}]
    sio.write_sav(pl.DataFrame(data), tmp_path / "t.sav", user_missing=missing)
    sample = svy.io.read_spss(
        tmp_path / "t.sav", user_missing=True, design=svy.Design(**DESIGN, singleton="center")
    )
    with pytest.raises(DataError.ValueError) as exc:
        sample.estimation.mean("y")
    assert exc.value.got == ["h", "w"]
    assert "'h' (1 row: 9), 'w' (2 rows: 99)" in exc.value.detail


def test_many_codes_are_counted_not_all_listed(tmp_path):
    data = {**DATA, "w": [float(i) for i in range(12)]}
    missing = [{"col": "w", "na_range": (0, 6)}]
    sio.write_sav(pl.DataFrame(data), tmp_path / "t.sav", user_missing=missing)
    sample = svy.io.read_spss(tmp_path / "t.sav", user_missing=True, design=svy.Design(**DESIGN))
    with pytest.raises(DataError.ValueError) as exc:
        sample.estimation.mean("y")
    assert "'w' (7 rows: 0, 1, 2, 3, 4 and 2 more)" in exc.value.detail


def test_a_coded_stratum_is_reported_before_the_singleton_it_makes(tmp_path):
    sio.write_sav(
        pl.DataFrame(_with("h", 9.0, rows=(0,))),
        tmp_path / "t.sav",
        user_missing=[{"col": "h", "na_values": [9]}],
    )
    sample = svy.io.read_spss(tmp_path / "t.sav", user_missing=True, design=svy.Design(**DESIGN))
    assert sample.n_singletons == 1
    for call in ("mean", "tabulate", "ttest", "glm"):
        with pytest.raises(DataError.ValueError) as exc:
            CALLS[call](sample)
        assert exc.value.code == Code.MISSING_VALUES


# ---- every use of the design ----

CALLS = {
    "mean": lambda s, **kw: s.estimation.mean("y", **kw),
    "mean_by": lambda s, **kw: s.estimation.mean("y", by="g", **kw),
    "mean_list": lambda s, **kw: s.estimation.mean(["y", "x"], **kw),
    "total": lambda s, **kw: s.estimation.total("y", **kw),
    "prop": lambda s, **kw: s.estimation.prop("g", **kw),
    "ratio": lambda s, **kw: s.estimation.ratio("y", "x", **kw),
    "median": lambda s, **kw: s.estimation.median("y", **kw),
    "quantile": lambda s, **kw: s.estimation.quantile("y", p=0.25, **kw),
    "corr": lambda s, **kw: s.estimation.corr(["y", "x"], **kw),
    "cov": lambda s, **kw: s.estimation.cov(["y", "x"], **kw),
    "tabulate": lambda s, **kw: s.categorical.tabulate("g", **kw),
    "tabulate_two_way": lambda s, **kw: s.categorical.tabulate("g", "k", **kw),
    "ttest": lambda s, **kw: s.categorical.ttest("y", mean_h0=3.0, **kw),
    "ranktest": lambda s, **kw: s.categorical.ranktest("y", group="g", **kw),
    "glm": lambda s, **kw: s.glm.continuous("y", x=["x"], **kw),
}


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("drop_nulls", [True, False])
def test_every_estimator_raises(coded, call, drop_nulls):
    with pytest.raises(DataError.ValueError) as exc:
        CALLS[call](coded, drop_nulls=drop_nulls)
    _assert_refused(exc, "w")


def test_codes_outside_the_where_domain_raise(coded):
    with pytest.raises(DataError.ValueError) as exc:
        coded.estimation.mean("y", where=~pl.int_range(pl.len()).is_in(CODED))
    _assert_refused(exc, "w")


@pytest.mark.parametrize("call", ["mean", "tabulate", "ttest", "glm"])
def test_an_analysis_of_an_imputed_variable_raises(tmp_path, call):
    sample = _spss(tmp_path, "h", design=svy.Design(**DESIGN))
    data = sample.data.with_columns(
        pl.when(pl.int_range(pl.len()) > 0).then(pl.col("y", "g")).name.keep()
    )
    sample = sample.update_data(data)
    for y in ("y", "g"):
        sample = sample.imputation.impute(y, method="hotdeck", rng=1)
    with pytest.raises(DataError.ValueError) as exc:
        CALLS[call](sample)
    _assert_refused(exc, "h")


def _reps(tmp_path, col, wgt="w"):
    rep = svy.BootstrapWgts(prefix="r", n_reps=2)
    return _spss(tmp_path, col, design=svy.Design(**{**DESIGN, "wgt": wgt}, rep_wgts=rep))


@pytest.mark.parametrize("call", CALLS)
def test_a_coded_replicate_weight_raises_only_with_replication(tmp_path, call):
    sample = _reps(tmp_path, "r2")
    with pytest.raises(DataError.ValueError) as exc:
        CALLS[call](sample, method="replication")
    _assert_refused(exc, "r2")
    without = sample.update_design(rep_wgts=None)
    assert str(CALLS[call](sample)) == str(CALLS[call](without))


def test_a_coded_replicate_weight_with_a_zero_padded_name(tmp_path):
    reps = {"r2": "r02", "r1": "r01"}
    sample = _spss(tmp_path, "r2").wrangling.rename_columns(reps)
    rep = svy.BootstrapWgts(prefix="r", n_reps=2)
    sample = sample.update_design(**DESIGN, rep_wgts=rep)
    with pytest.raises(DataError.ValueError) as exc:
        sample.estimation.mean("y", method="replication")
    _assert_refused(exc, "r02")
    est = sample.estimation.mean("y").estimates[0].est
    assert est == pytest.approx(_weighted_mean(range(12)), rel=1e-12)


WEIGHTING = {
    "adjust": lambda s, **kw: s.weighting.adjust("resp", cells="g", **kw),
    "normalize": lambda s, **kw: s.weighting.normalize(**kw),
    "poststratify": lambda s, **kw: s.weighting.poststratify(
        controls={1.0: 60, 2.0: 70}, cells="g", **kw
    ),
    "standardize": lambda s, **kw: s.weighting.standardize(
        shares={1.0: 0.5, 2.0: 0.5}, cells="g", **kw
    ),
    "rake": lambda s, **kw: s.weighting.rake(controls={"g": {1.0: 60, 2.0: 70}}, **kw),
    "calibrate": lambda s, **kw: s.weighting.calibrate(controls={"x": 260.0}, **kw),
    "trim": lambda s, **kw: s.weighting.trim(upper=13.5, **kw),
}
CREATE = {
    "create_brr_wgts": lambda s, **kw: s.weighting.create_brr_wgts(**kw),
    "create_jk_wgts": lambda s, **kw: s.weighting.create_jk_wgts(**kw),
    "create_bs_wgts": lambda s, **kw: s.weighting.create_bs_wgts(n_reps=4, rng=1, **kw),
    "create_sdr_wgts": lambda s, **kw: s.weighting.create_sdr_wgts(**kw),
}


def _responding(sample):
    return sample.wrangling.mutate({"resp": pl.lit("rr")})


@pytest.mark.parametrize("method", WEIGHTING)
@pytest.mark.parametrize("inplace", [True, False])
def test_weighting_raises_and_leaves_the_sample_as_it_was(coded, method, inplace):
    sample = _responding(coded)
    before, design = sample.data.clone(), sample.design
    with pytest.raises(DataError.ValueError) as exc:
        WEIGHTING[method](sample, inplace=inplace)
    _assert_refused(exc, "w")
    assert sample.data.equals(before) and sample.design == design


@pytest.mark.parametrize("method", WEIGHTING)
def test_weighting_raises_for_the_replicates_it_adjusts(tmp_path, method):
    sample = _responding(_reps(tmp_path, "r2"))
    with pytest.raises(DataError.ValueError) as exc:
        WEIGHTING[method](sample)
    _assert_refused(exc, "r2")
    WEIGHTING[method](sample, ignore_reps=True)


@pytest.mark.parametrize("method", CREATE)
@pytest.mark.parametrize("drop_nulls", [True, False])
def test_creating_replicates_raises(coded, method, drop_nulls):
    with pytest.raises(DataError.ValueError) as exc:
        CREATE[method](coded, drop_nulls=drop_nulls)
    _assert_refused(exc, "w")


@pytest.mark.parametrize("unit, col", [("stratum", "h"), ("psu", "c")])
@pytest.mark.parametrize("method", ["create_jk_wgts", "create_bs_wgts"])
def test_creating_replicates_raises_for_units_given_as_arguments(tmp_path, method, unit, col):
    sample = _spss(tmp_path, col, design=svy.Design(stratum="g", psu="k", wgt="w"))
    with pytest.raises(DataError.ValueError) as exc:
        CREATE[method](sample, **{unit: col})
    _assert_refused(exc, col)


def test_new_replicates_replace_coded_ones(tmp_path):
    sample = _reps(tmp_path, "r2").weighting.create_bs_wgts(n_reps=4, rng=1, rep_prefix="new")
    assert sample.rep_columns == ["new1", "new2", "new3", "new4"]
    sample.estimation.mean("y", method="replication")


def test_weighted_describe_raises_and_unweighted_does_not(coded):
    with pytest.raises(DataError.ValueError) as exc:
        coded.describe("y", weighted=True)
    _assert_refused(exc, "w")
    assert coded.describe("y").to_polars()["mean"].item() == pytest.approx(38 / 12)


def test_combine_samples_raises_and_names_the_sample(coded):
    clean = svy.Sample(pl.DataFrame(DATA), svy.Design(**DESIGN))
    with pytest.raises(DataError.ValueError) as exc:
        svy.combine_samples([clean, coded])
    _assert_refused(exc, "w")
    assert "sample 2" in exc.value.detail


def test_impute_raises(coded):
    with pytest.raises(DataError.ValueError) as exc:
        coded.imputation.impute("y", method="mean")
    _assert_refused(exc, "w")


def test_selection_raises_for_codes_in_the_eligible_rows(tmp_path):
    frame = _spss(tmp_path, "h", design=svy.Design(stratum="h"))
    for draw in (
        lambda **kw: frame.sampling.srs(1, rng=1, **kw),
        lambda **kw: frame.update_design(mos="x").sampling.pps_sys(1, rng=1, **kw),
    ):
        for opts in ({}, {"drop_nulls": True}):
            with pytest.raises(DataError.ValueError) as exc:
                draw(**opts)
            _assert_refused(exc, "h")
        drawn = draw(where=pl.col("h") < 9)
        assert drawn.data.get_column(drawn.design.prob).count() == 2


def test_selection_raises_for_a_coded_size_measure(tmp_path):
    frame = _spss(tmp_path, "x", design=svy.Design(stratum="h", mos="x"))
    with pytest.raises(DataError.ValueError) as exc:
        frame.sampling.pps_sys(1, rng=1)
    _assert_refused(exc, "x")


@pytest.mark.parametrize("coded_stage", [1, 2])
def test_add_stage_raises_for_coded_probabilities(tmp_path, coded_stage):
    prob = {**DATA, "p": [99.0 if i in CODED else 0.5 for i in range(12)]}
    path = tmp_path / "p.sav"
    sio.write_sav(pl.DataFrame(prob), path, user_missing=[{"col": "p", "na_values": [99]}])
    design = svy.Design(psu="c", prob="p")
    drawn = svy.io.read_spss(path, user_missing=True, design=design)
    clean = svy.Sample(pl.DataFrame(DATA).with_columns(p=pl.lit(0.5)), design)
    first, second = (drawn, clean) if coded_stage == 1 else (clean, drawn)
    with pytest.raises(DataError.ValueError) as exc:
        first.sampling.add_stage(second)
    _assert_refused(exc, "p")


# ---- a declaration follows its variable ----

FOLLOW = {
    "renamed": lambda s: s.wrangling.rename_columns({"h": "v"}),
    "cast to text": lambda s: s.wrangling.cast({"h": pl.String}),
    "cast to integer": lambda s: s.wrangling.cast({"h": pl.Int16}),
    "cast to Categorical": lambda s: s.wrangling.cast({"h": pl.String}).wrangling.cast(
        {"h": pl.Categorical}
    ),
    "another weight set first": lambda s: s.update_design(wgt="x").update_design(wgt="w"),
}


@pytest.mark.parametrize("change", FOLLOW)
def test_codes_are_found_after(tmp_path, change):
    sample = FOLLOW[change](_spss(tmp_path, "h", design=svy.Design(**DESIGN)))
    with pytest.raises(DataError.ValueError) as exc:
        sample.estimation.mean("y")
    assert exc.value.got == [sample.design.stratum]
    assert "2 rows" in exc.value.detail


def test_codes_are_found_after_parquet(coded, tmp_path):
    svy.io.write_parquet(coded, tmp_path / "s.parquet")
    with pytest.raises(DataError.ValueError) as exc:
        svy.io.read_parquet(tmp_path / "s.parquet").estimation.mean("y")
    _assert_refused(exc, "w")


def test_stata_codes_are_found_in_a_float32_column(tmp_path):
    # Float32 rounds 2147483630 to 2147483648, past the end of the declared range.
    sample = _stata(tmp_path, "h", design=svy.Design(**DESIGN))
    sample = sample.wrangling.cast({"h": pl.Float32})
    with pytest.raises(DataError.ValueError) as exc:
        sample.estimation.mean("y")
    assert exc.value.got == ["h"]


# ---- no false alarm ----


@pytest.mark.parametrize("read, code", [(_stata, DOT_I), (_spss, 99)], ids=["stata", "spss"])
def test_codes_in_the_analysis_variable_still_count_as_numbers(tmp_path, read, code):
    sample = read(tmp_path, "y", design=svy.Design(**DESIGN))
    y = _with("y", code)["y"]
    est = sample.estimation.mean("y").estimates[0].est
    assert est == pytest.approx(_weighted_mean(range(12), y=y), rel=1e-12)
    sample.weighting.normalize()
    sample.describe("y", weighted=True)


def test_codes_in_an_analysis_variable_that_is_also_in_the_design_raise(tmp_path):
    sample = _spss(tmp_path, "h", design=svy.Design(**DESIGN))
    with pytest.raises(DataError.ValueError) as exc:
        sample.estimation.mean("y", by="h")
    _assert_refused(exc, "h")


@pytest.mark.parametrize("read, code", [(_stata, DOT_I), (_spss, 99)], ids=["stata", "spss"])
def test_removing_the_coded_rows_is_enough(tmp_path, read, code):
    sample = read(tmp_path, "w", design=svy.Design(**DESIGN))
    sample = sample.wrangling.filter_records(svy.col("w") < code)
    assert "w" in sample.meta.user_missing
    est = sample.estimation.mean("y").estimates[0].est
    assert est == pytest.approx(_weighted_mean(KEPT), rel=1e-12)
    assert sample.weighting.normalize().data["norm_wgt"].sum() == pytest.approx(10)


def test_replacing_the_codes_is_enough(tmp_path):
    def fill(col, value):
        return svy.when(svy.col(col) == 99).then(value).otherwise(svy.col(col))

    sample = _spss(tmp_path, "h", design=svy.Design(**DESIGN))
    sample = sample.wrangling.mutate({"h": fill("h", 2.0)})
    est = sample.estimation.mean("y").estimates[0].est
    assert est == pytest.approx(_weighted_mean(range(12)), rel=1e-12)

    sample = _spss(tmp_path, "w", design=svy.Design(**DESIGN))
    sample = sample.wrangling.mutate({"w2": fill("w", 10.0)}).update_design(wgt="w2")
    est = sample.estimation.mean("y").estimates[0].est
    assert est == pytest.approx(_weighted_mean(range(12)), rel=1e-12)


def test_a_copy_of_the_column_uses_the_codes_as_values(coded):
    sample = coded.wrangling.mutate({"w2": svy.col("w")}).update_design(wgt="w2")
    est = sample.estimation.mean("y").estimates[0].est
    assert est == pytest.approx(_weighted_mean(range(12), w=_with("w", 99.0)["w"]), rel=1e-12)


@pytest.mark.parametrize("declared", [{"na_values": [98]}, {"na_range": (100, 200)}])
def test_a_declaration_the_column_does_not_hold(tmp_path, declared):
    path = _sav(tmp_path, "w", **declared)
    sample = svy.io.read_spss(path, user_missing=True, design=svy.Design(**DESIGN))
    est = sample.estimation.mean("y").estimates[0].est
    assert est == pytest.approx(_weighted_mean(range(12), w=_with("w", 99.0)["w"]), rel=1e-12)


def test_labels_without_a_declaration_do_not_raise(tmp_path):
    path = tmp_path / "t.sav"
    labels = {"w": {99: "Not available"}}
    sio.write_sav(pl.DataFrame(_with("w", 99.0)), path, value_labels=labels)
    sample = svy.io.read_spss(path, user_missing=True, design=svy.Design(**DESIGN))
    assert sample.meta.user_missing == {}
    est = sample.estimation.mean("y").estimates[0].est
    assert est == pytest.approx(_weighted_mean(range(12), w=_with("w", 99.0)["w"]), rel=1e-12)


def test_the_default_read_still_reports_nulls(tmp_path):
    sample = svy.io.read_stata(_dta(tmp_path, "w"), design=svy.Design(**DESIGN))
    with pytest.raises(DataError.ValueError) as exc:
        sample.estimation.mean("y", drop_nulls=True)
    assert exc.value.code == Code.MISSING_VALUES
    assert exc.value.got == ["w (NULL)"]


def test_reports_on_the_design_do_not_raise(coded):
    assert coded.check().weights.max == 99
    assert coded.deff_w > 1
    assert coded.n_strata == 2
