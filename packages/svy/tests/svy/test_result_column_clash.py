"""A variable named like a result column: frames raise, printed tables keep its levels."""

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import EstimationError
from svy.serialize import from_json, to_json, to_polars


N = 240
Y, Z = "inc", "z"


def _sample(*names: str) -> svy.Sample:
    rng = np.random.default_rng(20261222)
    data = {
        "psu": np.arange(N) // 8,
        "w": rng.uniform(1, 3, N),
        Y: rng.normal(50, 5, N),
        Z: rng.normal(5, 1, N),
        "b": rng.integers(0, 2, N),
        "g": rng.choice(["u", "v"], N),
        "k": rng.choice([1, 2, 3], N),
    }
    data |= {name: rng.choice(["north", "south"], N) for name in names}
    return svy.Sample(pl.DataFrame(data), svy.Design(psu="psu", wgt="w"))


INTERVAL = ["est", "se", "lci", "uci"]
EST = [*INTERVAL, "cv", "df", "n"]
TESTS = [*INTERVAL, "t", "df", "p_value", "y_var", "group_var"]

RESULTS = {
    "mean": (lambda s, v: s.estimation.mean(Y, by=v), {}, EST),
    "deff": (lambda s, v: s.estimation.mean(Y, by=v, deff="wr"), {}, ["deff"]),
    "prop": (lambda s, v: s.estimation.prop(v), {}, EST),
    "ratio": (lambda s, v: s.estimation.ratio(Y, x=Z, by=v), {}, EST),
    "corr": (lambda s, v: s.estimation.corr([Y, Z], by=v), {}, EST),
    "quantile": (lambda s, v: s.estimation.quantile(Y, p=0.5, by=v), {}, [*EST, "p"]),
    "table_row": (lambda s, v: s.categorical.tabulate(v), {}, [*INTERVAL, "cv", "n"]),
    "table_col": (lambda s, v: s.categorical.tabulate("g", v), {}, [*INTERVAL, "cv", "n"]),
    "ttest_by": (lambda s, v: s.categorical.ttest(Y, group="g", by=v), {}, TESTS),
    "ttest_group": (
        lambda s, v: s.categorical.ttest(Y, group=v),
        {"component": "estimates"},
        [*INTERVAL, "cv", "n", "y_var"],
    ),
    "rank_two": (lambda s, v: s.categorical.ranktest(Y, group="g", by=v), {}, TESTS),
    "rank_k": (
        lambda s, v: s.categorical.ranktest(Y, group="k", by=v),
        {},
        ["f", "df_num", "df_den", "p_value"],
    ),
    "margins": (
        lambda s, v: s.glm.binary("b", x=[svy.Cat(v)]).margins(at={v: None}),
        {},
        [*INTERVAL, "term", "y_var"],
    ),
    "margins_outcome": (
        lambda s, v: s.glm.multinomial("k", x=[svy.Cat(v)]).margins(at={v: None}),
        {},
        ["outcome"],
    ),
}


@pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")
@pytest.mark.parametrize(
    ("case", "name"), [(case, name) for case, (_, _, names) in RESULTS.items() for name in names]
)
def test_frame_raises_instead_of_losing_a_column(case, name):
    build, opts, _ = RESULTS[case]
    result = build(_sample(name), name)
    with pytest.raises(EstimationError) as exc:
        result.to_polars(**opts)
    assert exc.value.code == "RESULT_COLUMN_CLASH"
    assert f"'{name}'" in str(exc.value)


@pytest.mark.parametrize(
    ("case", "name"),
    [("mean", "deff"), ("mean", "p"), ("table_row", "df"), ("ttest_by", "n"), ("margins", "cv")],
)
def test_name_of_a_column_the_result_lacks_is_kept(case, name):
    build, opts, _ = RESULTS[case]
    df = build(_sample(name), name).to_polars(**opts)
    assert set(df[name]) == {"north", "south"}


def test_table_variables_named_row_and_col_are_kept():
    df = _sample("row", "col").categorical.tabulate("col", "row").to_polars()
    assert df.columns[:2] == ["col", "row"]
    assert df.height == 4


def test_saved_estimate_raises_too():
    result = _sample("est").estimation.mean(Y, by="est")
    with pytest.raises(EstimationError) as exc:
        to_polars(from_json(to_json(result)))
    assert exc.value.code == "RESULT_COLUMN_CLASH"


def test_untidy_frame_still_gives_the_levels():
    df = _sample("est").estimation.mean(Y, by="est").to_polars(tidy=False)
    assert [level["est"] for level in df["by_level"]] == ["north", "south"]


@pytest.mark.parametrize("name", EST)
def test_printed_estimate_keeps_the_levels_and_the_numbers(name):
    sample = _sample(name)
    shown = sample.estimation.mean(Y, by=name)._to_polars_printable()
    expected = [
        np.average(d[Y], weights=d["w"])
        for d in (sample.data.filter(pl.col(name) == g) for g in ("north", "south"))
    ]
    assert shown[f"{name} (level)"].to_list() == ["north", "south"]
    np.testing.assert_allclose(shown["est"], expected, rtol=1e-12)


def test_printed_quantile_keeps_the_probability():
    shown = _sample("p").estimation.quantile(Y, p=0.5, by="p")._to_polars_printable()
    assert shown["p"].to_list() == [0.5, 0.5]
    assert shown["p (level)"].to_list() == ["north", "south"]


def test_printed_domains_with_one_label_show_their_names():
    sample = _sample("home", "work")
    sample.meta.set_var_labels({"home": "Area", "work": "Area"})
    shown = sample.estimation.mean(Y, by=("home", "work"))._to_polars_printable()
    assert shown.columns[:2] == ["home", "work"]
    assert shown.select("home", "work").rows() == [
        (h, w) for h in ("north", "south") for w in ("north", "south")
    ]


def test_variable_label_equal_to_a_number_column_shows_the_name():
    sample = _sample("home")
    sample.meta.set_var_labels({"home": "se"})
    shown = sample.estimation.mean(Y, by="home")._to_polars_printable()
    assert shown.columns[:3] == ["home", "est", "se"]


def test_distinct_variable_labels_still_head_the_columns():
    sample = _sample("home", "work")
    sample.meta.set_var_labels({"home": "Home area", "work": "Work area"})
    shown = sample.estimation.mean(Y, by=("home", "work"))._to_polars_printable()
    assert shown.columns[:2] == ["Home area", "Work area"]


def test_stacked_proportions_keep_the_levels_of_a_variable_named_est():
    shown = str(_sample("est", "home").estimation.prop(["est", "home"]))
    assert shown.count("north") == 2
    assert shown.count("south") == 2
