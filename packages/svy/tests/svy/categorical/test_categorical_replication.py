# tests/svy/categorical/test_categorical_replication.py
"""tabulate, ttest and ranktest with method="replication".

Reference values: R survey 4.5 on svrepdesign(type="other") with svy's
replicate weights, per-replicate coefficients as rscales, and svy's design df
as degf (golden/categorical_replication_r.R). Cells are svymean/svytotal of
the cell indicators, the tests svychisq(statistic="F"/"Chisq"), svyttest and
svyranktest; `where=` is `subset()` and `by=` a loop over subsets.

The frame (tests/test_data/categorical_rep_30092026.csv) has 6 strata of 2
PSUs and svy-generated BRR, Fay-BRR (0.3), JKn, JK1, bootstrap (50) and SDR
(8) replicate weights.
"""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy

from svy.core.repwgts import BootstrapWgts, BrrWgts, JackknifeWgts, SdrWgts
from svy.errors import EstimationError
from svy.errors._singleton import SingletonError


HERE = Path(__file__).parent
DATA = HERE.parents[1] / "test_data" / "categorical_rep_30092026.csv"
R = json.loads((HERE / "golden" / "categorical_replication_r.json").read_text())
REL = 1e-8

REPS = {
    "brr": BrrWgts(prefix="brr_", n_reps=8, df=6),
    "fay": BrrWgts(prefix="fay_", n_reps=8, fay_coef=0.3, df=6),
    "jkn": JackknifeWgts(prefix="jkn_", n_reps=12, kind="jkn", stratum="st", psu="psu", df=6),
    "jk1": JackknifeWgts(prefix="jk1_", n_reps=12, kind="jk1", df=11),
    "bs": BootstrapWgts(prefix="bs_", n_reps=50, df=49),
    "sdr": SdrWgts(prefix="sdr_", n_reps=8, df=8),
}
METHODS = list(REPS)
REGIONS = ["north", "south"]
W = svy.col("dom") == 1


def _squared(r, n):
    return (r / n) ** 2


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    return pl.read_csv(DATA)


def _sample(frame: pl.DataFrame, rep: str, **design) -> svy.Sample:
    return svy.Sample(
        frame, svy.Design(stratum="st", psu="psu", wgt="w", rep_wgts=REPS[rep], **design)
    )


def _flat(values) -> np.ndarray:
    return np.hstack([np.ravel(v) for v in values]).astype(float)


def _close(got, want) -> None:
    np.testing.assert_allclose(_flat(got), _flat(want), rtol=REL, atol=0)


# ════════════════════════════════════════════════════════════════════════
# R parity
# ════════════════════════════════════════════════════════════════════════


TABLES = {
    "oneway": (("a",), {}),
    "oneway_where": (("a",), {"where": W}),
    "twoway": (("a", "b"), {}),
    "twoway_where": (("a", "b"), {"where": W}),
}


def _r_cell_keys(names: list[str], two_way: bool) -> list[tuple[str, ...]]:
    # R names one-way cells "ax" and two-way cells "interaction(a, b)x.0".
    if not two_way:
        return [(n[1:], "") for n in names]
    return [tuple(n.split(")")[1].split(".")) for n in names]


@pytest.mark.parametrize("key", list(TABLES))
@pytest.mark.parametrize("rep", METHODS)
def test_tabulate_matches_r(frame, rep, key):
    args, kw = TABLES[key]
    cat = _sample(frame, rep).categorical
    props = cat.tabulate(*args, method="replication", **kw)
    counts = cat.tabulate(*args, units="count", method="replication", **kw)
    r = R[rep][key]

    pos = {(c.row, c.col): i for i, c in enumerate(props.estimates)}
    order = [pos[k] for k in _r_cell_keys(r["names"], len(args) == 2)]
    assert len(order) == len(props.estimates)
    _close([props.estimates[i].est for i in order], r["prop"])
    _close([props.estimates[i].se for i in order], r["prop_se"])
    _close([counts.estimates[i].est for i in order], r["total"])
    _close([counts.estimates[i].se for i in order], r["total_se"])

    if len(args) == 2:
        rc = R[rep]["chisq_where" if kw else "chisq"]
        st = props.stats
        _close(
            [st.f.value, st.f.df_num, st.f.df_den, st.f.p_value],
            [rc["f"], rc["ndf"], rc["ddf"], rc["f_p"]],
        )
        _close([st.chisq.value, st.chisq.p_value], [rc["chisq"], rc["chisq_p"]])


def _one(res, r, i=0) -> None:
    row = res.tests[i]
    est = [e for e in res.estimates if e.by_level == row.by_level][0]
    _close(
        [est.est, est.se, row.t, row.df, row.p_value],
        [r["est"], r["se"], r["t"], r["df"], r["p"]],
    )


def _two(res, r, i=0) -> None:
    d = res.tests[i]
    ests = [e for e in res.estimates if e.by_level == d.by_level]
    _close(
        [d.diff, d.se, d.t, d.df, d.p_value],
        [r["diff"], r["se"], r["t"], r["df"], r["p"]],
    )
    _close([e.est for e in ests], r["means"])
    _close([e.se for e in ests], r["mean_se"])


@pytest.mark.parametrize("rep", METHODS)
class TestTTest:
    def test_one_sample(self, frame, rep):
        _one(_sample(frame, rep).categorical.ttest("y", method="replication"), R[rep]["tt1"])

    def test_one_sample_mean_h0(self, frame, rep):
        res = _sample(frame, rep).categorical.ttest("y", mean_h0=11, method="replication")
        _one(res, R[rep]["tt1_h0"])

    def test_paired(self, frame, rep):
        res = _sample(frame, rep).categorical.ttest("y", y_pair="y2", method="replication")
        r = R[rep]["tt_paired"]
        _close(
            [res.estimates[0].est, res.tests[0].t, res.tests[0].p_value],
            [r["est"], r["t"], r["p"]],
        )

    def test_two_sample(self, frame, rep):
        res = _sample(frame, rep).categorical.ttest("y", group="grp", method="replication")
        _two(res, R[rep]["tt2"])

    def test_two_sample_where(self, frame, rep):
        cat = _sample(frame, rep).categorical
        _two(cat.ttest("y", group="grp", where=W, method="replication"), R[rep]["tt2_where"])

    def test_by(self, frame, rep):
        cat = _sample(frame, rep).categorical
        one = cat.ttest("y", by="region", method="replication")
        two = cat.ttest("y", group="grp", by="region", method="replication")
        two_where = cat.ttest("y", group="grp", by="region", where=W, method="replication")
        for i, reg in enumerate(REGIONS):
            _one(one, R[rep][f"tt1_by_{reg}"], i)
            _two(two, R[rep][f"tt2_by_{reg}"], i)
            _two(two_where, R[rep][f"tt2_where_by_{reg}"], i)


def _rank2(res, r, i=0) -> None:
    row = res.tests[i]
    _close(
        [row.diff, row.t, row.df, row.p_value],
        [r["delta"], r["t"], r["df"], r["p"]],
    )


def _rankk(res, r, i=0) -> None:
    st = res.tests[i]
    _close(
        [st.f * st.df_num, st.df_num, st.df_den, st.p_value],
        [r["chisq"], r["ndf"], r["ddf"], r["p"]],
    )


@pytest.mark.parametrize("rep", METHODS)
class TestRankTest:
    @pytest.mark.parametrize(
        "score, key",
        [("kruskal-wallis", "rk_kw"), ("vander-waerden", "rk_vdw"), ("median", "rk_median")],
    )
    def test_two_sample(self, frame, rep, score, key):
        cat = _sample(frame, rep).categorical
        _rank2(cat.ranktest("y", group="grp", score=score, method="replication"), R[rep][key])

    def test_custom_score(self, frame, rep):
        cat = _sample(frame, rep).categorical
        res = cat.ranktest("y", group="grp", score_fn=_squared, method="replication")
        _rank2(res, R[rep]["rk_custom"])

    def test_where(self, frame, rep):
        cat = _sample(frame, rep).categorical
        res = cat.ranktest("y", group="grp", score="kruskal-wallis", where=W, method="replication")
        _rank2(res, R[rep]["rk_where"])

    def test_k_sample(self, frame, rep):
        cat = _sample(frame, rep).categorical
        _rankk(
            cat.ranktest("y", group="k3", score="kruskal-wallis", method="replication"),
            R[rep]["rkk_kw"],
        )
        _rankk(
            cat.ranktest("y", group="k3", score="kruskal-wallis", where=W, method="replication"),
            R[rep]["rkk_where"],
        )

    def test_by(self, frame, rep):
        cat = _sample(frame, rep).categorical
        two = cat.ranktest(
            "y", group="grp", score="kruskal-wallis", by="region", method="replication"
        )
        k = cat.ranktest(
            "y", group="k3", score="kruskal-wallis", by="region", method="replication"
        )
        custom = cat.ranktest(
            "y", group="grp", score_fn=_squared, by="region", method="replication"
        )
        for i, reg in enumerate(REGIONS):
            _rank2(two, R[rep][f"rk_by_{reg}"], i)
            _rankk(k, R[rep][f"rkk_by_{reg}"], i)
            _rank2(custom, R[rep][f"rkc_by_{reg}"], i)


# ════════════════════════════════════════════════════════════════════════
# Method resolution
# ════════════════════════════════════════════════════════════════════════


CALLS = {
    "tabulate": lambda cat, **kw: cat.tabulate("a", "b", **kw),
    "ttest": lambda cat, **kw: cat.ttest("y", group="grp", **kw),
    "ranktest": lambda cat, **kw: cat.ranktest("y", group="grp", score="kruskal-wallis", **kw),
}


def _values(res) -> pl.DataFrame:
    return res.to_polars()


@pytest.mark.parametrize("name", list(CALLS))
def test_default_is_taylor_on_a_replicate_design(frame, name):
    rep = _sample(frame, "brr").categorical
    taylor = svy.Sample(frame, svy.Design(stratum="st", psu="psu", wgt="w")).categorical
    default = _values(CALLS[name](rep))
    assert default.equals(_values(CALLS[name](rep, method="taylor")))
    assert default.equals(_values(CALLS[name](taylor)))
    assert not default.equals(_values(CALLS[name](rep, method="replication")))


@pytest.mark.parametrize("name", list(CALLS))
def test_replication_without_replicate_weights_raises(frame, name):
    cat = svy.Sample(frame, svy.Design(stratum="st", psu="psu", wgt="w")).categorical
    with pytest.raises(ValueError, match="Replication requires rep_wgts"):
        CALLS[name](cat, method="replication")


@pytest.mark.parametrize("name", list(CALLS))
def test_unknown_method_raises(frame, name):
    with pytest.raises(ValueError, match="Unknown estimation method"):
        CALLS[name](_sample(frame, "brr").categorical, method="delta")


@pytest.mark.parametrize("name", list(CALLS))
def test_replication_needs_no_singleton_rule(frame, name):
    # PSU 12 leaves stratum 6 with one PSU. The replicate weights carry the
    # design, so replication runs where Taylor raises for the missing rule.
    s = _sample(frame.filter(pl.col("psu") != 12), "bs")
    assert s.n_singletons == 1
    with pytest.raises(SingletonError):
        CALLS[name](s.categorical)
    res = CALLS[name](s.categorical, method="replication")
    assert not res.findings


def test_replication_has_no_domain_singleton_findings(frame):
    # Taylor flags the strata where only one PSU has domain rows.
    s = _sample(frame, "brr", singleton="center")
    where = svy.col("psu") % 2 == 1
    for name, call in CALLS.items():
        assert call(s.categorical, where=where).findings, name
        assert not call(s.categorical, where=where, method="replication").findings, name


@pytest.mark.parametrize("name", list(CALLS))
def test_taylor_without_design_warns(frame, name):
    s = svy.Sample(frame, svy.Design(wgt="w", rep_wgts=REPS["bs"]))
    with pytest.warns(Warning, match="Taylor variance on a design with no stratum or psu"):
        CALLS[name](s.categorical)


def test_replicate_df_does_not_shrink_on_a_domain(frame):
    cat = _sample(frame, "jk1").categorical
    where = svy.col("region") == "north"
    tbl = cat.tabulate("a", "b", where=where, method="replication")
    assert tbl.stats.f.df_den == pytest.approx(11 * tbl.stats.f.df_num)
    assert cat.ttest("y", where=where, method="replication").tests[0].df == 10
    k = cat.ranktest("y", group="k3", score="median", where=where, method="replication")
    assert k.tests[0].df_den == 9


def test_percent_and_count_total_scale_the_proportions(frame):
    cat = _sample(frame, "sdr").categorical
    prop = cat.tabulate("a", method="replication")
    pct = cat.tabulate("a", units="percent", method="replication")
    scaled = cat.tabulate("a", count_total=5000, method="replication")
    for p, q, n in zip(prop.estimates, pct.estimates, scaled.estimates):
        assert q.est == pytest.approx(100 * p.est) and q.se == pytest.approx(100 * p.se)
        assert n.est == pytest.approx(5000 * p.est) and n.se == pytest.approx(5000 * p.se)


def test_ci_uses_the_replicate_df(frame):
    from scipy.stats import t

    res = _sample(frame, "bs").categorical.ttest("y", method="replication")
    est = res.estimates[0]
    assert est.uci - est.est == pytest.approx(t.ppf(0.975, 48) * est.se)


# ════════════════════════════════════════════════════════════════════════
# ranktest: score= and method=
# ════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("old", ["kruskal-wallis", "median", "vdw"])
def test_ranktest_rank_score_passed_as_method_points_to_score(frame, old):
    cat = _sample(frame, "brr").categorical
    with pytest.raises(EstimationError, match="score=") as err:
        cat.ranktest("y", group="grp", method=old)
    assert err.value.code == "INVALID_CHOICE"
    assert err.value.param == "method"


# ════════════════════════════════════════════════════════════════════════
# Missing replicate weights
# ════════════════════════════════════════════════════════════════════════


# R: rows 4, 14, 24, ... of bs_3 and bs_17 set to 0, then the `bs` design of the golden script:
#    svymean(~a), svytotal(~a), svymean(~interaction(a, b)), svychisq(~a + b, statistic = "F")
R_GAPS = {
    "all": {
        "prop": {
            "x": (0.520881264719757, 0.0588228642929888),
            "y": (0.250393168079428, 0.0384171428261550),
            "z": (0.228725567200815, 0.0523884047601069),
        },
        "count": {
            "x": (1760.038, 270.896096484907),
            "y": (846.069, 122.644961665164),
            "z": (772.855, 167.301900917277),
        },
        "cells": {
            ("x", "0"): (0.3827761306578766, 0.0432896340767749),
            ("y", "0"): (0.1675002559957762, 0.0322366097681280),
            ("z", "0"): (0.1237134362564598, 0.0437037263750273),
            ("x", "1"): (0.1381051340618805, 0.0322692556761763),
            ("y", "1"): (0.0828929120836518, 0.0191488487369309),
            ("z", "1"): (0.1050121309443551, 0.0221474200642324),
        },
        "f": (2.5368341599526172, 1.5513831173928874, 76.0177727522514743, 0.0986270386564572),
    },
    "where": {
        "prop": {
            "x": (0.563270589468048, 0.0693020177634392),
            "y": (0.226293686663920, 0.0625165088437448),
            "z": (0.210435723868032, 0.0453708327535896),
        },
        "count": {
            "x": (1171.867, 174.361152556783),
            "y": (470.797, 134.177434393269),
            "z": (437.805, 116.784003751370),
        },
        "cells": {
            ("x", "0"): (0.4396753808876748, 0.0552243607739726),
            ("y", "0"): (0.1458719163803931, 0.0508247240497438),
            ("z", "0"): (0.0669757636379105, 0.0297311843853148),
            ("x", "1"): (0.1235952085803730, 0.0286124516233231),
            ("y", "1"): (0.0804217702835274, 0.0324909423688534),
            ("z", "1"): (0.1434599602301212, 0.0388284067982122),
        },
        "f": (5.3922664551907067, 1.5296377390962728, 74.9522492157173588, 0.0116004123680757),
    },
}


@pytest.mark.parametrize("domain", ["all", "where"])
def test_tabulate_with_missing_replicate_weights_matches_r(frame, domain):
    gap = pl.int_range(pl.len()) % 10 == 3
    s = _sample(
        frame.with_columns(
            pl.when(gap).then(None).otherwise(pl.col(c)).alias(c) for c in ("bs_3", "bs_17")
        ),
        "bs",
    )
    kw = {"method": "replication", "where": W if domain == "where" else None}
    r = R_GAPS[domain]
    one_way = {
        "prop": s.categorical.tabulate("a", **kw),
        "count": s.categorical.tabulate("a", units="count", **kw),
    }
    for units, table in one_way.items():
        assert [c.row for c in table.estimates] == list(r[units])
        _close([(c.est, c.se) for c in table.estimates], r[units].values())
    table = s.categorical.tabulate("a", "b", **kw)
    cells = {(c.row, c.col): (c.est, c.se) for c in table.estimates}
    assert set(cells) == set(r["cells"])
    _close([cells[k] for k in r["cells"]], r["cells"].values())
    f = table.stats.f
    _close([(f.value, f.df_num, f.df_den, f.p_value)], [r["f"]])
