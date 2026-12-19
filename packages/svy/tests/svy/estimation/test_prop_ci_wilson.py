# tests/svy/estimation/test_prop_ci_wilson.py
"""
Wilson intervals against R survey 4.5, svyciprop(method="wilson").

  - Small df: 2 strata x 4 PSUs x 10 persons, domain female == 1 (df 6, or 3 in a stratum).
  - Large df: svy_synthetic_sample_07082025.csv, complete cases (922 rows).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from svy import Design, Sample, col


DATA = Path(__file__).resolve().parents[2] / "test_data" / "svy_synthetic_sample_07082025.csv"
R_TOL = 1e-9  # the reference values are printed to 15 decimals

SUCCESSES = {1: [1, 2, 0, 3], 2: [2, 1, 4, 1]}  # among the 5 women of each PSU

# p, se, df, lci, uci
R_FEMALE = (0.366666666666667, 0.103637545034320, 6, 0.169312313190238, 0.621853175267483)
R_FEMALE_BY_STRATUM = {
    1: (0.3, 0.129099444873581, 3, 0.070497387987119, 0.707749361601853),
    2: (0.4, 0.141421356237310, 3, 0.111191380119678, 0.780348575960922),
}


def _small_df_sample() -> Sample:
    rows = [
        {
            "stratum": h,
            "psu": f"{h}-{k}",
            "female": int(j < 5),
            "wgt": 10.0 * h,
            "y": int(j < SUCCESSES[h][k]) if j < 5 else int(j < 7),
        }
        for h in (1, 2)
        for k in range(4)
        for j in range(10)
    ]
    return Sample(pl.DataFrame(rows), Design(stratum="stratum", psu="psu", wgt="wgt"))


def _assert_matches_r(e, ref):
    p, se, df, lci, uci = ref
    assert e.df == df
    assert (e.est, e.se) == (pytest.approx(p, abs=R_TOL), pytest.approx(se, abs=R_TOL))
    assert (e.lci, e.uci) == (pytest.approx(lci, abs=R_TOL), pytest.approx(uci, abs=R_TOL))


def _level(result, level) -> list:
    return [e for e in result.estimates if str(e.y_level) == str(level)]


@pytest.mark.parametrize("method", ["taylor", "replication"])
def test_small_df_matches_r(method):
    s = _small_df_sample()
    if method == "replication":
        s = s.weighting.create_jk_wgts()
    r = s.estimation.prop("y", where=col("female") == 1, ci_method="wilson", method=method)
    (e,) = _level(r, 1)
    _assert_matches_r(e, R_FEMALE)

    p, se, df, lci, uci = R_FEMALE
    (complement,) = _level(r, 0)
    _assert_matches_r(complement, (1 - p, se, df, 1 - uci, 1 - lci))


def test_small_df_by_group_matches_r():
    r = _small_df_sample().estimation.prop(
        "y", where=col("female") == 1, by="stratum", ci_method="wilson"
    )
    cells = {int(e.by_level[0]): e for e in _level(r, 1)}
    assert cells.keys() == R_FEMALE_BY_STRATUM.keys()
    for h, ref in R_FEMALE_BY_STRATUM.items():
        _assert_matches_r(cells[h], ref)


@pytest.mark.parametrize(
    "design, ref",
    [
        (
            dict(),
            (0.507348258357226, 0.019230989253045, 921, 0.469672037027401, 0.544941199467683),
        ),
        (
            dict(stratum="region"),
            (0.507348258357226, 0.019253739224459, 918, 0.469627509079680, 0.544985530666348),
        ),
        (
            dict(psu="cluster"),
            (0.507348258357226, 0.016496761195417, 59, 0.474378123948905, 0.540254600424203),
        ),
        (
            dict(stratum="region", psu="cluster"),
            (0.507348258357226, 0.016771259584064, 56, 0.473793941936403, 0.540836504062585),
        ),
    ],
    ids=["srs", "stratified", "clustered", "stratified_clustered"],
)
def test_larger_df_matches_r(design, ref):
    data = pl.read_csv(DATA, null_values=["NA", "NaN"]).drop_nulls()
    assert data.height == 922
    r = Sample(data, Design(wgt="samp_wgt", **design)).estimation.prop("resp2", ci_method="wilson")
    (e,) = _level(r, 1)
    _assert_matches_r(e, ref)


@pytest.mark.parametrize("n", [1, 40, 382, 10_000])
def test_respondent_count_does_not_enter(n):
    est = _small_df_sample().estimation
    lci, uci = est._compute_prop_ci(0.349392501351121, 0.034629008344635, 0.05, 7, n, "wilson")
    assert lci == pytest.approx(0.2728893348733043, abs=1e-12)
    assert uci == pytest.approx(0.4345259187974720, abs=1e-12)
