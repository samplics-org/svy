# tests/svy/imputation/test_linearized_estimates.py
"""Taylor standard errors of a variable svy imputed once.

Expected values follow the definition, one respondent at a time: change that respondent's weight a
little, impute again, and see how the total score of the imputed rows moves.
"""

import dataclasses

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import DataError, EstimationError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

DATA = pl.read_csv(
    Path(__file__).parents[2] / "test_data" / "imputation_24122026.csv"
).with_columns(sex=pl.int_range(pl.len()) * 7 % 5 % 2)
HOTDECK = {"method": "hotdeck", "cells": "g", "rng": 1}
IMPUTERS = {
    "mean": {"method": "mean", "cells": "g"},
    "ratio": {"method": "ratio", "x": "x", "cells": "g"},
    "regression": {"method": "regression", "x": ["x", svy.Cat("g")]},
    "regression_by_g": {"method": "regression", "x": "x", "cells": "g"},
    "random": {"method": "regression", "x": "x", "cells": "g", "add_residual": True, "rng": 1},
    "hotdeck": HOTDECK,
}


# ── The definition ───────────────────────────────────────────────────────────


@dataclasses.dataclass
class Target:
    """An estimate as a function of the weighted totals of some features of a row."""

    features: Callable
    of: Callable


def _domain_mean(value, domain=lambda r: 1.0):
    return Target(lambda r: [domain(r) * 1.0, domain(r) * value(r)], lambda t: t[1] / t[0])


def _y(r):
    return r["y"]


def _moments(r):
    return [1.0, r["y"], r["x"], r["x"] * r["y"], r["y"] ** 2, r["x"] ** 2]


def _covariance(t):
    return t[3] / t[0] - t[1] * t[2] / t[0] ** 2


def _correlation(t):
    vy, vx = t[4] / t[0] - (t[1] / t[0]) ** 2, t[5] / t[0] - (t[2] / t[0]) ** 2
    return _covariance(t) / np.sqrt(vy * vx)


class Definition:
    """The scores of ``target``, and what each respondent adds to them through ``imputers``."""

    def __init__(self, sample, target, imputers, frame):
        self.frame, self.target = frame, target
        self.w = frame["w"].to_numpy().astype(float)
        self.rows = {c: frame[c].to_numpy() for c in frame.columns}
        self.rows |= {y: sample.data[f"{y}_imp"].to_numpy() for y in imputers}
        totals = self._features(self.rows) @ self.w
        step = 1e-5 * np.abs(totals)
        moves = list(zip(np.diag(step), step))
        self.slope = np.array(
            [
                (target.of(totals + m) - target.of(totals - m)) / (2 * h) if h else 0
                for m, h in moves
            ]
        )
        self.own = self.w * (self.slope @ self._features(self.rows))
        self.added = sum(self._added(y, how) for y, how in imputers.items())

    def _features(self, rows):
        size = np.broadcast_shapes(*(np.shape(v) for v in rows.values()))
        return np.stack([np.broadcast_to(f, size) for f in self.target.features(rows)]).astype(
            float
        )

    def score(self, take, y, value):
        """The scores of rows ``take``, each with every value in its row of ``value``."""
        rows = {c: v[take][:, None] for c, v in self.rows.items()} | {y: value}
        return np.tensordot(self.slope, self._features(rows), 1)

    def _added(self, y, how):
        taker = self.frame[y].is_null().to_numpy()
        cells = self.rows[how["cells"]] if "cells" in how else np.zeros(len(taker))
        added = np.zeros(len(self.w))
        for c in np.unique(cells):
            take, give = (
                np.flatnonzero(taker & (cells == c)),
                np.flatnonzero(~taker & (cells == c)),
            )

            def imputed(weight):
                value, p = self.values(y, how, take, give, weight)
                return self.w[take] @ (self.score(take, y, value) @ p)

            for k in give:
                moved = 1e-5 * self.w[k] * (np.arange(len(self.w)) == k)
                added[k] = (imputed(self.w + moved) - imputed(self.w - moved)) / 2e-5
        return added

    def values(self, y, how, take, give, weight):
        """The values the takers can have under ``weight``, by taker, and their probabilities."""
        observed, w = self.rows[y][give], weight[give]
        if how["method"] == "hotdeck":
            return np.tile(observed, (len(take), 1)), w / w.sum()
        one, x, g = np.ones(len(weight)), self.rows["x"], self.rows["g"]
        columns = {"mean": [one], "ratio": [x], "regression": [one, x]}[how["method"]]
        if isinstance(how.get("x"), list):
            columns = [*columns, g == 2, g == 3]
        x = np.column_stack(columns)
        left = one[None, give] * w if how["method"] == "ratio" else x[give].T * w
        b = np.linalg.solve(left @ x[give], left @ observed)
        expected = (x[take] @ b)[:, None]
        if not how.get("add_residual"):
            return expected, np.ones(1)
        return expected + (observed - x[give] @ b), w / w.sum()

    def se(self, variance=None):
        return np.sqrt((variance or between)(self.own + self.added, self.frame))


def between(score, frame):
    """The variance of a total between PSUs drawn with replacement within strata."""
    totals = frame.select("st", "psu", s=pl.Series(score)).group_by("st", "psu").sum()
    return totals.group_by("st").agg(v=pl.len() * pl.col("s").var())["v"].sum()


def _sample(frame=DATA, **design):
    return svy.Sample(frame, svy.Design(stratum="st", psu="psu", wgt="w", **design))


@pytest.fixture(scope="module")
def survey():
    return _sample()


def _impute(sample, **imputers):
    for y, how in imputers.items():
        sample = sample.imputation.impute(y, **how)
    return sample


def _ses(result):
    return [p.se for p in result.estimates]


# ── Against the definition ───────────────────────────────────────────────────

NUMERIC = {
    "mean": (lambda e: e.mean("y"), _domain_mean(_y)),
    "total": (lambda e: e.total("y"), Target(lambda r: [r["y"]], lambda t: t[0])),
    "ratio": (
        lambda e: e.ratio("y", "x"),
        Target(lambda r: [r["y"], r["x"]], lambda t: t[0] / t[1]),
    ),
    "ratio_below": (
        lambda e: e.ratio("x", "y"),
        Target(lambda r: [r["y"], r["x"]], lambda t: t[1] / t[0]),
    ),
    "mean_where": (
        lambda e: e.mean("y", where=svy.col("x") > 8),
        _domain_mean(_y, lambda r: r["x"] > 8),
    ),
    # Its n / (n - 1) is that of the sample.
    "cov": (lambda e: e.cov(["x", "y"]), Target(_moments, lambda t: _covariance(t) * 300 / 299)),
    "corr": (lambda e: e.corr(["y", "x"]), Target(_moments, _correlation)),
}


@pytest.mark.parametrize("statistic", NUMERIC)
@pytest.mark.parametrize("imputer", IMPUTERS)
def test_a_numeric_variable(survey, imputer, statistic):
    sample = _impute(survey, y=IMPUTERS[imputer])
    call, target = NUMERIC[statistic]
    result = call(sample.estimation)
    expected = Definition(sample, target, {"y": IMPUTERS[imputer]}, DATA).se()
    assert _ses(result) == pytest.approx([expected], rel=1e-7)
    assert result.variance == "Taylor + imputation"
    assert result.covariance[0, 0] == pytest.approx(expected**2, rel=1e-7)


def _share(level, domain=lambda r: 1.0):
    return _domain_mean(lambda r: r["e"] == level, domain)


CATEGORICAL = {
    "prop": (lambda e: e.prop("e"), [_share(k) for k in (1, 2, 3)]),
    "prop_by_sex": (
        lambda e: e.prop("e", by="sex"),
        [_share(k, lambda r, s=s: r["sex"] == s) for s in (0, 1) for k in (1, 2, 3)],
    ),
    "count": (
        lambda e: e.total("e", as_factor=True),
        [Target(lambda r, k=k: [r["e"] == k], lambda t: t[0]) for k in (1, 2, 3)],
    ),
    "by": (
        lambda e: e.mean("x", by="e"),
        [_domain_mean(lambda r: r["x"], lambda r, k=k: r["e"] == k) for k in (1, 2, 3)],
    ),
    "by_two": (
        lambda e: e.mean("x", by=["sex", "e"]),
        [
            _domain_mean(lambda r: r["x"], lambda r, s=s, k=k: (r["sex"] == s) & (r["e"] == k))
            for s in (0, 1)
            for k in (1, 2, 3)
        ],
    ),
    "where": (
        lambda e: e.mean("x", where=(svy.col("e") > 1) & (svy.col("sex") == 1), by="g"),
        [
            _domain_mean(
                lambda r: r["x"], lambda r, g=g: (r["e"] > 1) & (r["sex"] == 1) & (r["g"] == g)
            )
            for g in (1, 2, 3)
        ],
    ),
    "where_dict": (
        lambda e: e.mean("x", where={"e": 2}),
        [_domain_mean(lambda r: r["x"], lambda r: r["e"] == 2)],
    ),
    "where_and_by": (
        lambda e: e.total("x", by="e", where=svy.col("e") != 2),
        [Target(lambda r, k=k: [(r["e"] == k) * r["x"]], lambda t: t[0]) for k in (1, 3)],
    ),
    "share_where": (
        lambda e: e.prop("e", where=svy.col("e") > 1),
        [_share(k, lambda r: r["e"] > 1) for k in (1, 2, 3)],
    ),
}


@pytest.mark.parametrize("statistic", CATEGORICAL)
def test_a_categorical_variable(survey, statistic):
    sample = _impute(survey, e=HOTDECK)
    call, targets = CATEGORICAL[statistic]
    result = call(sample.estimation)
    expected = [Definition(sample, t, {"e": HOTDECK}, DATA).se() for t in targets]
    assert _ses(result) == pytest.approx(expected, rel=1e-7, abs=1e-12)
    assert result.variance == "Taylor + imputation"


@pytest.mark.parametrize(
    ("where", "inside"),
    [
        (svy.col("y") > 25, lambda r: r["y"] > 25),
        (svy.col("y") > svy.col("x") * 2, lambda r: r["y"] > r["x"] * 2),
    ],
    ids=["a_number", "another_variable"],
)
def test_a_domain_cut_on_the_variable_estimated(survey, where, inside):
    sample = _impute(survey, y=HOTDECK)
    expected = Definition(sample, _domain_mean(_y, inside), {"y": HOTDECK}, DATA).se()
    result = sample.estimation.mean("y", where=where)
    assert _ses(result) == pytest.approx([expected], rel=1e-7)


def test_two_imputed_variables(survey):
    imputers = {"y": IMPUTERS["regression"], "e": HOTDECK}
    sample = _impute(survey, **imputers)
    result = sample.estimation.mean("y", by="e")
    targets = [_domain_mean(_y, lambda r, k=k: r["e"] == k) for k in (1, 2, 3)]
    expected = [Definition(sample, t, imputers, DATA).se() for t in targets]
    assert _ses(result) == pytest.approx(expected, rel=1e-7)


def test_the_covariance_between_domains(survey):
    sample = _impute(survey, y=IMPUTERS["mean"])
    result = sample.estimation.mean("y", by="sex")
    means = [_domain_mean(_y, lambda r, s=s: r["sex"] == s) for s in (0, 1)]
    a, b = (Definition(sample, t, {"y": IMPUTERS["mean"]}, DATA) for t in means)
    both = between(a.own + a.added + b.own + b.added, DATA)
    expected = (both - a.se() ** 2 - b.se() ** 2) / 2
    assert result.covariance[0, 1] == pytest.approx(expected, rel=1e-6)
    difference = between(a.own + a.added - b.own - b.added, DATA)
    contrast = result.contrast({"0 - 1": {0: 1, 1: -1}})
    assert contrast.estimates[0].se == pytest.approx(np.sqrt(difference), rel=1e-7)


@pytest.mark.parametrize("p", [0.1, 0.5])
def test_a_quantile_inverts_the_share_below_it(survey, p):
    sample = _impute(survey, y=HOTDECK)
    by_sex = sample.estimation.quantile("y", p=p, by="sex")
    completed = sample.estimation.quantile("y_imp", p=p, by="sex")
    for row, plain, s in zip(by_sex.estimates, completed.estimates, (0, 1), strict=True):
        assert row.est == plain.est
        below = _domain_mean(lambda r: r["y"] <= row.est, lambda r, s=s: r["sex"] == s)
        se = Definition(sample, below, {"y": HOTDECK}, DATA).se()
        inside = sample.data.filter(sex=s).sort("y_imp")
        share = inside.filter(pl.col("y_imp") <= row.est)["w"].sum() / inside["w"].sum()
        # t with 15 degrees of freedom: 20 PSUs in 5 strata.
        limits = [share - 2.131449545559323 * se, share + 2.131449545559323 * se]
        cut = inside.select(pl.col("y_imp"), pl.col("w").cum_sum() / pl.col("w").sum())
        expected = [cut.filter(pl.col("w") >= q)["y_imp"][0] for q in limits]
        assert (row.lci, row.uci) == pytest.approx(expected, rel=1e-12)


def test_the_median_is_the_middle_quantile(survey):
    estimation = _impute(survey, y=HOTDECK).estimation
    median, middle = (
        estimation.median("y").estimates[0],
        estimation.quantile("y", p=0.5).estimates[0],
    )
    assert (median.est, median.se) == (middle.est, middle.se)
    assert median.se > estimation.median("y_imp").estimates[0].se


# ── Designs ──────────────────────────────────────────────────────────────────

ABOVE = (
    lambda e: e.mean("x", where=svy.col("y") > 25),
    _domain_mean(lambda r: r["x"], lambda r: r["y"] > 25),
)


def _spread(d, how, c):
    """The takers of cell ``c`` and the variance of the score of each over the values it may have."""
    taker = DATA["y"].is_null().to_numpy()
    cells = DATA["g"].to_numpy() if "cells" in how else np.full(300, c)
    take, give = np.flatnonzero(taker & (cells == c)), np.flatnonzero(~taker & (cells == c))
    value, _ = d.values("y", how, take, give, d.w)
    p = d.w[give] / d.w[give].sum()
    if how["method"] != "hotdeck" and not how.get("add_residual"):
        fitted, _ = d.values("y", how, give, give, d.w)
        residual = d.rows["y"][give] - fitted[:, 0]
        if how["method"] == "ratio":
            # The errors of its model have a variance proportional to x.
            x = d.rows["x"]
            size = np.sqrt(p @ residual**2 / (p @ x[give]) * x[take])[:, None]
            value, p = value + size * [-1, 1], np.array([0.5, 0.5])
        else:
            value = value + residual
    score = d.score(take, "y", value)
    return take, score**2 @ p - (score @ p) ** 2


@pytest.mark.parametrize(
    ("imputer", "statistic"),
    [
        *((i, NUMERIC[k]) for i in IMPUTERS for k in ("mean", "ratio", "cov")),
        ("hotdeck", ABOVE),
    ],
)
def test_a_large_part_of_the_population(imputer, statistic):
    """With 4 of 9 PSUs drawn, who responds and what is drawn add to what the fpc leaves."""
    how = IMPUTERS[imputer]
    sample = _impute(_sample(DATA.with_columns(N=9), pop_size="N"), y=how)
    call, target = statistic
    d = Definition(sample, target, {"y": how}, DATA)
    selected = np.minimum(4 / 9, 1 / d.w)
    expected = 5 / 9 * d.se() ** 2 + (selected * d.added**2).sum()
    for c in (1, 2, 3) if "cells" in how else (0,):
        take, variance = _spread(d, how, c)
        share = selected[take] + (4 / 9 if "rng" in how else 0)
        expected += (d.w[take] ** 2 * share * variance).sum()
    assert _ses(call(sample.estimation)) == pytest.approx([np.sqrt(expected)], rel=1e-6)


def _of_scores(sample, d):
    """The ordinary standard error of the total of the scores, under the same design."""
    z = (d.own + d.added) / d.w
    sample = sample.wrangling.mutate({"z": pl.Series("z", z)})
    return sample.estimation.total("z").estimates[0].se


ONE_PSU = DATA.with_columns(st=pl.when(pl.col("psu") == 1).then(9).otherwise("st"))
DESIGNS = {
    "center": (ONE_PSU, {"singleton": "center"}),
    "scale": (ONE_PSU, {"singleton": "scale"}),
    "skip": (ONE_PSU, {"singleton": "skip"}),
    "self_representing": (ONE_PSU, {"singleton": "self_representing"}),
    "stages": (DATA.with_columns(hh=pl.int_range(pl.len()) // 3), {"ssu": "hh"}),
}


@pytest.mark.parametrize("imputer", ["ratio", "hotdeck"])
@pytest.mark.parametrize("design", DESIGNS)
def test_the_scores_follow_the_design(design, imputer):
    frame, features = DESIGNS[design]
    sample = _impute(_sample(frame, **features), y=IMPUTERS[imputer])
    d = Definition(sample, _domain_mean(_y), {"y": IMPUTERS[imputer]}, frame)
    result = sample.estimation.mean("y")
    assert _ses(result) == pytest.approx([_of_scores(sample, d)], rel=1e-7)


@pytest.mark.parametrize("features", [{}, {"wgt": "w"}], ids=["no_weights", "no_strata_or_psus"])
def test_designs_without_strata_or_psus(features):
    frame = DATA if features else DATA.with_columns(w=1.0)
    sample = _impute(svy.Sample(frame, svy.Design(**features)), y=HOTDECK)
    d = Definition(sample, _domain_mean(_y), {"y": HOTDECK}, frame)
    expected = np.sqrt(300 * np.var(d.own + d.added, ddof=1))
    assert _ses(sample.estimation.mean("y")) == pytest.approx([expected], rel=1e-7)


def test_poststratified_weights():
    sample = _sample().weighting.poststratify({0: 500, 1: 400}, cells="sex", wgt_name="w2")
    frame = DATA.with_columns(w=sample.data["w2"])
    sample = _impute(sample, y=HOTDECK)
    d = Definition(sample, _domain_mean(_y), {"y": HOTDECK}, frame)
    score, sex = d.own + d.added, frame["sex"].to_numpy()
    # A score counts by its distance to the mean of its cell, whose size is known.
    share = d.w / np.bincount(sex, d.w)[sex]
    expected = np.sqrt(between(score - share * np.bincount(sex, score)[sex], frame))
    assert _ses(sample.estimation.mean("y")) == pytest.approx([expected], rel=1e-7)


# ── Data ─────────────────────────────────────────────────────────────────────


def _same(result, expected):
    for name in ("est", "se", "lci", "uci", "n", "df"):
        values = [getattr(p, name) for p in expected.estimates]
        assert [getattr(p, name) for p in result.estimates] == pytest.approx(
            values, rel=1e-9, nan_ok=True
        )
    if expected.covariance is not None:
        np.testing.assert_allclose(result.covariance, expected.covariance, rtol=1e-8, atol=1e-12)


FOLLOWED = {
    "mean": lambda e, y, c, **o: e.mean(y, by="sex", **o),
    "total": lambda e, y, c, **o: e.total(y, **o),
    "ratio": lambda e, y, c, **o: e.ratio(y, "x", by="g", **o),
    "median": lambda e, y, c, **o: e.median(y, by="sex", **o),
    "quantile": lambda e, y, c, **o: e.quantile(y, p=0.3, **o),
    "corr": lambda e, y, c, **o: e.corr([y, "x"], by="sex", **o),
    "cov": lambda e, y, c, **o: e.cov([y, "x"], **o),
    "prop": lambda e, y, c, **o: e.prop(c, by="sex", **o),
    "prop_kg": lambda e, y, c, **o: e.prop(c, ci_method="korn-graubard", **o),
    "count": lambda e, y, c, **o: e.total(c, as_factor=True, **o),
    "by": lambda e, y, c, **o: e.mean("x", by=["sex", c], **o),
    "where": lambda e, y, c, **o: e.mean("x", where=svy.col(y) > 25, **o),
}


@pytest.mark.parametrize("pop_size", [None, "N"])
@pytest.mark.parametrize("call", FOLLOWED)
def test_with_nothing_missing_it_is_the_ordinary_estimate(call, pop_size):
    frame = DATA.with_columns(pl.col("y").fill_null(20.0), pl.col("e").fill_null(1), N=9)
    sample = _impute(_sample(frame, pop_size=pop_size), y=HOTDECK, e=HOTDECK)
    run = FOLLOWED[call]
    result = run(sample.estimation, "y", "e")
    _same(result, run(sample.estimation, "y_imp", "e_imp"))


@pytest.mark.parametrize("call", FOLLOWED)
def test_only_the_standard_error_differs_from_the_completed_column(survey, call):
    estimation = _impute(survey, y=HOTDECK, e=HOTDECK).estimation
    result = FOLLOWED[call](estimation, "y", "e")
    completed = FOLLOWED[call](estimation, "y_imp", "e_imp")
    for a, b in zip(result.estimates, completed.estimates, strict=True):
        assert (a.est, a.n, a.df) == (b.est, b.n, b.df)
        assert a.se != b.se
    assert (result.variance, completed.variance) == ("Taylor + imputation", "Taylor")


@pytest.mark.parametrize("call", FOLLOWED)
def test_the_order_of_the_rows_does_not_matter(call):
    # Cells of two rows: with one donor, a draw does not depend on the order of the rows.
    one = {"method": "hotdeck", "cells": "u", "rng": 1}
    known = [pl.col(y).is_not_null().any().over("u") for y in ("y", "e")]
    frame = DATA.with_columns(u=pl.int_range(pl.len()) * 7919 % 300 // 2).filter(known)
    results = [
        FOLLOWED[call](_impute(_sample(f), y=one, e=one).estimation, "y", "e")
        for f in (frame, frame.sort("x"))
    ]
    _same(*results)


def test_rows_dropped_for_another_variable(survey):
    frame = DATA.with_columns(x2=pl.when(pl.int_range(pl.len()) % 11 > 0).then("x"))
    estimation = _impute(_sample(frame), y=HOTDECK).estimation
    kept = svy.col("x2").is_not_null()
    above = svy.col("y") > 25
    for call, where in (
        (lambda **o: estimation.ratio("y", "x2", **o), kept),
        (lambda **o: estimation.corr(["y", "x", "x2"], **o), kept),
    ):
        _same(call(drop_nulls=True), call(where=where, drop_nulls=True))
    _same(
        estimation.mean("x2", where=above, drop_nulls=True),
        estimation.mean("x2", where=above & kept, drop_nulls=True),
    )


def test_rows_without_weight_give_nothing():
    zero = pl.int_range(pl.len()) % 5 == 0
    frame = DATA.with_columns(w=pl.when(zero).then(0.0).otherwise("w"))
    imputer = IMPUTERS["mean"]
    sample = _impute(_sample(frame), y=imputer)
    d = Definition(sample, _domain_mean(_y), {"y": imputer}, frame)
    assert _ses(sample.estimation.mean("y")) == pytest.approx([d.se()], rel=1e-7)


def test_a_domain_without_rows(survey):
    estimation = _impute(survey, y=HOTDECK).estimation
    for variable, column in (("y", "x"), ("x", "y")):
        (row,) = estimation.mean(variable, where=svy.col(column) > 1e9).estimates
        assert np.isnan(row.est) and np.isnan(row.se)


@pytest.mark.parametrize("dtype", [pl.Boolean, pl.String, pl.Int8, pl.Float64])
def test_the_type_of_a_categorical_variable(survey, dtype):
    frame = DATA.with_columns(e=pl.col("e") > 1)
    as_type = frame.with_columns(pl.col("e").cast(pl.Int8).cast(dtype))
    expected, result = (
        _impute(_sample(f), e=HOTDECK).estimation for f in (frame.cast({"e": pl.Int64}), as_type)
    )
    for call in (lambda e: e.prop("e"), lambda e: e.mean("x", by="e")):
        assert _ses(call(result)) == pytest.approx(_ses(call(expected)), rel=1e-12)


@pytest.mark.parametrize("pop_size", [None, "N"])
@pytest.mark.parametrize("call", ["by", "where", "prop"])
def test_working_in_blocks_changes_nothing(monkeypatch, call, pop_size):
    sample = _sample(DATA.with_columns(N=9), pop_size=pop_size)
    estimation = _impute(sample, y=HOTDECK, e=HOTDECK).estimation
    whole = FOLLOWED[call](estimation, "y", "e")
    for module in ("svy.imputation._linearize", "svy.estimation._linearized"):
        monkeypatch.setattr(f"{module}.AT_ONCE", 100)
    _same(FOLLOWED[call](estimation, "y", "e"), whole)


def test_a_list_of_variables(survey):
    estimation = _impute(survey, y=HOTDECK).estimation
    both = estimation.mean(["y", "x"], by="sex")
    assert [m.variance for m in both] == ["Taylor + imputation", "Taylor"]
    for m, y in zip(both, ("y", "x"), strict=True):
        _same(m, estimation.mean(y, by="sex"))


# ── Refusals ─────────────────────────────────────────────────────────────────


def _another(sample):
    return _impute(sample, e=HOTDECK, y={"method": "regression", "x": ["x", svy.Cat("e")]})


def _model(sample):
    sample = sample.wrangling.mutate({"k": pl.col("y").round()})
    return _impute(sample, y=IMPUTERS["random"], k=IMPUTERS["mean"])


def _hotdeck(sample):
    return _impute(sample, y=HOTDECK)


REFUSED = {
    "from_another": (_another, lambda e: e.mean("y"), "'y' .* from another imputed variable"),
    "by": (_model, lambda e: e.mean("x", by="k"), "'k' .* from a model and defines a domain"),
    "where": (
        _model,
        lambda e: e.mean("y", where=svy.col("y") > 25),
        "'y' .* from a model and defines a domain",
    ),
    "count": (
        _model,
        lambda e: e.total("k", as_factor=True),
        "'k' .* a model, and this is a share",
    ),
    "median": (_model, lambda e: e.median("y"), "'y' .* a model, and this is a quantile"),
    "quantile": (_model, lambda e: e.quantile("y", p=0.2), "this is a quantile"),
    "relative": (
        _hotdeck,
        lambda e: e.mean("x", where=(pl.col("y") > pl.col("y").mean()) | (pl.col("x") > 8)),
        "'y' .* where= compares it with other rows",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_what_needs_replicate_weights_says_why(survey, case):
    impute, call, reason = REFUSED[case]
    sample = impute(survey)
    with pytest.raises(EstimationError, match=reason) as err:
        call(sample.estimation)
    assert err.value.code == "IMPUTATION_NEEDS_REPLICATION"
    assert err.value.where.startswith("Sample.estimation.")
    for way_out in ('method="replication"', "n_imputations=5"):
        assert way_out in err.value.hint
    replicated = impute(survey.weighting.create_bs_wgts(20, rng=1)).estimation
    call(_Replicated(replicated))


class _Replicated:
    """Estimation with ``method="replication"`` in every call."""

    def __init__(self, estimation):
        self._estimation = estimation

    def __getattr__(self, name):
        call = getattr(self._estimation, name)
        return lambda *a, **o: call(*a, method="replication", **o)


def test_changed_data_are_refused(survey):
    sample = _hotdeck(survey).wrangling.filter_records(svy.col("st") > 1)
    with pytest.raises(DataError) as err:
        sample.estimation.mean("y")
    assert err.value.code == "IMPUTATION_OUTDATED"
