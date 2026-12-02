"""New weight and replicate columns, trim's replicates, and the replicate creators' options."""

import numpy as np
import polars as pl
import pytest

from svy import Design, Sample, TrimConfig
from svy.errors import Code, WeightingError


N = 40


@pytest.fixture
def jk() -> Sample:
    rng = np.random.default_rng(20261130)
    df = pl.DataFrame(
        {
            "st": np.repeat([1, 2], N // 2),
            "psu": np.arange(N) // 4,
            "w": rng.uniform(1, 9, N),
            "g": np.tile(["a", "b"], N // 2),
            "x": rng.normal(size=N),
            "resp": np.tile(["rr", "rr", "rr", "nr"], N // 4),
        }
    )
    return Sample(df, Design(stratum="st", psu="psu", wgt="w")).weighting.create_jk_wgts()


CALLS = {
    "adjust": lambda s, **k: s.weighting.adjust("resp", "g", **k),
    "normalize": lambda s, **k: s.weighting.normalize(**k),
    "poststratify": lambda s, **k: s.weighting.poststratify(
        {"a": 50.0, "b": 50.0}, cells="g", **k
    ),
    "standardize": lambda s, **k: s.weighting.standardize("g", shares={"a": 1, "b": 1}, **k),
    "rake": lambda s, **k: s.weighting.rake(controls={"g": {"a": 50.0, "b": 50.0}}, **k),
    "calibrate": lambda s, **k: s.weighting.calibrate(controls={"x": 0.0}, **k),
    "calibrate_matrix": lambda s, **k: s.weighting.calibrate_matrix(
        aux_vars=s.data.select("x").to_numpy(), controls=[0.0], **k
    ),
    "trim": lambda s, **k: s.weighting.trim(upper=8.0, **k),
}


@pytest.mark.parametrize("method", list(CALLS))
class TestReplicateNamesChecked:
    def test_taken_replicate_name_refused_before_any_work(self, jk, method):
        s = jk.wrangling.mutate({"nw2": pl.lit(0.0)})
        before = s.data
        with pytest.raises(WeightingError) as ei:
            CALLS[method](s, wgt_name="nw")
        err = ei.value
        assert err.code == Code.WGT_NAME_EXISTS
        assert "'nw2'" in err.detail
        assert err.hint == f"e.g. {method}(..., wgt_name='nw_2')."
        assert s.data.equals(before)

    def test_unadjusted_replicates_write_no_names(self, jk, method):
        s = jk.wrangling.mutate({"nw2": pl.lit(0.0)})
        out = CALLS[method](s, wgt_name="nw", ignore_reps=True)
        assert out.design.wgt == "nw"
        assert out.design.rep_wgts is None
        assert out.data["nw2"].to_list() == [0.0] * out.data.height

    def test_suggestion_avoids_its_replicates_too(self, jk, method):
        n_reps = len(jk.design.rep_wgts.columns)
        s = jk.wrangling.mutate({"nw": pl.lit(1.0), f"nw_2{n_reps}": pl.lit(0.0)})
        with pytest.raises(WeightingError) as ei:
            CALLS[method](s, wgt_name="nw")
        assert ei.value.hint == f"e.g. {method}(..., wgt_name='nw_3')."


class TestTrimReplicates:
    def test_replicates_take_the_main_factor(self, jk):
        out = jk.weighting.trim(upper=8.0)
        w0, w1 = jk.data["w"].to_numpy(), out.data["trim_wgt"].to_numpy()
        assert (w1 < w0).any()
        old = jk.data.select(jk.design.rep_wgts.columns).to_numpy()
        new = out.data.select(out.design.rep_wgts.columns).to_numpy()
        np.testing.assert_allclose(new, old * (w1 / w0)[:, None], rtol=1e-12)

    def test_ignore_reps_leaves_them_and_drops_the_pairing(self, jk):
        out = jk.weighting.trim(upper=8.0, ignore_reps=True)
        assert out.design.wgt == "trim_wgt" and out.design.rep_wgts is None
        cols = jk.design.rep_wgts.columns
        assert out.data.select(cols).equals(jk.data.select(cols))
        assert not any(c.startswith("trim_wgt") and c != "trim_wgt" for c in out.data.columns)

    def test_in_place_ignore_reps(self, jk):
        out = jk.weighting.trim(upper=8.0, wgt_name=None, ignore_reps=True)
        assert out.design.wgt == "w" and out.design.rep_wgts is None
        assert out.data["w"].max() == pytest.approx(8.0)

    def test_options_are_keyword_only(self, jk):
        with pytest.raises(TypeError):
            jk.weighting.trim(8.0, None, "g")

    def test_trimming_config_unchanged(self, jk):
        cfg = TrimConfig(upper=8.0)
        assert jk.weighting.trim(upper=cfg.upper).data["trim_wgt"].max() == pytest.approx(8.0)


class TestSdrOrderBy:
    """v(total) = (z_1^2 + z_n^2 + sum (z_{k+1} - z_k)^2) / 2 along the order (Fay & Train)."""

    @staticmethod
    def _expected(z: np.ndarray) -> float:
        return 0.5 * (z[0] ** 2 + z[-1] ** 2 + np.sum(np.diff(z) ** 2))

    def test_several_columns_sort_as_a_tuple(self):
        # As text, "10" would sort before "9"; as a tuple (9, ...) comes first.
        df = pl.DataFrame(
            {
                "y": [3.0, 7.0, 2.0, 9.0, 4.0],
                "w": [1.0] * 5,
                "a": [10, 9, 10, 9, 9],
                "b": [1, 2, 0, 1, 3],
            }
        )
        out = Sample(df, Design(wgt="w")).weighting.create_sdr_wgts(n_reps=8, order_by=["a", "b"])
        v = out.estimation.total(y="y", method="replication").estimates[0].se ** 2
        z = df.sort(["a", "b"])["y"].to_numpy()
        assert v == pytest.approx(self._expected(z), rel=1e-10)

    def test_non_integer_order_column(self):
        df = pl.DataFrame({"y": [3.0, 7.0, 2.0, 9.0], "w": [1.0] * 4, "t": [0.4, 0.1, 0.3, 0.2]})
        out = Sample(df, Design(wgt="w")).weighting.create_sdr_wgts(n_reps=8, order_by="t")
        v = out.estimation.total(y="y", method="replication").estimates[0].se ** 2
        assert v == pytest.approx(self._expected(df.sort("t")["y"].to_numpy()), rel=1e-10)

    def test_unknown_column(self):
        df = pl.DataFrame({"y": [1.0, 2.0], "w": [1.0, 1.0]})
        with pytest.raises(WeightingError) as ei:
            Sample(df, Design(wgt="w")).weighting.create_sdr_wgts(order_by=["y", "nope"])
        assert ei.value.code == Code.MISSING_COLUMNS
        assert ei.value.got == ["nope"]


class TestRandomState:
    @pytest.fixture
    def even(self) -> Sample:
        df = pl.DataFrame(
            {
                "st": [1] * 8 + [2] * 8,
                "psu": np.arange(16) // 2,
                "w": [1.0] * 16,
            }
        )
        return Sample(df, Design(stratum="st", psu="psu", wgt="w"))

    @pytest.mark.parametrize(
        "create",
        [
            lambda s, r: s.weighting.create_brr_wgts(shuffle=True, rstate=r),
            lambda s, r: s.weighting.create_jk_wgts(paired=True, shuffle=True, rstate=r),
        ],
        ids=["brr", "jk2"],
    )
    def test_generator_draws_like_its_seed(self, even, create):
        a = create(even, np.random.default_rng(7))
        b = create(even, np.random.default_rng(7))
        cols = a.design.rep_wgts.columns
        assert a.data.select(cols).equals(b.data.select(cols))
