"""Goals return new objects; frames carry every input; Power is stable; old names guide."""

import polars as pl
import pytest

import svy

from svy.errors import Code, SelectionError, UnknownNameError
from svy.size import Power, SampleSize, Size


class TestNewObjects:
    def test_sample_size_goals_leave_the_start_empty(self):
        ss = SampleSize()
        a = ss.estimate_prop(p=0.3, moe=0.05)
        b = ss.estimate_mean(sigma=10, moe=1)
        assert ss.n is None and ss.target is None
        # 1.96^2 * 0.21 / 0.05^2 = 322.7; 1.96^2 * 100 / 1 = 384.1
        assert (a.n, b.n) == (323, 385)

    def test_group_labels_do_not_leak_into_the_next_goal(self):
        c = SampleSize().compare_props(0.3, 0.4, group_labels=["ctl", "trt"])
        assert c.to_polars()["group"].to_list() == ["ctl", "trt"]
        d = c.compare_props(0.3, 0.4)
        assert d.to_polars()["group"].to_list() == ["group1", "group2"]

    def test_power_goals_leave_the_start_empty(self):
        pw = Power()
        a = pw.test_mean(0, 0.5, 1, 32)
        assert a is not pw and pw.rows == [] and pw.target is None
        assert a.power == pytest.approx(0.807430419433, abs=1e-10)


class TestFrames:
    def test_per_stratum_inputs_are_that_strata_values(self):
        df = (
            SampleSize()
            .estimate_prop(p={"a": 0.3, "b": 0.5}, moe=0.05, alpha={"a": 0.05, "b": 0.1}, deff=1.5)
            .to_polars()
        )
        assert df["stratum"].to_list() == ["a", "b"]
        assert df["p"].to_list() == [0.3, 0.5]
        assert df["alpha"].to_list() == [0.05, 0.1]
        assert df["deff"].to_list() == [1.5, 1.5]
        assert df["n"].dtype == pl.Int64

    def test_power_comparison_is_one_row_per_group(self):
        df = Power().compare_means(10, 12, 4, n=(50, 60), group_labels=["ctl", "trt"]).to_polars()
        assert df.columns[:5] == ["group", "n", "n_eff", "effect", "power"]
        assert df["group"].to_list() == ["ctl", "trt"]
        assert df["n"].to_list() == [50.0, 60.0]
        assert (df["goal"][0], df["solve"][0], df["mu2"][0]) == ("compare_means", "power", 12)

    def test_allocation_component_without_an_allocation(self):
        with pytest.raises(SelectionError) as ei:
            SampleSize().estimate_mean(sigma=12, moe=1.5).to_polars(component="allocation")
        assert ei.value.code == Code.METHOD_NOT_APPLICABLE and ei.value.param == "component"

    def test_unknown_component(self):
        with pytest.raises(SelectionError) as ei:
            SampleSize().estimate_mean(sigma=12, moe=1.5).to_polars(component="steps")
        assert ei.value.code == Code.INVALID_CHOICE and ei.value.got == "steps"

    def test_size_is_always_a_list(self):
        (s,) = SampleSize().estimate_mean(sigma=12, moe=1.5).size
        assert isinstance(s, Size) and s.n == 246


class TestSignatures:
    def test_sigma2_is_keyword_only(self):
        with pytest.raises(TypeError):
            SampleSize().compare_means(10, 12, 4, 5)
        assert SampleSize().compare_means(10, 12, 4, sigma2=4).n == (63, 63)

    def test_allocate_power_is_exponent(self):
        with pytest.raises(TypeError, match="power"):
            SampleSize().allocate(60, pop_size={"a": 100, "b": 400}, power=0.5)

    def test_no_rich_table_export(self):
        assert not hasattr(SampleSize, "to_rich_table")


@pytest.mark.parametrize("name", ["TargetMean", "TargetProp", "TargetTwoMeans", "TargetTwoProps"])
def test_targets_left_the_top_level(name):
    with pytest.raises(UnknownNameError) as ei:
        getattr(svy, name)
    assert f"svy.size.{name}" in ei.value.detail
    assert getattr(svy.size, name).__name__ == name


class TestAlternative:
    def test_less_sizes_as_greater_mirrored(self):
        # (1.6449 + 0.8416)^2 * 0.24 / 0.1^2 = 148.4
        less = SampleSize().test_prop(0.5, 0.4, alternative="less").n
        assert less == SampleSize().test_prop(0.5, 0.6, alternative="greater").n == 149

    def test_less_with_a_margin(self):
        # H1: epsilon < 0.5 at epsilon = 0: ((1.6449 + 0.8416) / 0.5)^2 = 24.7
        assert SampleSize().test_mean(0, 0, 1, alternative="less", delta=0.5).n == 25

    def test_equivalence(self):
        # ((z_.95 + z_.90) / (0.5 - 0)) ^ 2 = ((1.6449 + 1.2816) / 0.5)^2 = 34.3
        assert SampleSize().test_mean(0, 0, 1, alternative="equivalence", delta=0.5).n == 35

    def test_side_is_checked_per_stratum(self):
        with pytest.raises(SelectionError) as ei:
            SampleSize().compare_means(
                {"a": 0, "b": 0}, {"a": 1, "b": -1}, 1, alternative="greater"
            )
        assert ei.value.code == Code.INFEASIBLE_DESIGN and "epsilon=-1" in ei.value.detail

    def test_mde_less_with_a_margin(self):
        # 0.2 - (1.6449 + 0.8416) / sqrt(25)
        e = Power().mde_mean(0, 1, 25, alternative="less", delta=0.2).effect
        assert e == pytest.approx(0.2 - 0.497294972105, abs=1e-9)

    def test_mde_side_follows_the_alternative(self):
        up = Power().mde_prop(0.3, 200, alternative="greater")
        down = Power().mde_prop(0.3, 200, alternative="less")
        assert up.effect > 0 > down.effect
        assert down.to_polars()["direction"].to_list() == ["lower"]

    def test_frames_carry_the_alternative(self):
        df = SampleSize().test_mean(0, 0.5, 1, alternative="greater").to_polars()
        assert df["alternative"].to_list() == ["greater"] and "two_sides" not in df.columns
        pw = Power().test_mean(0, 0.5, 1, 25, alternative="less").to_polars()
        assert pw["alternative"].to_list() == ["less"]
