import json
import warnings

import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal

import svy

from svy.errors import ExperimentalWarning
from svy.errors._model import ModelError
from svy.serialize import from_json, to_json, to_polars


@pytest.fixture
def sample():
    rng = np.random.default_rng(3)
    n = 600
    df = pl.DataFrame(
        {
            "str": rng.integers(1, 5, n),
            "psu": np.arange(n) // 10,
            "w": rng.uniform(1, 3, n),
            "area": rng.integers(1, 3, n).astype(float),
            "renda": rng.integers(1, 4, n),
            "sex": rng.integers(1, 3, n),
        }
    )
    noise = rng.normal(0, 1, n)
    df = df.with_columns(
        y=((pl.col("area") == 2).cast(int) + pl.col("renda") * 0.3 + noise > 1.5).cast(int)
    )
    s = svy.Sample(df, svy.Design(stratum="str", psu="psu", wgt="w"))
    s.meta.set_value_labels({"area": {1: "URBANA", 2: "RURAL"}})
    s.meta.set_value_labels({"renda": {1: "Até 1 SM", 2: "Mais de 1 SM até 2 SM", 3: "2+ SM"}})
    return s


def _fit(s, *x, **kw):
    return s.glm.binary("y", x=list(x), **kw)


def test_terms_print_value_labels(sample):
    fit = _fit(sample, svy.Cat("area"), svy.Cat("renda"))
    out = fit.__plain_str__()
    assert "area_RURAL" in out and "renda_Mais de 1 SM até 2 SM" in out
    assert "area_RURAL" in str(fit)


def test_term_keeps_the_code_and_to_polars_adds_the_label(sample):
    fit = _fit(sample, svy.Cat("area"))
    frame = fit.to_polars()
    assert frame["term"].to_list() == ["_intercept_", "area_2.0"]
    assert frame["term_label"].to_list() == ["_intercept_", "area_RURAL"]


def test_levels_stay_in_code_order(sample):
    fit = _fit(sample, svy.Cat("renda"))
    assert [c.label for c in fit.coefs[1:]] == ["renda_Mais de 1 SM até 2 SM", "renda_2+ SM"]


def test_ref_by_label_equals_ref_by_code(sample):
    by_label = _fit(sample, svy.Cat("area", ref="RURAL"))
    by_code = _fit(sample, svy.Cat("area", ref=2))
    assert [c.est for c in by_label.coefs] == [c.est for c in by_code.coefs]
    assert by_label.coefs[1].label == "area_URBANA"


def test_unknown_ref_still_raises(sample):
    with pytest.raises(ModelError) as e:
        _fit(sample, svy.Cat("area", ref="NOPE"))
    assert e.value.code == "CAT_REF_NOT_FOUND"


def test_ref_label_shared_by_two_levels_raises(sample):
    sample.meta.set_value_labels({"renda": {1: "A", 2: "B", 3: "B"}})
    with pytest.raises(ModelError) as e:
        _fit(sample, svy.Cat("renda", ref="B"))
    assert e.value.code == "CAT_REF_AMBIGUOUS"


def test_shared_label_names_carry_the_code(sample):
    sample.meta.set_value_labels({"renda": {1: "A", 2: "B", 3: "B"}})
    fit = _fit(sample, svy.Cat("renda"))
    assert [c.label for c in fit.coefs[1:]] == ["renda_B (2)", "renda_B (3)"]


def test_cross_terms_use_labels(sample):
    fit = _fit(sample, svy.Cross(svy.Cat("area"), svy.Cat("sex")))
    assert fit.coefs[1].label == "area_RURAL:sex_2"


def test_ref_by_label(sample):
    fit = _fit(sample, svy.Cat("area", ref="RURAL"))
    assert fit.coefs[1].term == "area_1.0"


def test_unlabelled_column_unchanged(sample):
    fit = _fit(sample, svy.Cat("sex"))
    assert fit.coefs[1].label is None


def test_margins_contrast_uses_labels(sample):
    glm = sample.glm.binary("y", x=[svy.Cat("area")])
    m = glm.margins(variables=["area"])
    m = m[0] if isinstance(m, list) else m
    assert m.to_polars()["contrast"].to_list() == ["RURAL - URBANA"]


def test_predict_unaffected(sample):
    glm = sample.glm.binary("y", x=[svy.Cat("area")])
    bare = svy.Sample(sample.data, sample.design)
    unlabelled = bare.glm.binary("y", x=[svy.Cat("area")])
    assert unlabelled.coefs[1].label is None
    new = sample.data.head(5)
    assert glm.predict(new).est.tolist() == unlabelled.predict(new).est.tolist()


def test_saved_fit_keeps_the_codes(sample):
    fit = _fit(sample, svy.Cat("area"))
    back = svy.serialize.from_json(svy.serialize.to_json(fit))
    assert back.coefs[1].term == "area_2.0"


# --- margins and predictions ---


def _cells(result):
    """The first printed column, one entry per margin."""
    return [line.split("  ")[0] for line in _body(result)]


def _body(result):
    return [ln.strip() for ln in result.__plain_str__().splitlines()[4:] if ln.strip()]


def _outcome_fit(sample, method, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return getattr(sample.glm, method)("renda", x=[svy.Cat("area"), svy.Cat("sex")], **kw)


RENDA = ["Até 1 SM", "Mais de 1 SM até 2 SM", "2+ SM"]


def test_margins_at_prints_labels_and_to_polars_keeps_the_codes(sample):
    m = _fit(sample, svy.Cat("area"), svy.Cat("sex")).margins(at={"area": None})
    assert _cells(m) == ["URBANA", "RURAL"]
    assert "URBANA" in str(m) and "1.00" not in str(m)
    assert m.at["area"].tolist() == [1.0, 2.0]
    frame = m.to_polars()
    assert frame.columns[:5] == ["term", "y_var", "area", "area_label", "est"]
    assert frame["area"].to_list() == [1.0, 2.0]
    assert frame["area_label"].to_list() == ["URBANA", "RURAL"]


def test_margins_at_without_labels_prints_the_code(sample):
    m = _fit(sample, svy.Cat("area"), svy.Cat("sex")).margins(at={"sex": None})
    assert _cells(m) == ["1", "2"]
    assert "sex_label" not in m.to_polars().columns


def test_margins_at_a_continuous_predictor_prints_numbers(sample):
    # `renda` has value labels, but here it enters as a number.
    m = _fit(sample, "renda", svy.Cat("area")).margins(at={"renda": [1, 2.5]})
    assert _cells(m) == ["1.00", "2.50"]
    assert "renda_label" not in m.to_polars().columns


def test_joint_and_conditional_margins_label_each_variable(sample):
    fit = _fit(sample, svy.Cat("area"), svy.Cat("sex"), "renda")
    joint = fit.margins(at={("area", "sex"): [(2.0, 1), (1.0, 2)]}).to_polars()
    assert joint.columns[2:5] == ["area", "area_label", "sex"]
    assert joint["area_label"].to_list() == ["RURAL", "URBANA"]

    stacked = fit.margins(at={"area": None, "renda": [1]}).to_polars()
    assert stacked["area_label"].to_list() == ["URBANA", "RURAL", None]

    effects = fit.margins(variables="sex", at={"area": None}).to_polars()
    assert effects["area_label"].to_list() == ["URBANA", "RURAL"]
    assert effects["contrast"].to_list() == ["2 - 1"] * 2


@pytest.mark.parametrize("method", ["ordinal", "multinomial"])
def test_outcome_levels_print_labels(sample, method):
    fit = _outcome_fit(sample, method)
    m = fit.margins(variables="sex")
    assert all(label in text for label, text in zip(RENDA, _body(m), strict=True))
    assert "1.00" not in m.__plain_str__()
    frame = m.to_polars()
    assert frame.columns[2:6] == ["contrast", "outcome", "outcome_label", "est"]
    assert frame["outcome"].to_list() == [1, 2, 3]
    assert frame["outcome_label"].to_list() == RENDA

    one = fit.margins(at={"area": None}, outcome="2+ SM").to_polars()
    assert one["outcome"].to_list() == [3, 3]
    assert one["outcome_label"].to_list() == ["2+ SM"] * 2
    assert one["area_label"].to_list() == ["URBANA", "RURAL"]


@pytest.mark.parametrize("method", ["ordinal", "multinomial"])
def test_predicted_levels_print_labels(sample, method):
    pred = _outcome_fit(sample, method).predict(sample.data.head(2))
    for text in (str(pred), pred.__plain_str__()):
        assert "P(Até 1 SM)" in text and "P(2+ SM)" in text and "P(1)" not in text
    frame = pred.to_polars()
    assert frame.columns[2:5] == ["level", "level_label", "est"]
    assert frame["level"].to_list() == [1, 2, 3] * 2
    assert frame["level_label"].to_list() == RENDA * 2

    empty = _outcome_fit(sample, method).predict(sample.data.clear()).to_polars()
    assert empty.height == 0 and empty.schema["level_label"] == pl.String


def test_unlabelled_outcome_has_no_label_column(sample):
    sample.meta.set_value_labels({"renda": {}})
    fit = _outcome_fit(sample, "multinomial")
    m = fit.margins(variables="area")
    assert "outcome_label" not in m.to_polars().columns
    assert "1.00" not in m.__plain_str__()
    pred = fit.predict(sample.data.head(1))
    assert "P(1)" in str(pred) and "level_label" not in pred.to_polars().columns


def test_levels_sharing_a_label_stay_apart(sample):
    sample.meta.set_value_labels({"renda": {1: "low", 2: "low", 3: "high"}})
    fit = _outcome_fit(sample, "ordinal")
    want = ["low (1)", "low (2)", "high"]
    assert fit.margins(variables="area").to_polars()["outcome_label"].to_list() == want
    assert fit.predict(sample.data.head(1)).to_polars()["level_label"].to_list() == want


def test_labels_do_not_change_the_numbers(sample):
    labelled = _outcome_fit(sample, "ordinal").margins(at={"area": None}).to_polars()
    sample.meta.set_value_labels({"renda": {}, "area": {}})
    plain = _outcome_fit(sample, "ordinal").margins(at={"area": None}).to_polars()
    assert_frame_equal(labelled.drop("area_label", "outcome_label"), plain)


def test_a_variable_named_like_the_label_column_keeps_it(sample):
    s = sample.wrangling.rename_columns({"sex": "area_label"})
    fit = _fit(s, svy.Cat("area"), svy.Cat("area_label"))
    frame = fit.margins(at={("area_label", "area"): [(1, 2.0), (2, 1.0)]}).to_polars()
    assert frame["area_label"].to_list() == [1, 2]
    assert frame["area"].to_list() == [2.0, 1.0]


@pytest.mark.parametrize("method", ["ordinal", "multinomial"])
def test_saved_results_keep_the_labels(sample, method):
    fit = _outcome_fit(sample, method)
    for result in (
        fit.margins(variables="area"),
        fit.margins(at={("area", "sex"): None}),
        fit.predict(sample.data.head(3)),
    ):
        assert_frame_equal(to_polars(from_json(to_json(result))), result.to_polars())


def test_payloads_saved_before_the_labels_still_read(sample):
    fit = _outcome_fit(sample, "ordinal")
    for result, fields in (
        (fit.margins(at={"area": None}), ["at_labels", "outcome_labels"]),
        (fit.predict(sample.data.head(1)), ["level_labels"]),
    ):
        payload = json.loads(to_json(result))
        for field in fields:
            assert payload.pop(field)
        frame = to_polars(from_json(json.dumps(payload)))
        want = result.to_polars()
        assert_frame_equal(frame, want.drop([c for c in want.columns if c.endswith("_label")]))
