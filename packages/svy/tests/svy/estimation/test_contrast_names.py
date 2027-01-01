# tests/svy/estimation/test_contrast_names.py
"""Names of several contrasts: the result must be able to tell them apart.

Expected values are worked by hand from x = 1, 2, 2, 3 with weights of 1.
"""

from __future__ import annotations

import polars as pl
import pytest

import svy

from svy import estd
from svy.errors import EstimationError


@pytest.fixture()
def prop():
    df = pl.DataFrame({"x": [1, 2, 2, 3], "w": [1.0] * 4})
    return svy.Sample(df, svy.Design(wgt="w")).estimation.prop("x")


@pytest.fixture(scope="module")
def models():
    n = 60
    df = pl.DataFrame(
        {
            "z": [(i * 7) % 11 / 3 for i in range(n)],
            "u": [(i * 5) % 13 / 4 for i in range(n)],
            "k": [1 + (i * i + i // 3) % 3 for i in range(n)],
            "w": [1.0 + i % 3 for i in range(n)],
        }
    )
    glm = svy.Sample(df, svy.Design(wgt="w")).glm
    return {
        "glm": (glm.continuous("k", x=["z", "u"]), "z", "u"),
        "ordinal": (glm.ordinal("k", x=["z", "u"]), "z", "u"),
        "multinomial": (glm.multinomial("k", x=["z", "u"]), (2, "z"), (2, "u")),
    }


def _same_text(result, contrasts) -> EstimationError:
    with pytest.raises(EstimationError, match="Contrast names are the same as text") as e:
        result.contrast(contrasts)
    assert isinstance(e.value, ValueError)
    assert e.value.code == "CONTRAST_INVALID_SPEC"
    return e.value


@pytest.mark.parametrize(
    ("names", "listed"),
    [
        ((1, "1"), "1 and '1'"),
        (("1", 1), "'1' and 1"),
        ((None, "None"), "None and 'None'"),
        ((True, "True"), "True and 'True'"),
        ((0.5, "0.5"), "0.5 and '0.5'"),
        (((1, 2), "(1, 2)"), "(1, 2) and '(1, 2)'"),
    ],
    ids=["int", "text first", "none", "bool", "float", "tuple"],
)
@pytest.mark.parametrize(
    ("first", "second"),
    [({2: 1}, {3: 1}), (estd(2), estd(3)), ({2: 1}, estd(3)), ({2: 1}, {2: 1})],
    ids=["dicts", "expressions", "both forms", "same contrast"],
)
def test_names_with_the_same_text_raise(prop, names, listed, first, second):
    error = _same_text(prop, dict(zip(names, (first, second), strict=True)))
    assert listed in str(error)
    assert error.got == list(names)


def test_every_clash_is_listed_without_the_other_names(prop):
    error = _same_text(
        prop, {1: {1: 1}, "gap": {2: 1}, 2: {2: 1}, "1": {3: 1}, "2": {3: 1}, 3: {3: 1}}
    )
    assert "1 and '1'; 2 and '2'" in str(error)
    assert error.got == [1, "1", 2, "2"]


@pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")
@pytest.mark.parametrize("model", ["glm", "ordinal", "multinomial"])
def test_model_contrasts_with_the_same_text_raise(models, model):
    fit, a, b = models[model]
    assert "1 and '1'" in str(_same_text(fit, {1: {a: 1}, "1": {b: 1}}))


@pytest.mark.parametrize(
    ("contrasts", "expected"),
    [
        ({1: {2: 1}, "2": {3: 1}}, [("1", 0.5), ("2", 0.25)]),
        ({"1": {2: 1}, "01": {3: 1}, "1 ": {1: 2}}, [("1", 0.5), ("01", 0.25), ("1 ", 0.5)]),
        ({"a": {2: 1}, "A": {3: 1}}, [("a", 0.5), ("A", 0.25)]),
        ({1: {2: 1}}, [("1", 0.5)]),
        ({1: estd(2) - estd(3), None: {2: 1}}, [("1", 0.25), ("None", 0.5)]),
    ],
    ids=["number and text", "close spellings", "case", "one contrast", "both forms"],
)
def test_names_that_differ_keep_every_contrast(prop, contrasts, expected):
    rows = prop.contrast(contrasts).estimates
    assert [r.contrast for r in rows] == [name for name, _ in expected]
    assert [r.est for r in rows] == pytest.approx([est for _, est in expected], abs=1e-12)


def test_keys_of_one_contrast_may_have_the_same_text(prop):
    (row,) = prop.contrast({2: 1, "3": -1}).estimates
    assert row.est == pytest.approx(0.25, abs=1e-12)
