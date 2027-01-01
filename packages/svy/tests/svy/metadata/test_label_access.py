import copy
import pickle

import polars as pl
import pytest

from svy import Sample
from svy.errors._label import LabelAPIRemoved, LabelsReadOnly
from svy.metadata import CategoryScheme, LabellingCatalog, MetadataStore, VariableMeta
from svy.metadata.variable_meta import SchemeRef


@pytest.fixture
def store():
    catalog = LabellingCatalog().register(
        CategoryScheme(concept="yesno", entries={1: "Yes", 0: "No"})
    )
    s = MetadataStore(catalog=catalog)
    s.set_var_labels({"sex": "Gender", "age": "Age in years"})
    s.set_value_labels({"sex": {1: "Male", 2: "Female"}})
    s.set("q", VariableMeta(name="q", scheme_ref=SchemeRef(concept="yesno")))
    return s


class TestVarLabels:
    def test_every_labelled_variable(self, store):
        assert store.var_labels == {"sex": "Gender", "age": "Age in years"}

    def test_follows_later_setters(self, store):
        store.set_var_labels({"age": "Age"})
        assert store.var_labels["age"] == "Age"


class TestValueLabels:
    def test_direct_and_catalog_labels(self, store):
        assert store.value_labels == {"sex": {1: "Male", 2: "Female"}, "q": {1: "Yes", 0: "No"}}

    def test_variable_without_value_labels_is_absent(self, store):
        assert "age" not in store.value_labels

    def test_follows_later_setters(self, store):
        store.set_value_labels({"age": {0: "Under 1"}})
        assert store.value_labels["age"] == {0: "Under 1"}

    def test_prints_as_a_dict(self, store):
        assert repr(store.value_labels["sex"]) == "{1: 'Male', 2: 'Female'}"


class TestPrinted:
    @pytest.mark.parametrize(
        "labels, text",
        [
            pytest.param(
                {
                    "1": "very happy",
                    "2": "pretty happy",
                    "2147483625": "refused",
                    "3": "not happy",
                },
                "         1  very happy\n"
                "         2  pretty happy\n"
                "         3  not happy\n"
                "2147483625  refused",
                id="numbers stored as text",
            ),
            pytest.param({10: "Ten", 9: "Nine"}, " 9  Nine\n10  Ten", id="integers"),
            pytest.param({2.5: "High", 1.0: "Low"}, "1.0  Low\n2.5  High", id="floats"),
            pytest.param(
                {1: "Yes", 0: "No", -8: "Don't know", -99: "Refused"},
                "-99  Refused\n -8  Don't know\n  0  No\n  1  Yes",
                id="negative codes",
            ),
            pytest.param(
                {"R": "Refused", "10": "Ten or more", "DK": "Don't know", "2": "Two"},
                " 2  Two\n10  Ten or more\n R  Refused\nDK  Don't know",
                id="text codes last, in the order given",
            ),
            pytest.param(
                {"nan": "Not a number", "inf": "No limit", "3": "Three"},
                "  3  Three\nnan  Not a number\ninf  No limit",
                id="text that float() reads",
            ),
            pytest.param(
                {None: "Missing", True: "Yes"}, "True  Yes\nNone  Missing", id="a None code"
            ),
            pytest.param({1: "Yes"}, "1  Yes", id="one label"),
        ],
    )
    def test_codes_of_a_variable(self, labels, text):
        store = MetadataStore()
        store.set_value_labels({"x": labels})
        view = store.value_labels["x"]
        assert str(view) == text
        assert list(view.items()) == list(labels.items())

    @pytest.mark.parametrize(
        "n, text",
        [
            (1, "Value labels for 1 variable: v1"),
            (5, "Value labels for 5 variables: v1, v2, v3, v4, v5"),
            (7, "Value labels for 7 variables: v1, v2, v3, v4, v5, ... (+2 more)"),
        ],
    )
    def test_value_labels_of_all_variables(self, n, text):
        store = MetadataStore()
        store.set_value_labels({f"v{i}": {1: "Yes"} for i in range(1, n + 1)})
        assert str(store.value_labels) == text

    def test_variable_labels(self, store):
        assert str(store.var_labels) == "sex  Gender\nage  Age in years"

    def test_variable_labels_stop_after_ten(self):
        ten = {f"v{i}": f"Question {i}" for i in range(1, 11)}
        text = (
            "v1   Question 1\n"
            "v2   Question 2\n"
            "v3   Question 3\n"
            "v4   Question 4\n"
            "v5   Question 5\n"
            "v6   Question 6\n"
            "v7   Question 7\n"
            "v8   Question 8\n"
            "v9   Question 9\n"
            "v10  Question 10"
        )
        store = MetadataStore()
        store.set_var_labels(ten)
        assert str(store.var_labels) == text
        store.set_var_labels({"a_long_name": "Question 11", "v12": "Question 12"})
        assert str(store.var_labels) == text + "\n... (+2 more)"

    def test_no_labels(self):
        store = MetadataStore()
        assert str(store.value_labels) == "No value labels"
        assert str(store.var_labels) == "No variable labels"

    def test_repr_is_the_dict(self, store):
        assert repr(store.var_labels) == "{'sex': 'Gender', 'age': 'Age in years'}"
        assert repr(store.value_labels) == (
            "{'sex': {1: 'Male', 2: 'Female'}, 'q': {1: 'Yes', 0: 'No'}}"
        )
        store.set_value_labels({"sex": {"2": "Female", "1": "Male"}})
        assert repr(store.value_labels["sex"]) == "{'2': 'Female', '1': 'Male'}"

    def test_notebook_shows_the_printed_text(self, store):
        pretty = pytest.importorskip("IPython.lib.pretty").pretty
        assert pretty(store.value_labels["q"]) == "0  No\n1  Yes"
        assert pretty(store.value_labels) == "Value labels for 2 variables: sex, q"
        assert pretty(store.var_labels) == "sex  Gender\nage  Age in years"

    def test_notebook_lines_up_labels_inside_a_tuple(self, store):
        pretty = pytest.importorskip("IPython.lib.pretty").pretty
        assert pretty((store.value_labels["q"], 5)) == "(0  No\n 1  Yes,\n 5)"


class TestReadOnly:
    @pytest.mark.parametrize(
        "edit",
        [
            lambda m: m.__setitem__("x", "y"),
            lambda m: m.__delitem__("sex"),
            lambda m: m.update({"x": "y"}),
            lambda m: m.pop("sex"),
            lambda m: m.popitem(),
            lambda m: m.setdefault("x", "y"),
            lambda m: m.clear(),
        ],
    )
    def test_edits_raise(self, store, edit):
        with pytest.raises(LabelsReadOnly, match="set_var_label"):
            edit(store.var_labels)

    def test_inner_mapping_is_read_only(self, store):
        with pytest.raises(LabelsReadOnly, match="set_value_labels"):
            store.value_labels["sex"][1] = "M"

    def test_in_place_union_raises(self, store):
        view = store.var_labels
        with pytest.raises(LabelsReadOnly):
            view |= {"x": "y"}

    def test_read_only_error_is_a_type_error(self, store):
        with pytest.raises(TypeError):
            store.var_labels["x"] = "y"

    @pytest.mark.parametrize("dup", [dict, copy.copy, copy.deepcopy])
    def test_copies_are_plain_dicts(self, store, dup):
        out = dup(store.value_labels)
        out["x"] = {}
        assert type(out) is dict

    def test_pickles_as_a_plain_dict(self, store):
        back = pickle.loads(pickle.dumps(store.value_labels))
        assert type(back) is dict
        assert back["sex"] == {1: "Male", 2: "Female"}


class TestRemovedNames:
    @pytest.mark.parametrize(
        "name, use",
        [
            ("resolve_labels", "meta.var_labels"),
            ("resolve_all", "meta.var_labels"),
            ("set_label", "set_var_label"),
            ("set_labels", "set_var_labels"),
        ],
    )
    def test_store_names_point_to_replacement(self, store, name, use):
        with pytest.raises(LabelAPIRemoved, match=use):
            getattr(store, name)
        assert not hasattr(store, name)

    @pytest.mark.parametrize("name", ["labels", "resolve_labels"])
    def test_sample_names_point_to_meta(self, name):
        s = Sample(pl.DataFrame({"x": [1, 2]}))
        with pytest.raises(LabelAPIRemoved, match="sample.meta"):
            getattr(s, name)
        assert not hasattr(s, name)

    def test_unknown_names_still_plain_attribute_errors(self, store):
        with pytest.raises(AttributeError) as e:
            store.nope
        assert not isinstance(e.value, LabelAPIRemoved)


def test_sample_meta_reaches_the_same_labels():
    s = Sample(pl.DataFrame({"sex": [1, 2]}))
    s.meta.set_var_labels({"sex": "Gender"})
    s.meta.set_value_labels({"sex": {1: "Male", 2: "Female"}})
    assert s.meta.var_labels["sex"] == "Gender"
    assert s.meta.value_labels["sex"] == {1: "Male", 2: "Female"}
