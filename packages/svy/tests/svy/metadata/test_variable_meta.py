# tests/test_variable_meta.py
"""
Tests for the unified variable metadata system.
"""

import msgspec
import polars as pl
import pytest

from svy import Sample
from svy.core.enumerations import MeasurementType, MetadataSource
from svy.errors import Code, LabelError
from svy.metadata import (
    CategoryScheme,
    MetadataStore,
    SchemeRef,
    VariableMeta,
)
from svy.metadata.labels import SchemeEntry
from svy.metadata.variable_meta import ResolvedLabels, ValueLabel


class TestValueLabelRoundTrip:
    """The same defect, in the two places it also lived.

    `VariableMeta.value_labels` and `ResolvedLabels.value_labels` were
    `dict[Category, str]` and corrupted *silently* — {1: "Male"} decoded as
    {"1": "Male"}, with no error — so every join against an integer-coded
    column would then miss.
    """

    def test_variable_meta_value_labels_keep_their_code_types(self):
        v = VariableMeta(name="sex", value_labels={1: "Male", 2: "Female"})
        back = msgspec.json.decode(msgspec.json.encode(v), type=VariableMeta)
        assert back.labels == {1: "Male", 2: "Female"}
        assert all(isinstance(vl.code, int) for vl in back.value_labels)
        assert back == v

    def test_resolved_labels_keep_their_code_types(self):
        r = ResolvedLabels(var_label="Sex", value_labels={1: "Male"})
        back = msgspec.json.decode(msgspec.json.encode(r), type=ResolvedLabels)
        assert back.labels == {1: "Male"}
        assert back == r

    def test_a_dict_is_still_accepted_when_constructing(self):
        assert VariableMeta(name="q", value_labels={1: "One"}).labels == {1: "One"}

    def test_a_whole_store_of_metadata_survives_a_round_trip(self):
        """The case that made this worth fixing.

        Nothing serialized a store when the defect went in, so it stayed
        latent. Projecting an instrument spec into one and saving it is exactly
        the workflow that would have hit it.
        """
        store = MetadataStore()
        store.set_var_labels({"sex": "Sex of respondent"})
        # 8 is a value like any other: it gets a label and prints as one.
        store.set_value_labels({"sex": {1: "Male", 2: "Female", 8: "Don't know"}})

        payload = {name: store.get(name) for name in store.variables}
        back = msgspec.json.decode(msgspec.json.encode(payload), type=dict[str, VariableMeta])
        assert back["sex"].labels == {1: "Male", 2: "Female", 8: "Don't know"}


class TestCloneNormalizes:
    """`clone` must normalize exactly like the constructor.

    It used to delegate to `msgspec.structs.replace`, which does not run
    `__post_init__` before msgspec 0.21 — and the floor was 0.19. So
    `with_value_labels({1: "Yes"})` stored the authoring dict verbatim on a
    resolved 0.20, and the next read of `.labels` raised
    `AttributeError: 'int' object has no attribute 'code'`.

    These assert the stored *shape*, not `.labels`. Now that the floor is
    0.21 the dependency alone would keep `replace` honest, so a `.labels`
    assertion cannot tell a normalizing `clone` from a lucky one — only the
    shape can.
    """

    def test_value_labels_are_stored_as_pairs(self):
        store = MetadataStore()
        store.set("q1", VariableMeta(name="q1", label="Satisfied?"))
        store.set_value_labels({"q1": {1: "Yes", 2: "No"}})
        m = store.get("q1")
        assert m.value_labels == (
            ValueLabel(code=1, label="Yes"),
            ValueLabel(code=2, label="No"),
        )
        assert m.labels == {1: "Yes", 2: "No"}

    def test_clone_stores_pairs(self):
        m = VariableMeta(name="q1")._clone(value_labels={1: "Yes"})
        assert m.value_labels == (ValueLabel(code=1, label="Yes"),)

    def test_clone_still_enforces_the_invariants(self):
        m = VariableMeta(name="q1")
        with pytest.raises(ValueError, match="both value_labels and scheme_ref"):
            m._clone(value_labels={1: "Yes"}, scheme_ref=SchemeRef(concept="yes_no"))

    def test_scheme_clone_stores_entries(self):
        scheme = CategoryScheme(concept="sex").clone(entries={1: "Male", 2: "Female"})
        assert scheme.labels == {1: "Male", 2: "Female"}
        assert all(isinstance(e, SchemeEntry) for e in scheme.entries)

    def test_labels_set_on_a_sample_read_back(self):
        """The tutorial cell that surfaced this, end to end."""
        s = Sample(pl.DataFrame({"q1": [1, 2, 1, 2]}))
        s.meta.set_var_labels({"q1": "Satisfaction with service"})
        s.meta.set_value_labels({"q1": {1: "Yes", 2: "No"}})
        assert s.meta.value_labels["q1"] == {1: "Yes", 2: "No"}


class TestSchemeRef:
    """Tests for SchemeRef class."""

    def test_create(self):
        """Create a scheme reference."""
        ref = SchemeRef(concept="agreement")
        assert ref.concept == "agreement"

    def test_a_ref_is_only_a_concept(self):
        """svy does not switch languages, so a reference needs no locale."""
        ref = SchemeRef(concept="agreement")
        assert not hasattr(ref, "locale")
        assert ref.concept == "agreement"

    def test_immutable(self):
        """SchemeRef should be immutable."""
        ref = SchemeRef(concept="test")
        with pytest.raises(AttributeError):
            ref.concept = "other"


class TestVariableMeta:
    """Tests for VariableMeta class."""

    def test_create_minimal(self):
        """Create with just a name."""
        meta = VariableMeta(name="q1")
        assert meta.name == "q1"
        assert meta.label is None
        assert meta.value_labels is None
        assert meta.scheme_ref is None
        assert meta.mtype == MeasurementType.STRING
        assert meta.source == MetadataSource.INFERRED

    def test_create_with_labels(self):
        """Create with direct value labels."""
        meta = VariableMeta(
            name="gender",
            label="What is your gender?",
            value_labels={1: "Male", 2: "Female", 3: "Other"},
            mtype=MeasurementType.NOMINAL,
        )
        assert meta.label == "What is your gender?"
        assert meta.labels[1] == "Male"
        assert meta.has_labels is True

    def test_create_with_scheme_ref(self):
        """Create with scheme reference."""
        meta = VariableMeta(
            name="q1",
            label="How satisfied are you?",
            scheme_ref=SchemeRef(concept="satisfaction"),
            mtype=MeasurementType.ORDINAL,
        )
        assert meta.scheme_ref.concept == "satisfaction"
        assert meta.has_labels is True

    def test_cannot_have_both_labels_and_scheme(self):
        """Can't specify both value_labels and scheme_ref."""
        with pytest.raises(ValueError, match="cannot specify both"):
            VariableMeta(
                name="q1",
                value_labels={1: "Yes", 0: "No"},
                scheme_ref=SchemeRef(concept="yes_no"),
            )

    def test_has_labels(self):
        """Test has_labels property."""
        m1 = VariableMeta(name="q1")
        assert m1.has_labels is False

        m2 = VariableMeta(name="q1", value_labels={1: "Yes"})
        assert m2.has_labels is True

        m3 = VariableMeta(name="q1", scheme_ref=SchemeRef(concept="yes_no"))
        assert m3.has_labels is True

    def test_is_categorical(self):
        """Test is_categorical property."""
        assert VariableMeta(name="q1", mtype=MeasurementType.NOMINAL).is_categorical
        assert VariableMeta(name="q1", mtype=MeasurementType.ORDINAL).is_categorical
        assert VariableMeta(name="q1", mtype=MeasurementType.BOOLEAN).is_categorical
        assert not VariableMeta(name="q1", mtype=MeasurementType.CONTINUOUS).is_categorical
        assert not VariableMeta(name="q1", mtype=MeasurementType.STRING).is_categorical

    def test_is_numeric(self):
        """Test is_numeric property."""
        assert VariableMeta(name="q1", mtype=MeasurementType.CONTINUOUS).is_numeric
        assert VariableMeta(name="q1", mtype=MeasurementType.DISCRETE).is_numeric
        assert not VariableMeta(name="q1", mtype=MeasurementType.NOMINAL).is_numeric

    def test_is_ordered(self):
        """Test is_ordered property."""
        assert VariableMeta(name="q1", mtype=MeasurementType.ORDINAL).is_ordered
        assert not VariableMeta(name="q1", mtype=MeasurementType.NOMINAL).is_ordered

    def test_setting_a_label_marks_the_record_as_the_users(self):
        store = MetadataStore()
        store.set("q1", VariableMeta(name="q1"))
        store.set_var_labels({"q1": "New label"})
        assert store.get("q1").label == "New label"
        assert store.get("q1").source == MetadataSource.USER

    def test_value_labels_replace_a_scheme(self):
        store = MetadataStore()
        store.set("q1", VariableMeta(name="q1", scheme_ref=SchemeRef(concept="test")))
        store.set_value_labels({"q1": {1: "Yes", 0: "No"}})
        assert store.get("q1").scheme_ref is None
        assert store.get("q1").labels == {1: "Yes", 0: "No"}

    def test_a_scheme_replaces_value_labels(self):
        store = MetadataStore()
        store.set("q1", VariableMeta(name="q1", value_labels={1: "Yes"}))
        store.set_scheme({"q1": "yes_no"})
        assert store.get("q1").value_labels is None
        assert store.get("q1").scheme_ref.concept == "yes_no"

    def test_ordered_categories_make_the_variable_ordinal(self):
        store = MetadataStore()
        store.set("q1", VariableMeta(name="q1", mtype=MeasurementType.NOMINAL))
        store.set_categories("q1", [1, 2, 3], ordered=True)
        assert store.get("q1").categories == (1, 2, 3)
        assert store.get("q1").mtype == MeasurementType.ORDINAL


class TestResolvedLabels:
    """Tests for ResolvedLabels class."""

    def test_create_empty(self):
        """Create empty resolved labels."""
        r = ResolvedLabels()
        assert r.var_label == ""
        assert r.labels == {}

    def test_create_with_labels(self):
        """Create with labels."""
        r = ResolvedLabels(
            var_label="How satisfied are you?",
            value_labels={1: "Very dissatisfied", 5: "Very satisfied"},
        )
        assert r.var_label == "How satisfied are you?"
        assert r.labels[1] == "Very dissatisfied"

    def test_display_with_label(self):
        """Display a value with a label."""
        r = ResolvedLabels(value_labels={1: "Yes", 0: "No"})
        assert r.display(1) == "Yes"
        assert r.display(0) == "No"

    def test_display_without_label(self):
        """Display a value without a label falls back to str."""
        r = ResolvedLabels(value_labels={1: "Yes"})
        assert r.display(2) == "2"
        assert r.display(999) == "999"

    def test_display_none(self):
        """Display None returns null_text."""
        r = ResolvedLabels(value_labels={1: "Yes"})
        assert r.display(None) == ""
        assert r.display(None, null_text="N/A") == "N/A"

    def test_display_nan(self):
        """Display NaN returns null_text."""
        r = ResolvedLabels(value_labels={1: "Yes"})
        assert r.display(float("nan")) == ""
        assert r.display(float("nan"), null_text="N/A") == "N/A"

    def test_has_var_label(self):
        """Test has_var_label property."""
        assert ResolvedLabels(var_label="Test").has_var_label is True
        assert ResolvedLabels(var_label="").has_var_label is False
        assert ResolvedLabels().has_var_label is False

    def test_has_value_labels(self):
        """Test has_value_labels property."""
        assert ResolvedLabels(value_labels={1: "Yes"}).has_value_labels is True
        assert ResolvedLabels(value_labels={}).has_value_labels is False
        assert ResolvedLabels().has_value_labels is False

    def test_display_series(self):
        """Apply labels to a Polars series."""
        r = ResolvedLabels(value_labels={1: "Yes", 0: "No"})
        s = pl.Series("test", [1, 0, 1, None, 0])
        result = r.display_series(s)

        assert result.to_list() == ["Yes", "No", "Yes", "", "No"]

    def test_display_series_unmapped(self):
        """Unmapped values become strings."""
        r = ResolvedLabels(value_labels={1: "Yes", 0: "No"})
        s = pl.Series("test", [1, 0, 2, 3])
        result = r.display_series(s)

        assert result.to_list() == ["Yes", "No", "2", "3"]


class TestMetadataStore:
    """Tests for MetadataStore class."""

    def test_create_empty(self):
        """Create empty store."""
        store = MetadataStore()
        assert len(store) == 0
        assert store.catalog is None

    def test_set_and_get(self):
        """Set and retrieve metadata."""
        store = MetadataStore()
        meta = VariableMeta(name="q1", label="Test question")
        store.set("q1", meta)

        assert store.get("q1") is not None
        assert store.get("q1").label == "Test question"
        assert "q1" in store

    def test_get_nonexistent(self):
        """Get nonexistent returns None."""
        store = MetadataStore()
        assert store.get("q1") is None

    @pytest.mark.parametrize(
        "name",
        ["require", "remove", "rename_variables", "infer_from_dataframe", "align_to_dataframe",
         "inspect", "coverage", "unlabeled", "orphaned", "set_var_label"],
    )  # fmt: skip
    def test_removed_names_guide(self, name):
        with pytest.raises(AttributeError) as e:
            getattr(MetadataStore(), name)
        assert e.value.code == Code.LABEL_API_REMOVED

    def test_set_label(self):
        """Set variable label convenience method."""
        store = MetadataStore()
        store.set_var_labels({"q1": "What is your age?"})

        assert store.get("q1") is not None
        assert store.get("q1").label == "What is your age?"
        assert store.get("q1").source == MetadataSource.USER

    def test_set_labels(self):
        """Set multiple labels."""
        store = MetadataStore()
        store.set_var_labels({"q1": "Question 1", "q2": "Question 2", "q3": "Question 3"})

        assert store.get("q1").label == "Question 1"
        assert store.get("q2").label == "Question 2"
        assert store.get("q3").label == "Question 3"

    def test_set_value_labels(self):
        """Set value labels convenience method."""
        store = MetadataStore()
        store.set_value_labels({"gender": {1: "Male", 2: "Female"}})

        assert store.get("gender").labels == {1: "Male", 2: "Female"}

    def test_set_scheme(self):
        """Set scheme reference."""
        store = MetadataStore()
        store.set_scheme({"q1": "agreement"})

        meta = store.get("q1")
        assert meta.scheme_ref is not None
        assert meta.scheme_ref.concept == "agreement"

    def test_set_type(self):
        """Set measurement type."""
        store = MetadataStore()
        store.set_type("q1", MeasurementType.ORDINAL)

        assert store.get("q1").mtype == MeasurementType.ORDINAL

    def test_set_categories(self):
        """Set categories."""
        store = MetadataStore()
        store.set_categories("q1", [1, 2, 3, 4, 5], ordered=True)

        meta = store.get("q1")
        assert meta.categories == (1, 2, 3, 4, 5)
        assert meta.mtype == MeasurementType.ORDINAL

    def test_resolve_labels_direct(self):
        """Resolve directly specified labels."""
        store = MetadataStore()
        store.set(
            "q1",
            VariableMeta(
                name="q1",
                label="Test",
                value_labels={1: "Yes", 0: "No"},
            ),
        )

        resolved = store._resolve("q1")
        assert resolved.var_label == "Test"
        assert resolved.labels == {1: "Yes", 0: "No"}

    def test_resolve_labels_empty(self):
        """Resolve returns empty for unknown variable."""
        store = MetadataStore()
        resolved = store._resolve("unknown")

        assert resolved.var_label == ""
        assert resolved.labels == {}

    def test_resolve_labels_cached(self):
        """Resolved labels are cached."""
        store = MetadataStore()
        store.set("q1", VariableMeta(name="q1", label="Test"))

        r1 = store._resolve("q1")
        r2 = store._resolve("q1")

        # Same object from cache
        assert r1 is r2

    def test_cache_invalidation_on_set(self):
        """Cache is invalidated when metadata changes."""
        store = MetadataStore()
        store.set("q1", VariableMeta(name="q1", label="Test 1"))

        r1 = store._resolve("q1")
        assert r1.var_label == "Test 1"

        store.set("q1", VariableMeta(name="q1", label="Test 2"))

        r2 = store._resolve("q1")
        assert r2.var_label == "Test 2"
        assert r1 is not r2

    def test_a_sample_infers_types_from_its_data(self):
        df = pl.DataFrame(
            {
                "age": [25, 30, 35],
                "name": ["Alice", "Bob", "Charlie"],
                "score": [1.5, 2.5, 3.5],
                "active": [True, False, True],
            }
        )
        meta = Sample(df).meta
        assert {"age", "name", "score", "active"} <= set(meta.variables)
        assert meta.get("age").mtype == MeasurementType.DISCRETE
        assert meta.get("name").mtype == MeasurementType.NOMINAL
        assert meta.get("score").mtype == MeasurementType.CONTINUOUS
        assert meta.get("active").mtype == MeasurementType.BOOLEAN

    def test_a_new_column_keeps_the_labels_already_set(self):
        s = Sample(pl.DataFrame({"age": [25, 30]}))
        s.meta.set_var_labels({"age": "What is your age?"})
        out = s.wrangling.mutate({"name": pl.lit("A")})
        assert out.meta.get("age").label == "What is your age?"
        assert "name" in out.meta

    def test_sample_meta_follows_the_data(self):
        s = Sample(pl.DataFrame({"a": [1, 2], "b": [1, 2], "c": [1, 2]}))
        s.meta.set_var_labels({"a": "Column A", "b": "Column B", "c": "Column C"})
        out = s.wrangling.remove_columns(["a", "c"]).wrangling.mutate({"d": pl.col("b")})
        assert "a" not in out.meta and "c" not in out.meta
        assert "d" in out.meta
        assert out.meta.get("b").label == "Column B"

    def test_setters_change_the_store_and_return_nothing(self):
        store = MetadataStore()
        assert store.set_var_labels({"q1": "Question 1", "q2": "Question 2"}) is None
        assert store.set_value_labels({"q1": {1: "Yes", 0: "No"}}) is None
        assert store.set_type("q2", MeasurementType.ORDINAL) is None
        assert len(store) == 2
        assert store.get("q2").mtype == MeasurementType.ORDINAL

    def test_variables_property(self):
        """Variables property returns list of names."""
        store = MetadataStore()
        store.set_var_labels({"a": "A"})
        store.set_var_labels({"b": "B"})
        store.set_var_labels({"c": "C"})

        vars = store.variables
        assert set(vars) == {"a", "b", "c"}

    def test_iteration(self):
        """Can iterate over variable names."""
        store = MetadataStore()
        store.set_var_labels({"a": "A"})
        store.set_var_labels({"b": "B"})

        names = list(store)
        assert set(names) == {"a", "b"}

    def test_summary_all(self):
        """Summary returns a DataFrame for all variables."""
        store = MetadataStore()
        store.set(
            "q1",
            VariableMeta(
                name="q1",
                label="Test question",
                value_labels={1: "Yes", 0: "No"},
                mtype=MeasurementType.NOMINAL,
                categories=(0, 1),
                source=MetadataSource.USER,
            ),
        )

        summary = store.summary()
        assert isinstance(summary, pl.DataFrame)
        assert len(summary) == 1

        row = summary.row(0, named=True)
        assert row == {
            "name": "q1",
            "label": "Test question",
            "mtype": "Categorical Nominal",
            "value_labels": "1=Yes; 0=No",
            "scheme": None,
            "categories": "0, 1",
            "unit": None,
            "notes": None,
            "source": "user",
        }

    def test_summary_specific_vars(self):
        """Summary can filter to specific variables."""
        store = MetadataStore()
        store.set_var_labels({"q1": "Question 1"})
        store.set_var_labels({"q2": "Question 2"})
        store.set_var_labels({"q3": "Question 3"})

        summary = store.summary(["q1", "q3"])
        assert len(summary) == 2
        names = summary["name"].to_list()
        assert "q1" in names
        assert "q3" in names
        assert "q2" not in names

    def test_summary_unknown_var(self):
        store = MetadataStore()
        store.set_var_labels({"q1": "Question 1"})
        with pytest.raises(LabelError) as e:
            store.summary(["q1", "unknown"])
        assert e.value.code == Code.MISSING_COLUMNS and e.value.got == ["unknown"]

    def test_summary_shows_every_field(self):
        """Inspect returns detailed metadata for a single variable."""
        store = MetadataStore()
        store.set(
            "q1",
            VariableMeta(
                name="q1",
                label="How satisfied are you?",
                value_labels={1: "Very dissatisfied", 5: "Very satisfied"},
                mtype=MeasurementType.ORDINAL,
                categories=(1, 2, 3, 4, 5),
                unit="scale",
                notes="5-point Likert scale",
                source=MetadataSource.QUESTIONNAIRE,
            ),
        )

        result = store.summary("q1")
        assert isinstance(result, pl.DataFrame)
        assert len(result) == 1

        row = result.row(0, named=True)
        assert row["name"] == "q1"
        assert row["label"] == "How satisfied are you?"
        assert "1=Very dissatisfied" in row["value_labels"]
        assert "5=Very satisfied" in row["value_labels"]
        assert row["categories"] == "1, 2, 3, 4, 5"
        assert row["unit"] == "scale"
        assert row["notes"] == "5-point Likert scale"
        assert row["source"] == "questionnaire"

    def test_summary_keeps_the_order_asked(self):
        """Inspect returns detailed metadata for multiple variables."""
        store = MetadataStore()
        store.set_var_labels({"q1": "Question 1"})
        store.set_var_labels({"q2": "Question 2"})
        store.set_var_labels({"q3": "Question 3"})

        result = store.summary(["q1", "q2"])
        assert len(result) == 2
        names = result["name"].to_list()
        assert names == ["q1", "q2"]

    def test_unlabelled_columns_are_a_summary_filter(self):
        s = Sample(pl.DataFrame({"q1": [1], "q2": [2], "q3": [3]}))
        s.meta.set_var_labels({"q1": "Question 1"})
        unlabelled = s.meta.summary().filter(pl.col("label").is_null())["name"].to_list()
        assert unlabelled == ["q2", "q3"]


class TestUpdate:
    """Merging one store into another, field by field.

    The property that matters is that a source can only add what it knows. A
    store built from an instrument spec has no concept of missing codes, so
    applying one must never clear them — that is the whole difference between
    `update` and a loop over `set`.
    """

    @staticmethod
    def _analyst() -> MetadataStore:
        """Data-side knowledge: labels already chosen."""
        store = MetadataStore()
        store.set_value_labels({"age": {98: "Don't know"}})
        store.set_var_labels({"sex": "Sex (recoded 2024)"})
        return store

    @staticmethod
    def _spec() -> MetadataStore:
        """Instrument-side knowledge: question wording and value labels."""
        store = MetadataStore()
        store.set_var_labels({"age": "How old are you?"})
        store.set_var_labels({"sex": "Sex?"})
        store.set_value_labels({"sex": {1: "Male", 2: "Female"}})
        return store

    def test_fills_a_field_this_store_lacks(self):
        store = self._analyst()
        store.update(self._spec())
        assert store.get("age").label == "How old are you?"

    def test_keeps_this_stores_value_by_default(self):
        store = self._analyst()
        store.update(self._spec())
        assert store.get("sex").label == "Sex (recoded 2024)"

    def test_overwrite_lets_the_other_store_win(self):
        store = self._analyst()
        store.update(self._spec(), overwrite=True)
        assert store.get("sex").label == "Sex?"

    @pytest.mark.parametrize("overwrite", [False, True])
    def test_a_field_the_other_store_does_not_model_survives(self, overwrite):
        # the regression that motivated this method: a spec knows nothing about
        # missing codes, so it must not be able to clear them in either mode
        store = self._analyst()
        store.update(self._spec(), overwrite=overwrite)
        assert store.get("age").labels == {98: "Don't know"}

    @pytest.mark.parametrize("overwrite", [False, True])
    def test_new_information_lands_in_both_modes(self, overwrite):
        # filling a gap is not a conflict, so it does not need overwrite=True
        store = self._analyst()
        store.update(self._spec(), overwrite=overwrite)
        assert store.get("sex").labels == {1: "Male", 2: "Female"}

    def test_a_variable_absent_here_is_added_whole(self):
        store = MetadataStore()
        store.update(self._spec())
        assert set(store.variables) == {"age", "sex"}
        assert store.get("sex").labels == {1: "Male", 2: "Female"}

    def test_the_other_store_is_not_modified(self):
        other = self._spec()
        self._analyst().update(other, overwrite=True)
        assert other.get("sex").label == "Sex?"
        assert other.get("age").value_labels is None

    def test_variables_only_in_this_store_are_untouched(self):
        store = self._analyst()
        store.set_var_labels({"weight": "Sampling weight"})
        store.update(self._spec())
        assert store.get("weight").label == "Sampling weight"

    def test_returns_self_for_chaining(self):
        store = self._analyst()
        assert store.update(self._spec()) is store

    def test_merging_an_empty_store_changes_nothing(self):
        store = self._analyst()
        store.update(MetadataStore())
        assert store.get("sex").label == "Sex (recoded 2024)"
        assert store.get("age").labels == {98: "Don't know"}

    def test_resolved_labels_see_the_merged_value(self):
        # the cache is keyed per variable, so a merge must invalidate it
        store = self._analyst()
        assert store._resolve("sex").labels == {}
        store.update(self._spec())
        assert store._resolve("sex").labels == {1: "Male", 2: "Female"}


class TestIntegration:
    """Integration tests combining multiple components."""

    def test_full_workflow(self):
        """Test a complete metadata workflow."""
        df = pl.DataFrame(
            {
                "gender": [1, 2, 1, 2, 1],
                "age": [25, 30, 35, 40, 45],
                "satisfaction": [3, 4, 5, 2, 4],
            }
        )
        store = Sample(df).meta

        # Add labels
        store.set_var_labels(
            {
                "gender": "What is your gender?",
                "age": "What is your age?",
                "satisfaction": "How satisfied are you?",
            }
        )

        # Add value labels
        store.set_value_labels({"gender": {1: "Male", 2: "Female"}})
        store.set_value_labels(
            {
                "satisfaction": {
                    1: "Very dissatisfied",
                    2: "Dissatisfied",
                    3: "Neutral",
                    4: "Satisfied",
                    5: "Very satisfied",
                }
            }
        )

        # Set measurement types
        store.set_type("satisfaction", MeasurementType.ORDINAL)
        store.set_categories("satisfaction", [1, 2, 3, 4, 5], ordered=True)

        # Resolve and use
        gender_labels = store._resolve("gender")
        assert gender_labels.display(1) == "Male"
        assert gender_labels.display(2) == "Female"

        sat_labels = store._resolve("satisfaction")
        assert sat_labels.display(5) == "Very satisfied"

        # Apply to data
        labeled_gender = gender_labels.display_series(df["gender"])
        assert labeled_gender.to_list() == ["Male", "Female", "Male", "Female", "Male"]

    def test_review_workflow(self):
        """Labels set on a sample, reviewed through one summary."""
        s = Sample(pl.DataFrame({"q1": [1, 2, 3], "q2": [4, 5, 1], "new_col": [1, 2, 3]}))
        s.meta.set_var_labels({"q1": "How satisfied are you?", "q2": "Would you recommend us?"})
        s.meta.set_value_labels({"q1": {1: "Very dissatisfied", 5: "Very satisfied", -99: "DK"}})
        with pytest.raises(LabelError):
            s.meta.set_var_labels({"old_q": "Old question (removed from survey)"})

        summary = s.meta.summary()
        assert summary.filter(pl.col("label").is_null())["name"].to_list() == ["new_col"]
        details = s.meta.summary(["q1", "q2"])
        assert details.filter(pl.col("name") == "q1")["label"][0] == "How satisfied are you?"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
