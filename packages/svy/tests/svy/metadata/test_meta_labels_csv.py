"""sample.meta.write and sample.meta.read keep the labels in a CSV file."""

import warnings

import polars as pl
import pytest

import svy

from svy.errors import Code, LabelError
from svy.errors._io import IoError, IoWarning
from svy.metadata import LabellingCatalog, MetadataStore


BOM = b"\xef\xbb\xbf"


@pytest.fixture
def s() -> svy.Sample:
    return svy.Sample(
        pl.DataFrame(
            {
                "happy": [1.0, 2.0, 1.0, 3.0],
                "very_happy": [True, False, True, False],
                "region": ["01", "1", "N", "01"],
                "kids": [0, 1, 2, 3],
            }
        )
    )


@pytest.fixture
def path(tmp_path):
    return tmp_path / "labels.csv"


def _read(sample, path, *rows, header="variable,code,label"):
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    sample.meta.read(path)
    return sample.meta


def _types(labels):
    return [type(code) for code in labels]


class TestWrite:
    def test_one_row_per_label_in_the_order_of_the_data(self, s, path):
        s.meta.set_value_labels(
            {"very_happy": {True: "Yes", False: "No"}, "happy": {2: "pretty happy", 1.0: "very"}}
        )
        s.meta.set_var_labels({"kids": "Children", "happy": "General happiness"})

        assert s.meta.write(path) is None

        assert path.read_bytes() == BOM + (
            b"variable,code,label\n"
            b"happy,,General happiness\n"
            b"happy,2,pretty happy\n"
            b"happy,1,very\n"
            b"very_happy,True,Yes\n"
            b"very_happy,False,No\n"
            b"kids,,Children\n"
        )

    def test_scheme_labels_are_written_out(self, path):
        catalog = LabellingCatalog().add_scheme(concept="yes_no", mapping={1: "Yes", 0: "No"})
        s = svy.Sample(pl.DataFrame({"q1": [1, 0]}), catalog=catalog)
        s.meta.set_scheme({"q1": "yes_no"})

        s.meta.write(path)

        assert path.read_bytes() == BOM + b"variable,code,label\nq1,1,Yes\nq1,0,No\n"

    def test_no_labels_give_the_header_alone(self, s, path):
        s.meta.write(path)
        assert path.read_bytes() == BOM + b"variable,code,label\n"

    def test_empty_labels_are_left_out(self, s, path):
        s.meta.set_var_labels({"happy": "", "kids": "  "})
        s.meta.set_value_labels({"kids": {0: "", 1: "One"}})

        s.meta.write(path)

        assert path.read_bytes() == BOM + b"variable,code,label\nkids,1,One\n"

    @pytest.mark.parametrize("code", [None, "", " "])
    def test_labels_of_empty_codes_are_left_out_with_a_warning(self, s, path, code):
        s.meta.set_value_labels({"region": {code: "Missing", "N": "North"}, "kids": {1: "One"}})

        with pytest.warns(IoWarning, match="region") as rec:
            s.meta.write(path)

        (w,) = [r.message for r in rec]
        assert w.code == Code.IO_LABELS_NOT_WRITTEN and "kids" not in w.detail
        assert path.read_bytes() == BOM + b"variable,code,label\nregion,N,North\nkids,1,One\n"


class TestRoundTrip:
    @pytest.mark.parametrize(
        "var_labels, value_labels",
        [
            pytest.param({}, {}, id="no labels"),
            pytest.param({"kids": "Children"}, {}, id="a variable label only"),
            pytest.param({}, {"kids": {0: "None", 1: "One"}}, id="value labels only"),
            pytest.param(
                {"happy": "General happiness", "region": "Region"},
                {
                    "happy": {1: "very happy", 2.5: "in between", -9: "refused"},
                    "very_happy": {True: "Yes", False: "No"},
                    "region": {"01": "North", "1": "South", "TRUE": "Text", "1.0": "West"},
                },
                id="every kind of code",
            ),
        ],
    )
    def test_gives_the_same_labels(self, s, path, var_labels, value_labels):
        s.meta.set_var_labels(var_labels)
        s.meta.set_value_labels(value_labels)
        s.meta.write(path)
        fresh = svy.Sample(s.data)

        fresh.meta.read(path)

        assert fresh.meta.var_labels == var_labels
        assert fresh.meta.value_labels == value_labels

    @pytest.mark.parametrize(
        "label",
        [
            "Yes, always",
            'Says "yes"',
            '"',
            "First line\nsecond line",
            "First line\r\nsecond line",
            "First line\rsecond line",
            "Très élevé, 是",
            "one; two",
            "  spaces around  ",
            "# not a comment",
            "x" * 100_000,
        ],
        ids=[
            "comma", "quotes", "one quote", "line break", "Windows line break", "old Mac line break",
            "accents", "semicolon", "spaces", "hash", "very long",
        ],
    )  # fmt: skip
    def test_keeps_the_label_as_written(self, s, path, label):
        s.meta.set_var_labels({"happy": label})
        s.meta.set_value_labels({"happy": {1: label}})
        s.meta.write(path)
        fresh = svy.Sample(s.data)

        fresh.meta.read(path)

        assert fresh.meta.var_labels["happy"] == label
        assert fresh.meta.value_labels["happy"] == {1: label}

    def test_scheme_labels_become_the_variables_own(self, path):
        catalog = LabellingCatalog().add_scheme(concept="yes_no", mapping={1: "Yes", 0: "No"})
        s = svy.Sample(pl.DataFrame({"q1": [1, 0]}), catalog=catalog)
        s.meta.set_scheme({"q1": "yes_no"})
        s.meta.write(path)

        s.meta.read(path)

        assert s.meta.value_labels["q1"] == {1: "Yes", 0: "No"}
        assert s.meta.get("q1").scheme_ref is None

    def test_codes_stored_as_text_become_the_numbers_of_the_column(self, s, path):
        s.meta.set_value_labels({"happy": {"1": "very happy", "2": "pretty happy"}})
        s.meta.write(path)

        s.meta.read(path)

        labels = s.meta.value_labels["happy"]
        assert labels == {1: "very happy", 2: "pretty happy"}
        assert _types(labels) == [int, int]

    def test_a_standalone_store_keeps_codes_as_text(self, path):
        store = MetadataStore()
        store.set_var_labels({"q1": "Question 1"})
        store.set_value_labels({"q1": {"01": "North", "1": "South"}})
        store.write(path)
        fresh = MetadataStore()

        fresh.read(path)

        assert fresh.var_labels == {"q1": "Question 1"}
        assert fresh.value_labels == {"q1": {"01": "North", "1": "South"}}


class TestHandEdited:
    def test_file_saved_by_excel(self, s, path):
        path.write_bytes(
            BOM + b"variable,code,label\r\n"
            b"happy,,G\xc3\xa9n\xc3\xa9ral\r\n"
            b'happy,1.0,"very, ""very"" happy"\r\n'
            b"very_happy,TRUE,Yes\r\n"
            b"very_happy,FALSE,No\r\n"
            b",,\r\n"
        )

        assert s.meta.read(path) is None

        assert s.meta.var_labels == {"happy": "Général"}
        assert s.meta.value_labels == {
            "happy": {1: 'very, "very" happy'},
            "very_happy": {True: "Yes", False: "No"},
        }
        assert _types(s.meta.value_labels["very_happy"]) == [bool, bool]

    def test_semicolon_separator(self, s, path):
        meta = _read(s, path, "kids;0;None, yet", header="variable;code;label")
        assert meta.value_labels == {"kids": {0: "None, yet"}}

    def test_columns_in_another_order_with_one_more(self, s, path):
        meta = _read(s, path, "None,to check,kids,0", header="label,notes,variable,code")
        assert meta.value_labels == {"kids": {0: "None"}}

    @pytest.mark.parametrize(
        "var, written, code",
        [
            ("happy", "1", 1),
            ("happy", "1.0", 1),
            ("happy", "01", 1),
            ("happy", " 1 ", 1),
            ("happy", "1E+05", 100000),
            ("happy", "-2.5", -2.5),
            ("happy", ".a", ".a"),
            ("happy", "nan", "nan"),
            ("kids", "9007199254740993", 9007199254740993),
            ("very_happy", "true", True),
            ("region", "01", "01"),
            ("region", "1.0", "1.0"),
            ("region", "TRUE", "TRUE"),
        ],
    )
    def test_a_code_takes_the_type_of_its_column(self, s, path, var, written, code):
        meta = _read(s, path, f"{var},{written},Label")
        (got,) = meta.value_labels[var]
        assert got == code and type(got) is type(code)

    @pytest.mark.parametrize("dtype", [pl.Categorical, pl.Enum(["01", "1"])])
    def test_leading_zeros_stay_in_categorical_columns(self, path, dtype):
        s = svy.Sample(pl.DataFrame({"x": pl.Series(["01", "1"], dtype=dtype)}))
        meta = _read(s, path, "x,01,North", "x,1,South")
        assert meta.value_labels["x"] == {"01": "North", "1": "South"}


class TestExistingLabels:
    @pytest.mark.parametrize(
        "names, says",
        [
            (["hapy"], "Skipped 1 variable the data lacks: hapy."),
            (["b", "hapy", "a"], "Skipped 3 variables the data lacks: b, hapy, a."),
            (list("fedcb"), "Skipped 5 variables the data lacks: f, e, d, c, b."),
            (
                list("gfedcba"),
                "Skipped 7 variables the data lacks: g, f, e, d, c, ... (+2 more).",
            ),
        ],
        ids=["one", "several", "five", "many"],
    )
    def test_variables_the_data_lacks_are_skipped_with_one_warning(self, s, path, names, says):
        rows = [row for name in names for row in (f"{name},,Nothing", f"{name},1,One")]

        with pytest.warns(IoWarning) as rec:
            meta = _read(s, path, *rows, "kids,,Children", "kids,1,One")

        (w,) = [r.message for r in rec]
        assert w.code == Code.IO_METADATA_NOT_READ and w.where == "meta.read"
        assert w.detail == says
        assert meta.variables == ["happy", "very_happy", "region", "kids"]
        assert meta.var_labels == {"kids": "Children"}
        assert meta.value_labels == {"kids": {1: "One"}}

    def test_no_warning_when_the_data_has_every_variable(self, s, path):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            _read(s, path, "kids,,Children", "happy,1,very")
        assert rec == []

    def test_labels_the_file_lacks_are_kept(self, s, path):
        s.meta.set_var_labels({"happy": "Happiness", "kids": "Children"})
        s.meta.set_value_labels({"happy": {1: "very"}, "kids": {0: "None"}})

        meta = _read(s, path, "happy,,General happiness", "kids,1,One")

        assert meta.var_labels == {"happy": "General happiness", "kids": "Children"}
        assert meta.value_labels == {"happy": {1: "very"}, "kids": {1: "One"}}

    def test_types_are_kept(self, s, path):
        nominal = svy.enums.MeasurementType.NOMINAL
        s.meta.set_type("kids", nominal)
        assert _read(s, path, "kids,0,None").get("kids").mtype == nominal

    def test_a_file_without_labels_changes_nothing(self, s, path):
        s.meta.set_var_labels({"kids": "Children"})
        assert _read(s, path).var_labels == {"kids": "Children"}


class TestResults:
    @pytest.mark.parametrize(
        "rows, var, labels",
        [
            (
                ["happy,1,Very", "happy,2,Pretty", "happy,3,Not"],
                "happy",
                ["Very", "Pretty", "Not"],
            ),
            (["very_happy,TRUE,Yes", "very_happy,FALSE,No"], "very_happy", ["No", "Yes"]),
            (["region,01,North", "region,1,South"], "region", ["North", "South", "N"]),
        ],
        ids=["float", "boolean", "text"],
    )
    def test_labels_reach_the_results(self, s, path, rows, var, labels):
        _read(s, path, *rows)
        result = s.estimation.prop(var)
        assert result.to_polars(use_labels=True)[f"{var}_label"].to_list() == labels
        assert all(label in str(result) for label in labels)


class TestContentErrors:
    @pytest.mark.parametrize(
        "header, missing",
        [
            ("variable,code", ["label"]),
            ("Variable,code,label", ["variable"]),
            ("var\tcode\tlabel", ["variable", "code", "label"]),
        ],
    )
    def test_a_missing_column(self, s, path, header, missing):
        with pytest.raises(LabelError, match="variable, code, label") as e:
            _read(s, path, "kids,0,None", header=header)
        assert isinstance(e.value, KeyError)
        assert e.value.code == Code.MISSING_COLUMNS and e.value.got == missing

    def test_an_empty_file(self, s, path):
        path.write_bytes(b"")
        with pytest.raises(LabelError) as e:
            s.meta.read(path)
        assert e.value.code == Code.MISSING_COLUMNS
        assert e.value.got == ["variable", "code", "label"]

    @pytest.mark.parametrize(
        "rows, code, says",
        [
            (["kids,0,"], Code.INVALID_VALUE, "'kids', code '0': the label is empty"),
            (["kids,0,  "], Code.INVALID_VALUE, "'kids', code '0': the label is empty"),
            (["kids,0"], Code.INVALID_VALUE, "'kids', code '0': the label is empty"),
            (["kids,,"], Code.INVALID_VALUE, "'kids', variable label: the label is empty"),
            ([",1,One"], Code.INVALID_VALUE, "code '1' and label 'One' names no variable"),
            (["kids,0,None, yet"], Code.INVALID_VALUE, "'kids', code '0': the row has more cells"),
            (
                ["kids,1,One", "kids,1,Uno"],
                Code.LABEL_DUPLICATE_CODE,
                "'kids', code '1': the file has it twice, as 'One' and 'Uno'",
            ),
            (
                ["happy,1,One", "happy,1.0,One"],
                Code.LABEL_DUPLICATE_CODE,
                "'happy', code '1.0': the file has it twice",
            ),
            (
                ["very_happy,True,Yes", "very_happy,TRUE,Oui"],
                Code.LABEL_DUPLICATE_CODE,
                "'very_happy', code 'TRUE': the file has it twice",
            ),
            (
                ["kids,,Children", "kids,,Kids"],
                Code.LABEL_DUPLICATE_CODE,
                "'kids', variable label: the file has it twice",
            ),
            (["nope,1,"], Code.INVALID_VALUE, "'nope', code '1': the label is empty"),
        ],
    )
    def test_a_wrong_row_is_named_and_nothing_is_set(self, s, path, rows, code, says):
        with pytest.raises(LabelError) as e:
            _read(s, path, "region,,Region", *rows)
        assert isinstance(e.value, ValueError) and e.value.code == code
        assert says in e.value.detail
        assert s.meta.var_labels == {} and s.meta.value_labels == {}


class TestFileErrors:
    def test_a_file_that_is_not_there(self, s, path):
        with pytest.raises(FileNotFoundError, match=r"labels\.csv") as e:
            s.meta.read(path)
        assert isinstance(e.value, IoError) and e.value.where == "meta.read"

    def test_a_folder_that_is_not_there(self, s, tmp_path):
        with pytest.raises(FileNotFoundError, match=r"labels\.csv") as e:
            s.meta.write(tmp_path / "nope" / "labels.csv")
        assert isinstance(e.value, IoError) and e.value.where == "meta.write"

    def test_text_that_is_not_utf8(self, s, path):
        path.write_bytes("variable,code,label\nkids,,Âge\n".encode("cp1252"))
        with pytest.raises(IoError, match="not UTF-8") as e:
            s.meta.read(path)
        assert "CSV UTF-8" in e.value.hint

    def test_a_quote_that_is_not_closed(self, s, path):
        with pytest.raises(IoError, match="double quotes"):
            _read(s, path, 'kids,0,"None', "kids,1,One")

    @pytest.mark.parametrize("method", ["read", "write"])
    @pytest.mark.parametrize("name", ["labels.xlsx", "labels.json", "labels"])
    def test_a_name_that_is_not_csv(self, s, tmp_path, method, name):
        with pytest.raises(IoError, match=r"\.csv") as e:
            getattr(s.meta, method)(tmp_path / name)
        assert e.value.code == Code.INVALID_VALUE
        assert not (tmp_path / name).exists()

    @pytest.mark.parametrize("method", ["read", "write"])
    def test_a_path_that_is_not_text(self, s, method):
        with pytest.raises(IoError, match="pathlib.Path") as e:
            getattr(s.meta, method)({"kids": "Children"})
        assert e.value.code == Code.INVALID_TYPE

    def test_path_as_text_with_an_upper_case_extension(self, s, tmp_path):
        s.meta.set_var_labels({"kids": "Children"})
        path = str(tmp_path / "LABELS.CSV")
        s.meta.write(path)
        fresh = svy.Sample(s.data)
        fresh.meta.read(path)
        assert fresh.meta.var_labels == {"kids": "Children"}
