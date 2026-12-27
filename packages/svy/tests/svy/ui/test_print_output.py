"""Printed results carry colour only on a terminal, and never lose digits to a narrow width."""

import io
import re
import sys

from collections import Counter

import polars as pl
import pytest
import rich.console

import svy


ANSI = re.compile(r"\x1b\[[0-9;]*m")
BIG = 123_456_789_012.3456


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for var in ("FORCE_COLOR", "NO_COLOR", "TTY_COMPATIBLE", "TTY_INTERACTIVE", "TERM"):
        monkeypatch.delenv(var, raising=False)
    yield
    svy.set_print_options(width=None, decimals=None, use_labels=None)


@pytest.fixture
def sample():
    n = 12
    df = pl.DataFrame(
        {
            "y": [BIG + 1_000_003.25 * i for i in range(n)],
            "x": [float(i % 5) for i in range(n)],
            "b": [i % 2 for i in range(n)],
            "g": ["a" if i < n // 2 else "b" for i in range(n)],
            "w": [1.0 + (i % 3) for i in range(n)],
        }
    )
    return svy.Sample(df, svy.Design(wgt="w"))


RESULTS = {
    "sample": lambda s: s,
    "design": lambda s: s.design,
    "mean": lambda s: s.estimation.mean("y"),
    "total by": lambda s: s.estimation.total("y", by="g"),
    "list": lambda s: s.estimation.mean(["y", "x"]),
    "contrast": lambda s: s.estimation.mean("y", by="g").contrast({"a": 1, "b": -1}),
    "table": lambda s: s.categorical.tabulate("g", "b"),
    "ttest": lambda s: s.categorical.ttest("y", group="b"),
    "ranktest": lambda s: s.categorical.ranktest("y", group="b"),
    "glm": lambda s: s.glm.continuous("y", x=["x"]),
    "margins": lambda s: s.glm.continuous("y", x=["x"]).margins(variables="x"),
}


@pytest.mark.parametrize("make", RESULTS.values(), ids=RESULTS.keys())
def test_no_colour_codes_when_stdout_is_not_a_terminal(sample, make, monkeypatch):
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert not ANSI.search(str(make(sample)))


@pytest.mark.parametrize("make", RESULTS.values(), ids=RESULTS.keys())
def test_colour_codes_on_a_terminal(sample, make, monkeypatch):
    monkeypatch.setattr(sys, "stdout", _Terminal())
    assert ANSI.search(str(make(sample)))


def test_force_color_colours_a_pipe(sample, monkeypatch):
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert ANSI.search(str(sample.estimation.mean("y")))


def test_no_colour_codes_from_describe_in_a_pipe(sample, monkeypatch):
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert not ANSI.search(str(sample.describe()))


def test_a_number_wider_than_its_column_keeps_every_digit(sample):
    # Constant y: the mean is BIG exactly, its standard error 0.
    const = sample.update_data(sample.data.with_columns(y=pl.lit(BIG)))
    svy.set_print_options(width=48)
    lines = ANSI.sub("", str(const.estimation.mean("y"))).splitlines()
    header = next(i for i, line in enumerate(lines) if " est " in line)
    end = lines[header].index(" est ") + len(" est")
    body = []
    for line in lines[header + 2 :]:
        if not line.strip("│ "):
            break
        body.append(line[:end].strip("│ "))
    assert len(body) > 1  # the column is too narrow, so the number folds
    assert "".join(body) == "123,456,789,012.3456"


NUMERIC = {k: RESULTS[k] for k in ("mean", "total by", "list", "contrast", "glm", "margins")}


@pytest.mark.parametrize("make", NUMERIC.values(), ids=NUMERIC.keys())
@pytest.mark.parametrize("width", [50, 70])
def test_narrowing_the_width_never_drops_a_digit(sample, make, width):
    result = make(sample)
    svy.set_print_options(width=200)
    wide = Counter(c for c in ANSI.sub("", str(result)) if c.isdigit())
    svy.set_print_options(width=width)
    narrow = ANSI.sub("", str(result))
    assert Counter(c for c in narrow if c.isdigit()) == wide


@pytest.mark.parametrize(
    "make", [*RESULTS.values(), lambda s: s.describe()], ids=[*RESULTS.keys(), "describe"]
)
def test_borders_do_not_depend_on_a_windows_console(sample, make, monkeypatch):
    """rich takes a Windows stdout that is no console (a pipe, CI) as legacy and swaps borders."""
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    result = make(sample)
    expected = str(result)
    monkeypatch.setattr(rich.console, "detect_legacy_windows", lambda: True)
    assert str(result) == expected


@pytest.mark.parametrize(
    "make", [*RESULTS.values(), lambda s: s.describe()], ids=[*RESULTS.keys(), "describe"]
)
def test_str_returns_the_same_text_in_a_notebook(sample, make, monkeypatch):
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    result = make(sample)
    expected = str(result)
    monkeypatch.setattr(rich.console, "_is_jupyter", lambda: True)
    assert ANSI.sub("", str(result)) == expected


def test_print_writes_one_text_output_in_a_notebook_kernel():
    manager = pytest.importorskip("jupyter_client.manager")
    pytest.importorskip("ipykernel")
    outputs = []
    km, kc = manager.start_new_kernel(kernel_name="python3", startup_timeout=60)
    try:
        kc.execute_interactive(
            "import polars as pl, svy\n"
            "print(svy.Sample(pl.DataFrame({'y': [1.0, 2.0, 3.0]})).estimation.mean('y'))",
            timeout=60,
            output_hook=lambda msg: outputs.append((msg["msg_type"], msg["content"])),
        )
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)
    assert {kind for kind, _ in outputs} - {"status", "execute_input"} == {"stream"}
    text = ANSI.sub("", "".join(c["text"] for kind, c in outputs if kind == "stream"))
    assert "Estimate: MEAN" in text
    assert "2.0000" in text
