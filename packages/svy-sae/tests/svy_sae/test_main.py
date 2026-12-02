import subprocess
import sys

import pytest

import svy_sae


@pytest.mark.parametrize("args", [[], ["--version"]])
def test_command_prints_the_version(args):
    out = subprocess.run(
        [sys.executable, "-m", "svy_sae", *args], capture_output=True, text=True, check=True
    ).stdout
    assert out == f"svy-sae version {svy_sae.__version__}\n"
