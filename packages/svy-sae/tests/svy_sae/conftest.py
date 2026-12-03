import os

from pathlib import Path

import polars as pl
import pytest


DATA_DIR = Path(__file__).parent / "data"
# Seconds a default-tier test may take (setup and call each); unset means no limit.
_BUDGET = float(os.environ.get("SVY_SAE_TEST_BUDGET", "inf"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if (
        report.when in ("setup", "call")
        and report.passed
        and report.duration > _BUDGET
        and item.get_closest_marker("slow") is None
    ):
        report.outcome = "failed"
        report.longrepr = (
            f"{report.when} took {report.duration:.1f} s, over the {_BUDGET:g} s budget "
            "of the default tier: shrink the test or mark it slow"
        )


@pytest.fixture(scope="session")
def sae_data_paths():
    files = sorted(DATA_DIR.glob("sae_sample_*.csv"))
    if not files:
        raise FileNotFoundError("Run 'python tests/svy_sae/datasets/generate_sae_data.py' first!")

    sample_path = files[-1]
    census_path = sample_path.parent / sample_path.name.replace("sample", "census")
    return sample_path, census_path


@pytest.fixture
def sample_df(sae_data_paths):
    return pl.read_csv(sae_data_paths[0])


@pytest.fixture
def census_df(sae_data_paths):
    return pl.read_csv(sae_data_paths[1])


@pytest.fixture(autouse=True, scope="module")
def _release_compiled_kernels():
    # Compiled programs pile up across a session (7 GB, past CI's limit); the disk cache keeps recompiling cheap.
    yield
    import jax

    jax.clear_caches()
