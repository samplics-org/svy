from pathlib import Path

import polars as pl
import pytest


DATA_DIR = Path(__file__).parent / "data"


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
