import re

from importlib import metadata, resources
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy
import svy_sae

from svy import skills


SKILL = Path(str(resources.files("svy_sae._skills"))) / "svy-sae"
SKILL_FILES = sorted(SKILL.glob("*.md"), key=lambda p: p.name)
_FENCE = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
N_AREAS, N_SAMPLED = 30, 26


def test_entry_point_registers_the_skill():
    entry_points = metadata.entry_points(group=skills.ENTRY_POINT_GROUP)
    assert [ep.value for ep in entry_points if ep.name == "svy-sae"] == ["svy_sae._skills"]


def test_svy_skills_installs_it_next_to_svy(tmp_path):
    changes = {c.name: c.action for c in skills.install(tmp_path, copy=True)}

    assert changes["svy"] == changes["svy-sae"] == "copied"
    installed = tmp_path / ".claude" / "skills" / "svy-sae"
    assert {p.name for p in installed.glob("*.md")} == {p.name for p in SKILL_FILES}


def test_skill_md_frontmatter_has_name_and_description():
    front = (SKILL / "SKILL.md").read_text().split("---")[1]
    assert re.search(r"^name: svy-sae$", front, re.M)
    description = re.search(r"^description: (.+)$", front, re.M)
    assert description and len(description.group(1)) <= 1024


@pytest.mark.parametrize("md", SKILL_FILES, ids=lambda p: p.name)
def test_links_resolve(md):
    for target in re.findall(r"\]\(([^)#:]+\.md)\)", md.read_text()):
        assert (SKILL / target).is_file(), f"{md.name} links to missing {target}"


def test_every_topic_file_is_linked_from_skill_md():
    linked = set(re.findall(r"\]\(([^)#:]+\.md)\)", (SKILL / "SKILL.md").read_text()))
    assert linked == {p.name for p in SKILL_FILES} - {"SKILL.md"}


# Returned to the user, never constructed or called by them.
_RESULT_PARTS = {
    "Prox",
    "SAEStats",
    "SAEPred",
    "AreaMatch",
    "BenchmarkReport",
    "FixedEffect",
    "VarianceComponent",
    "Candidate",
    "Stepwise",
}


def test_every_public_name_is_in_the_skill():
    text = "\n".join(p.read_text() for p in SKILL_FILES)
    names = set(svy_sae.__all__) - _RESULT_PARTS
    assert not sorted(n for n in names if not re.search(rf"\b{n}\b", text))


@pytest.mark.parametrize(
    "cls, filename", [(svy_sae.AreaLevel, "area.md"), (svy_sae.UnitLevel, "unit.md")]
)
def test_every_estimator_method_is_in_its_file(cls, filename):
    methods = {n for n in vars(cls) if not n.startswith("_") and callable(getattr(cls, n))}
    text = (SKILL / filename).read_text()
    assert methods
    assert not sorted(m for m in methods if not re.search(rf"\b{m}\b", text))


# Stand in for the user's files the skill describes; deliberately not svy datasets.
def _census(rng) -> pl.DataFrame:
    n_hh = rng.integers(150, 400, N_AREAS)
    d = np.repeat(np.arange(N_AREAS), n_hh)
    urban = (rng.random(d.size) < rng.uniform(0.1, 0.9, N_AREAS)[d]).astype(int)
    hhsize = 1 + rng.poisson(3.5, d.size)
    educ = np.clip(np.round(rng.normal(rng.uniform(4, 11, N_AREAS)[d], 3)), 0, 18).astype(int)
    effect = rng.normal(0, 0.15, N_AREAS)[d] + rng.normal(0, 0.5, d.size)
    return pl.DataFrame(
        {
            "hh_id": np.arange(d.size) + 1,
            "district": [f"D{k + 1:02d}" for k in d],
            "region": np.array(["North", "South", "East"])[d % 3],
            "urban": urban,
            "hhsize": hhsize,
            "educ": educ,
            "income": np.exp(6 + 0.3 * urban - 0.06 * hhsize + 0.07 * educ + effect),
        }
    ).with_columns(
        cluster=pl.format("{}-{}", "district", pl.int_range(pl.len()).over("district") // 25)
    )


def _survey(rng, census: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for name in census["district"].unique(maintain_order=True)[:N_SAMPLED]:
        households = census.filter(pl.col("district") == name)
        clusters = households["cluster"].unique(maintain_order=True).to_numpy()
        n_clusters = int(rng.integers(3, 6))
        for cluster in rng.choice(clusters, n_clusters, replace=False):
            listed = households.filter(pl.col("cluster") == cluster)
            taken = listed[np.sort(rng.permutation(listed.height)[:8])]
            weight = clusters.size / n_clusters * listed.height / taken.height
            parts.append(taken.with_columns(weight=pl.lit(weight)))
    return pl.concat(parts).with_columns(
        stratum="district", poor=(pl.col("income") < 400).cast(pl.Int64)
    )


@pytest.fixture
def example_data(tmp_path, monkeypatch):
    rng = np.random.default_rng(2026)
    census = _census(rng)
    survey = _survey(rng, census)
    districts = census.group_by("district", maintain_order=True).agg(
        pl.col("region").first(), pl.len().alias("n_hh"), pl.col("urban", "hhsize", "educ").mean()
    )
    sample = svy.Sample(survey, svy.Design(stratum="stratum", psu="cluster", wgt="weight"))
    direct = (
        sample.estimation.mean("income", by="district")
        .to_polars()
        .with_columns(var_direct=pl.col("se") ** 2)
    )
    areas = direct.join(districts, on="district", maintain_order="left").with_columns(
        lon=pl.Series(rng.uniform(0, 3, N_SAMPLED)), lat=pl.Series(rng.uniform(0, 3, N_SAMPLED))
    )
    panel = pl.concat(
        areas.with_columns(
            year=pl.lit(year), est=pl.col("est") + pl.Series(rng.normal(0, 30, N_SAMPLED))
        )
        for year in range(2020, 2024)
    )
    survey.write_csv(tmp_path / "survey.csv")
    districts.write_csv(tmp_path / "districts.csv")
    monkeypatch.chdir(tmp_path)
    return {
        "survey": survey,
        "census": census.drop("income", "cluster"),
        "districts": districts,
        "direct": direct,
        "areas": areas,
        "panel": panel,
    }


@pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")
@pytest.mark.parametrize("md", SKILL_FILES, ids=lambda p: p.name)
def test_skill_code_blocks_run(md, example_data, capsys):
    import matplotlib

    matplotlib.use("Agg")
    blocks = _FENCE.findall(md.read_text())
    assert blocks
    namespace = dict(example_data)
    for i, block in enumerate(blocks):
        try:
            exec(compile(block, f"{md.name}[block {i}]", "exec"), namespace)
        except Exception as err:
            pytest.fail(f"{md.name} block {i} failed: {type(err).__name__}: {err}\n{block}")
