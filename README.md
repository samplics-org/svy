# svy

**Design, analyze, and report complex surveys in Python.**

[![PyPI](https://img.shields.io/pypi/v/svy?color=blue)](https://pypi.org/project/svy/)
[![Python](https://img.shields.io/pypi/pyversions/svy)](https://pypi.org/project/svy/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-svylab.com-0b7285)](https://svylab.com/docs/svy)
[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)
[![SPEC 7 — Seeding pseudo-random number generation](https://img.shields.io/badge/SPEC-7-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0007/)

svy is a design-based, production-oriented library covering the full survey workflow: sample size, selection, weighting, estimation, testing, and modeling. It is [validated against R's `survey` package](https://svylab.com/learn/notes/posts/svy-vs-r-comparison/) to six significant digits and powered by a Rust engine.

🌐 [svylab.com](https://svylab.com) · 📘 [Documentation](https://svylab.com/docs/svy) · 🚀 [Quick Tour](https://svylab.com/docs/svy/tutorials/sample_quicktour.html)

---

## Why svy?

- **One object, whole workflow.** A `Sample` binds your data to its sampling design once; `.wrangling`, `.weighting`, `.estimation`, `.categorical`, and `.glm` all hang off it, and the design metadata travels through every step.
- **Correct by construction.** `Sample` is immutable: every transformation returns a new object, and subpopulation analysis (`where=`) keeps the full design for variance estimation instead of filtering rows, which understates standard errors.
- **Replicate weights done right.** Nonresponse adjustment, calibration, raking, and trimming are applied to the replicate weights in the same pass as the full-sample weights, so replication standard errors reflect the whole weighting process.
- **Fast.** Variance estimation and other hot paths run in Rust ([svy-rs](https://pypi.org/project/svy-rs/)); data operations run on Polars. A full pipeline with 500 bootstrap replicates completes in under a quarter of a second on a laptop.
- **Reproducible and automation-ready.** Explicit seeds, typed result objects (`Estimate`, `Table`, `TTest`, GLM fits), and a versioned serialization module make pipelines easy to rerun, audit, and wire into production systems.

## Installation

```bash
pip install svy             # or: uv add svy
pip install "svy[all]"      # adds rich terminal output and the online dataset catalog
```

A base install makes no network calls: its example datasets are the subsets packaged with svy. The `report` extra adds rich terminal output, and `remote` adds downloads of the full example datasets from the svyLab catalog.

**Platforms.** Python 3.12 or later. Prebuilt wheels for Linux (x86_64 and aarch64, glibc 2.28 or later), macOS (arm64 and x86_64) and Windows (x86_64), so no compiler or Rust toolchain is needed. Elsewhere pip builds from source, which needs Rust 1.91 or later.

**Offline machines.** Download the wheels on a connected machine, copy the folder, and install from it. Match `--python-version` and `--platform` to the offline machine (for Windows, `--platform win_amd64`); on a machine of the same kind, leave both out.

```bash
pip download "svy[report]" --dest svy-wheels --only-binary=:all: --python-version 3.12 \
  --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64
pip install --no-index --find-links svy-wheels "svy[report]"   # on the offline machine
```

**Coding agents.** svy ships agent skills: guidance for coding agents such as Claude Code, matching the installed version. Run this once per project, from the project folder:

```bash
uv run svy-skills    # or svy-skills with the environment active; svy.skills.install() from Python
```

It links the skills into `.claude/skills/`, so upgrading svy updates them. Rerun it when a release adds a skill or after recreating the environment; `--copy` copies them instead, e.g. to commit them.

**Security and data handling.** svy runs locally, sends no telemetry, and never sends your data anywhere. [SECURITY.md](SECURITY.md) covers network access, dependencies, how releases are built and published, and how to report a vulnerability.

## The whole workflow as one chain

Every transformation returns a new `Sample`, so an entire workflow reads as one fluent pipeline. Load a bundled survey (runs offline), create an indicator, adjust the weights for nonresponse, trim extreme weights, and estimate the population literacy rate with a design-based standard error:

```python
import svy
import numpy as np

rng = np.random.default_rng(42)

# A bundled example survey, with its sampling design and labels
sample = svy.datasets.load("ind_sample_wb_2023", source="bundled")

literacy_rate = (
    sample
    # 1. Wrangle: a 1/0 literacy indicator, plus a simulated response status
    .wrangling.mutate({
        "literate": svy.when(svy.col("literacy") == 1).then(1)  # 1 = Yes
                       .when(svy.col("literacy") == 2).then(0)  # 2 = No
                       .otherwise(None),
        # simulated for illustration; the example data has 100% response
        "resp_status": rng.choice(
            ["respondent", "non-respondent"], p=[0.85, 0.15],
            size=sample.n_records,
        ),
    })
    # 2. Adjust the weights for nonresponse, within urban/rural classes
    .weighting.adjust(
        resp_status="resp_status",
        cells="urbrur",
        resp_mapping={"rr": "respondent", "nr": "non-respondent"},
        wgt_name="nr_wgt",
    )
    # 3. Trim weights above 1.2 x the median; the excess goes to the others
    .weighting.trim(upper=svy.Threshold("median", 1.2))
    # 4. Estimate the population literacy rate, with a design-based SE
    .estimation.mean("literate", drop_nulls=True)
)

print(literacy_rate)
```

![svy Estimate output: mean literacy rate with standard error, confidence interval, and CV](.github/assets/readme_estimate.svg)

## More analysis

The same `Sample` reaches every other kind of analysis through an accessor.

**Domain estimation** with correct within-domain standard errors:

```python
print(sample.estimation.mean("age", by="urbrur"))
```

```
╭───────────────────────── Estimate: MEAN (TAYLOR) ─────────────────────────╮
│ y: Age in years                                                           │
│                                                                           │
│  Residence (urban/rural)       est       se       lci       uci   cv (%)  │
│  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
│  Rural                     29.4408   3.0461   22.7365   36.1452    10.35  │
│  Urban                     27.8843   2.3395   22.8978   32.8708     8.39  │
│                                                                           │
╰───────────────────────────────────────────────────────────────────────────╯
```

**Tabulation** with design-based standard errors (two-way tables add Rao-Scott tests automatically):

```python
print(sample.categorical.tabulate("educ_attain", units="percent"))
```

**Regression** with design-adjusted standard errors (Gaussian, binomial, Poisson, and Gamma families):

```python
model = sample.glm.fit(
    y="yrs_school", x=["age", svy.Cat("sex")], family="gaussian", drop_nulls=True
)
print(model)
```

![svy GLM output: Gaussian model of years of schooling with design-adjusted standard errors](.github/assets/readme_glm.svg)

The [Quick Tour](https://svylab.com/docs/svy/tutorials/sample_quicktour.html) runs this whole workflow in five minutes, every block offline on the bundled data.

## Capabilities across the survey lifecycle

| Stage        | What svy provides                                                                                                       |
| ------------ | ----------------------------------------------------------------------------------------------------------------------- |
| **Plan**     | Sample size for estimation and comparison objectives, with design effects and nonresponse                               |
| **Select**   | SRS, systematic, PPS methods; multi-stage designs with automatic probability chaining                                   |
| **Weight**   | Nonresponse adjustment, poststratification, GREG calibration, raking, trimming, normalization                           |
| **Estimate** | Means, totals, proportions, ratios, medians; Taylor linearization and replication (BRR, Fay, jackknife, bootstrap, SDR) |
| **Test**     | Tabulations, t-tests, rank tests, Rao-Scott chi-squared tests, all design-adjusted                                      |
| **Model**    | GLMs (linear, logistic, Poisson, Gamma) with design-adjusted standard errors                                            |

All methods are grounded in established survey methodology, with domain estimation (`by=`) and subpopulation analysis (`where=`) throughout.

## Validation

svy is validated against R's `survey` package across design specification, Taylor linearization, replication methods, calibration, categorical analysis, and GLMs, producing numerically identical results to at least six significant digits. The few intentional differences follow Stata conventions and are documented. See the [full comparison with reproducible code](https://svylab.com/learn/notes/posts/svy-vs-r-comparison/).

## Standards

svy follows two of the Scientific Python ecosystem's standards:

- [SPEC 0](https://scientific-python.org/specs/spec-0000/) for its minimum versions: numpy and scipy releases are supported for two years, and a Python version for three years or until numpy and scipy drop it, whichever is later.
- [SPEC 7](https://scientific-python.org/specs/spec-0007/) for random numbers: every random step (sample selection, replicate weights, singleton collapsing) takes `rng=`, which accepts anything `numpy.random.default_rng` does, such as a seed or a `Generator`.

## Versioning

From 2026.0, svy uses calendar versions, `YYYY.MINOR`. The year names the API generation, not the release date, so 2026.x releases may ship in 2027. Only a new year (`2027.0`) may break code: the releases within a year add features and fix bugs, and a rename or removal is announced by a `DeprecationWarning` during the year before it. Pin `svy>=2026.0,<2027` to get every fix without a breaking change. When a new year ships, the previous year's last release still gets bug and security fixes for six months.

## Ecosystem

| Package                                     | Purpose                               | Install                 |
| ------------------------------------------- | ------------------------------------- | ----------------------- |
| **svy**                                     | Core survey design & estimation       | `pip install svy`       |
| [svy-sae](https://svylab.com/docs/svy-sae/) | Small Area Estimation                 | `pip install svy-sae`   |
| [svy-io](https://svylab.com/docs/svy-io/)   | SPSS / Stata / SAS I/O                | `pip install svy-io`    |
| [svy-rs](https://pypi.org/project/svy-rs/)  | Rust computational engine used by svy | installed automatically |

This repository is a monorepo: the Python package lives in [`packages/svy`](packages/svy), the Rust engine in [`packages/svy-rs`](packages/svy-rs), and the I/O library in [`packages/svy-io`](packages/svy-io).

## Documentation

Guides, tutorials, and methodological notes: [svylab.com/docs/svy](https://svylab.com/docs/svy). Start with the [Quick Tour](https://svylab.com/docs/svy/tutorials/sample_quicktour.html).

## Citation

A software paper for svy is under review at the Journal of Open Source Software. Until it is published, please cite this repository. The predecessor package, samplics, is described in [Diallo (2021), JOSS 6(68):3376](https://doi.org/10.21105/joss.03376).

## Feedback

- Issues: [github.com/samplics-org/svy/issues](https://github.com/samplics-org/svy/issues)
- Discussions: [github.com/samplics-org/svy/discussions](https://github.com/samplics-org/svy/discussions)

If you work with complex surveys and want to influence the design of a modern Python survey stack, this is the right place to engage.

## License

MIT License. Copyright © 2026 Samplics LLC.

---

**svy is built for practitioners who need statistical rigor that survives contact with reality.**
