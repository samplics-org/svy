# svy

Modern Python tools for **complex survey analysis**, built for real-world statistical workflows.

**svy** is a rigorously design-based, production-oriented library for survey design, weighting, and estimation.

🌐 Website: [svylab.com](https://svylab.com)
📘 Documentation: [svylab.com/docs/svy](https://svylab.com/docs/svy/)
📦 Source: [github.com/samplics-org/svy](https://github.com/samplics-org/svy)

---

## What is svy?

svy is designed for people who **actually work with complex survey data**, including national statistical offices, public health and development programs, survey methodologists, and data scientists working with complex samples.

> **Correct inference first — without hiding assumptions or sacrificing usability.**

### Validation

svy has been validated against R's `survey` package, producing numerically identical results (to at least six significant digits) across Taylor linearization, replication methods, and complex survey designs — except where `svy` adopts a different, justifiable adjustment by design, most of which align with the conventions used in established software such as Stata. See the [full comparison](https://svylab.com/learn/notes/posts/svy-vs-r-comparison/).

---

## Installation

```bash
pip install svy # svy[report] for rich outputs
```

or

```bash
uv add svy
```

A base install makes no network calls: its example datasets are the subsets packaged with svy. `svy[remote]` adds downloads of the full example datasets from the svyLab catalog; `svy[all]` installs both extras.

**Coding agents.** svy ships agent skills: guidance for coding agents such as Claude Code, matching the installed version. Run this once per project, from the project folder:

```bash
uv run svy-skills    # or svy-skills with the environment active; svy.skills.install() from Python
```

It links the skills into `.claude/skills/`, so upgrading svy updates them. Rerun it when a release adds a skill or after recreating the environment; `--copy` copies them instead, e.g. to commit them.

---

## Quick Start

```python
import svy

# Load example data, with its survey design and labels
hld_sample = svy.datasets.load("hld_sample_wb_2023")

# Estimate the mean of total expenditure
tot_exp_mean = hld_sample.estimation.mean(y="tot_exp")
print(tot_exp_mean)
```

---

## Capabilities

- **Complex survey design** — strata, clusters, weights
- **Design-based estimation** with valid standard errors
- **Replication methods** — BRR, bootstrap, jackknife, SDR
- **Categorical data analysis** — tabulation, crosstabulation, t-test, Rao-Scott test
- **Generalized linear models** — logistic, Poisson, Gamma with survey weights
- **Explicit, inspectable, reproducible outputs**
- **Built on Polars, NumPy, SciPy, and msgspec**

---

## Standards

svy follows two of the Scientific Python ecosystem's standards:

- [SPEC 0](https://scientific-python.org/specs/spec-0000/) for its minimum versions: numpy and scipy releases are supported for two years, and a Python version for three years or until numpy and scipy drop it, whichever is later.
- [SPEC 7](https://scientific-python.org/specs/spec-0007/) for random numbers: every random step (sample selection, replicate weights, singleton collapsing) takes `rng=`, which accepts anything `numpy.random.default_rng` does, such as a seed or a `Generator`.

## Versioning

From 2026.0, svy uses calendar versions, `YYYY.MINOR`. The year names the API generation, not the release date, so 2026.x releases may ship in 2027. Only a new year (`2027.0`) may break code: the releases within a year add features and fix bugs, and a rename or removal is announced by a `DeprecationWarning` during the year before it. Pin `svy>=2026.0,<2027` to get every fix without a breaking change. When a new year ships, the previous year's last release still gets bug and security fixes for six months.

## Related Packages

| Package                                     | Purpose                         | Install               |
| ------------------------------------------- | ------------------------------- | --------------------- |
| **svy**                                     | Core survey design & estimation | `pip install svy`     |
| [svy-sae](https://svylab.com/docs/svy-sae/) | Small Area Estimation           | `pip install svy-sae` |
| [svy-io](https://svylab.com/docs/svy-io/)   | SPSS / Stata / SAS I/O          | `pip install svy-io`  |

---

## Documentation

Full documentation, tutorials, and methodological notes:
👉 [svylab.com/docs/svy](https://svylab.com/docs/svy/)

---

## Feedback

- Issues: [github.com/samplics-org/svy/issues](https://github.com/samplics-org/svy/issues)
- Discussions: [github.com/samplics-org/svy/discussions](https://github.com/samplics-org/svy/discussions)

---

## License

MIT License — Copyright © 2026 Samplics LLC
