# svy-sae

**Small area estimation at census scale, in Python.**

[![PyPI](https://img.shields.io/pypi/v/svy-sae?color=blue)](https://pypi.org/project/svy-sae/)
[![Python](https://img.shields.io/pypi/pyversions/svy-sae)](https://pypi.org/project/svy-sae/)
[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)

svy-sae produces estimates for domains too small for direct survey estimation — districts, municipalities, enumeration areas — by borrowing strength from a model linking a survey to auxiliary population data. It implements the standard area-level and unit-level estimators, validated against R's `sae` package, on compiled JAX kernels that scale to a multi-million-household census.

🌐 [svylab.com](https://svylab.com) · 📘 [Documentation](https://svylab.com/docs/svy-sae/) · 📦 [PyPI](https://pypi.org/project/svy-sae/) · 🧭 Built on [svy](https://svylab.com/docs/svy/)

---

## Why svy-sae?

- **The three estimators practitioners actually use.** Fay–Herriot for area-level data, the Battese–Harter–Fuller nested-error model for unit-level, and Molina–Rao Empirical Best Prediction for non-linear indicators like poverty rates and Gini.
- **Uncertainty you can report.** Analytical MSE (Prasad–Rao for Fay–Herriot) where a closed form exists, and a parametric bootstrap where it does not — because a small area estimate without a defensible MSE is not usable for policy.
- **Non-linear indicators, not just means.** Poverty headcount, poverty gap, poverty severity, Gini and the quintile share ratio, computed per simulated population rather than back-transformed from a mean, plus any custom indicator you pass as a callable.
- **Census scale.** Memory is bounded independently of the Monte Carlo count, so a 2.5M-household census at 200 draws runs in about 16 seconds within roughly 2.5 GB.
- **Cheap to import.** `import svy_sae` costs about 5 ms; JAX and the model machinery load on first use, so CLI tools, test collection, and doc builds do not pay for a fit they never run.

## Installation

```bash
pip install svy-sae      # or: uv add svy-sae
pip install "svy-sae[spatial]"   # spatial neighbours from polygons (polars-st)
```

Requires Python 3.12–3.15. A pure-Python wheel; it runs wherever JAX does. Supported Python and dependency versions follow [SPEC 0](https://scientific-python.org/specs/spec-0000/), and CI tests the oldest versions allowed.

**Coding agents.** svy-sae ships an agent skill: guidance for coding agents such as Claude Code, matching the installed version. svy's installer finds it, together with svy's own. Run this once per project, from the project folder:

```bash
uv run svy-skills
```

Run it again after adding svy-sae to a project that already has svy's skill.

## Area level: Fay–Herriot

When you have direct estimates per area and their sampling variances:

```python
import polars as pl
import svy
from svy_sae import AreaLevel

milk = svy.datasets.load("milk").data.with_columns(variance=pl.col("SD") ** 2)

result = AreaLevel(milk).fh(
    y="yi",
    x=svy.Cat("MajorArea", ref=1),
    variance="variance",
    area="SmallArea",
    method="reml",
)

print(result.component("area").est)     # 0.018550  (R sae::eblupFH: 0.018550)
for pred in result.prediction[:3]:
    print(pred.area, round(pred.pred, 4), round(pred.cv, 4))
```

## Unit level: nested-error EBLUP

When you have unit records in the survey and area-level means from the census:

```python
import svy
from svy_sae import UnitLevel

sample = svy.datasets.load("cornsoybean").data
census = svy.datasets.load("cornsoybeanmeans").data

result = UnitLevel(sample).eblup(
    y="CornHec",
    x=["CornPix", "SoyBeansPix"],
    area="County",
    pop_data=census,
    pop_size="PopnSegments",
    mse="analytical",          # or "bootstrap", "double_bootstrap"
)

print(result.component("area").est)     # 63.3145   (R: 63.3149)
print(result.component("residual").est) # 297.7133  (R: 297.7128)
```

## Non-linear indicators: Molina–Rao EBP

Poverty and inequality measures are not linear in the outcome, so they cannot be obtained by back-transforming a predicted mean. EBP simulates populations from the fitted model and computes the indicator on each: `Indicator` holds the indicators available: `MEAN`, `MEDIAN`, `GINI` and `QSR`, `FGT(line=...)` for the poverty measures, and `Custom(fn, label=...)` for functions of your own.

```python
from svy_sae import Indicator

result = UnitLevel(sample).ebp(
    y="CornHec",
    x=["CornPix", "SoyBeansPix"],
    area="County",
    pop_data=census,
    transformation="log",       # "boxcox" (default), "log", or "none"
    # Foster-Greer-Thorbecke measures. The line is a number, or a function of the
    # outcomes for e.g. 0.6 x median.
    indicators=["mean", Indicator.FGT(line=100.0, alpha=0)],
    n_mc=200,
    rng=42,
)

for pred in result.prediction[:4]:
    print(pred.area, pred.indicator, round(pred.pred, 4))
```

A parametric bootstrap with `n_reps` replicates gives the MSE of each indicator. `mse="double_bootstrap"` corrects part of its bias; use it with `n_reps` near 1000.

The default `predictor="ceb"` (census EB, as in emdi) simulates every census unit and uses the sample only to fit the model, so the survey need not belong to the census, nor come from the same year. `predictor="eb"` is the EB of `sae::ebBHF`: sampled units keep their observed outcomes and only the others are simulated. It needs `pop_data` to hold only out-of-sample units, or a `unit_id` column in both frames to drop the sampled rows.

## Capabilities

| | |
|---|---|
| **Area level** | Fay–Herriot (REML, ML) with out-of-sample areas and log, arcsin or logit transformations; analytical (second-order, with or without a transformation), parametric bootstrap and double bootstrap MSE; variance smoothing (GVF); benchmarking; diagnostics |
| **Unit level** | Battese–Harter–Fuller EBLUP (REML, ML), optionally with survey weights (You–Rao), analytical, parametric bootstrap and double bootstrap MSE |
| **Non-linear** | Molina–Rao EBP (REML, ML) with Box–Cox, log, or no transformation; parametric bootstrap and double bootstrap MSE |
| **Indicators** | Mean, poverty headcount, poverty gap, poverty severity, Gini, quintile share ratio, plus custom callables |
| **Inputs** | Polars frames or a `svy.Sample`, with the survey design carried through |
| **Reproducibility** | Explicit `rng` seeds; typed, serializable result objects |

## First-run performance

Model kernels compile on first use and are cached to disk (`~/.cache/svy_sae`),
so only the first fit of a given data shape on a machine pays compilation — a
few extra seconds. To pay that cost deliberately instead of during real work
(a class demo, a production window), warm the cache first:

```python
import svy_sae

svy_sae.warmup()  # every estimator path, tiny synthetic data

# Or warm the exact shapes you will fit — e.g. once before a workshop:
svy_sae.warmup(course_sample, y="pc_exp", x=["hhsize", "rooms"],
               area="geo2", pop_data=course_census)
```

The cache is keyed by input shapes: warming with your own data covers your
later fits of that data exactly; the no-argument form initialises JAX and
covers only the built-in example shapes.

## Validation

Estimates are checked against R's [`sae`](https://cran.r-project.org/package=sae) package on its own benchmark datasets, which ship with `svy` and make the comparisons above reproducible:

| | svy-sae | R `sae` |
|---|---|---|
| `cornsoybean` σ²_e | 297.7133 | 297.7128 |
| `cornsoybean` σ²_u | 63.3145 | 63.3149 |
| `milk` σ²_u | 0.018550 | 0.018550 |

Bootstrap MSE is compared against `sae::pbmseBHF`, where mean agreement across the twelve counties is within 0.4% at 4,000 replicates — the residual being Monte Carlo error rather than bias.

## Ecosystem

svy-sae builds on [svy](https://pypi.org/project/svy/), which handles the survey side: design metadata, weighting, direct estimation, and the datasets used above. Pass a `svy.Sample` and its design travels with your data into the model.

## Status

svy-sae is in alpha and pre-1.0. The API may change between minor versions; each release documents what moved, including any change that alters reported numbers.

## Feedback

Issues: [github.com/samplics-org/svy/issues](https://github.com/samplics-org/svy/issues). Source: [packages/svy-sae](https://github.com/samplics-org/svy/tree/main/packages/svy-sae) in the svy repository.

---

**Small area estimates carry policy weight. svy-sae aims to make the uncertainty around them as defensible as the estimates themselves.**
