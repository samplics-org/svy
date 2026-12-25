# Benchmarks

Timing only. Correctness lives in `tests/` — these measure what a user waits for.

## What is measured

Two things, because they fail differently:

- **Cold start** — a fresh interpreter reaching the point of being able to fit.
  Split into `import/package` (bare `import svy_sae`) and
  `import/first-fit-access` (plus the first estimator lookup, which loads JAX
  and svy). Anything that never fits a model — `--help`, `--version`, test
  collection, doc builds — pays only the first.
- **Run time, cold and warm** — a fit with an empty XLA compilation cache
  against the same fit with that cache populated. Compilation dominates: for a
  unit-level fit it is roughly 95% of wall time, and census size barely moves it.
- **MSE method** — analytical, parametric bootstrap, and EBP, because they are
  different enough workloads to regress independently.

## What costs what

The two replicated methods behave nothing alike, which is worth knowing before
reaching for a smaller setting to save time:

| | 250k census | 2.5M census |
|---|---|---|
| `eblup` bootstrap, 100 reps | 2.15 s | 2.19 s |
| `eblup` bootstrap, 500 reps | 2.34 s | 2.32 s |
| `ebp`, n_mc=10 | 3.38 s | 3.89 s (at 1M) |
| `ebp`, n_mc=50 | 4.21 s | 10.07 s (at 1M) |

The BHF **bootstrap is flat** in both replicates and census size. Replicates are
vmapped in batches, and the bootstrap resamples the 8,000-household *sample*,
reaching the census only through per-area aggregates (`X_pop_means`, `N_i`).
So a realistic 500 replicates against the full census costs about what 100
against a quarter of it does, and the plan uses 500 — there is no cheaper proxy
worth the loss of realism. (A smaller count can even be *slower*: `batch_size`
is `min(reps, 100)`, and each distinct batch shape compiles separately, which is
why 50 replicates cost more than 400.)

**EBP scales with census × n_mc**, because every Monte Carlo draw simulates a
full population. It used to scale in *memory* too — 1M at n_mc=200 reached
~10 GB and started swapping, taking 25 s for about 6 s of arithmetic. The
simulation is now batched through `lax.scan` against a 64 MB budget, so peak
memory is flat regardless of n_mc and the full 2.5M census at n_mc=200 runs in
~16 s at ~2.5 GB. Time is insensitive to the batch size — under 6% across a 16x
range — so the budget is set low deliberately; a bigger batch buys nothing but
memory. Bootstrap replicates share that budget: they run on threads, no more at
once than fit in it. The case stays at 250k by default with 1M behind `--heavy`, to keep the
suite quick rather than because larger is infeasible.

For the production question — a full EBP bootstrap at census scale —
`bench_scale.py` measures real points and projects the rest, since the target
itself is an overnight job. Measured at n_mc=200 (Darwin arm64, 10 cores):

| | fit (n_reps=0) | per replicate | n_reps=2000 projected | peak GB |
|---|---|---|---|---|
| 1M household census | 5.3 s | 1.04 s | ~0.6 h | 2.7 |
| 10M individual census | 13.5 s | 9.6 s | ~5.3 h | 8.0 |

These are with the simulation in float32 (the fit stays float64), which halved
the per-replicate cost from the float64 numbers first recorded here (2.44 s and
19.2 s). Per-replicate cost is linear in census × n_mc (10× the rows measured
~9× the cost), so other targets scale from these points. Memory stays bounded
by the batching at either scale; time does not. n_reps is the only lever worth
much — bootstrap MSE precision grows with √n_reps, so 500 replicates at 10M is
~1.3 h for roughly double the standard error on the MSE estimate.

The area-level models scale with the number of areas, not with units (warm,
Darwin arm64):

| | 225 areas | 400 | 900 | 3,000 |
|---|---|---|---|---|
| `fh-sar/grid`, analytical MSE | | 0.86 s | 2.52 s | |
| `fh-sar/grid`, bootstrap 200 reps | 3.3 s | 5.3 s | 32 s | |
| `fh-rao-yu/T5` | | | | 0.58 s |
| `fh-rao-yu/T10` | | | | 0.65 s |

The **SAR bootstrap is still cubic in areas**: each replicate refits, and each
likelihood evaluation factors one dense m x m matrix. That matrix is
(I - rho W)'(I - rho W) / sigma_u^2 + D^-1 (Woodbury), assembled from W'W and the
eigenvalues of W computed once per fit, so V is never inverted; with replicates run
one after another rather than vmapped (a vmapped BFGS runs to the slowest
replicate), that cut 900 areas from 103 s to 32 s. A sparse factorisation would
beat cubic for contiguity W, but JAX has none. The default plan measures 225 areas
and leaves 900 to `--heavy`.
Rao–Yu's analytical MSE contracts its information matrix pairwise: as one einsum
over five operands it took 24 s of a 24.4 s fit at 3,000 x 10.

The `ebp` case uses `transformation="boxcox"`, the default and the most
expensive of the three — `"log"` and `"none"` skip the lambda estimation. All
three are covered for correctness in
`tests/svy_sae/models/test_unit_ebp_transformations.py`.

Every measurement runs in its own subprocess. Both things being measured happen
once per interpreter — the second `import` is free, and the second fit reuses
the in-process jit cache. `JAX_COMPILATION_CACHE_DIR` is redirected to a scratch
directory for the whole run, so a cold measurement is genuinely cold rather than
a function of what was run yesterday, and the real cache is never touched.

## Running

```bash
make bench           # print BENCH lines
make bench-check     # compare against the recorded baseline
make bench-record    # re-record the baseline (deliberate; commit the result)
```

Filter with `--only` and trade noise for time with `--reps`:

```bash
uv run python benchmarks/bench_timing.py --only import --only fh --reps 5
```

The default plan stops at a 1M-row census and takes a few minutes. `--heavy`
adds the full 2.5M, worth measuring occasionally rather than on every run.

Padding is what makes the full census worth watching: `eblup/ea` pads 5,940
areas to the largest area's 935 households, a 5940x935x5 tensor of which roughly
2.2x is padding (2.7x at geo2). That waste is multiplied by n_mc inside EBP, so
it sets the batch size and is the clearest remaining target in this path.

## Fixtures

The fit cases need the synthetic census under `data/WB` — an
8,000-household survey against a 2,501,755-household census, with areas nesting
geo1 (10) → geo2 (61) → ea (5,940). `geo2` has every area sampled; `ea` has 320
of 5,940, so it also exercises prediction for out-of-sample areas.

`data/` is gitignored, so on a checkout without it the fit cases skip with a
`SKIP` line on stderr and the import timings still run. A trimmed parquet copy
is cached under `benchmarks/.cache` (also gitignored) and rebuilt when missing;
re-parsing 720 MB of CSV per run would otherwise dominate the numbers. Each
census size is cut once into its own slice, with a fixed seed, so no child pays
for sampling and a record/check pair sees identical rows.

The area-level cases (`fh-sar`, `fh-rao-yu-*`) need none of this: they simulate
their data from the model with a fixed seed (a grid of square districts for SAR, a
balanced panel for Rao–Yu), so they run on any checkout. The synthetic census file has no
geography, and these models' cost is set by the number of areas and periods.

The R fixtures in `data/R` are deliberately *not* used here. At 37 rows and 12
areas they measure compilation and nothing else — and they were small enough to
hide three of the defects this harness exists to catch.

## Why this is not in CI

The baseline holds absolute milliseconds, which mean something only on the
machine that recorded them. Hosted runners are shared vCPUs whose run-to-run
spread would swamp any regression worth catching, and a gate that cries wolf is
one people learn to ignore. `bench-check` warns when the recorded `machine`
differs from the current one.

The payoff of absolute numbers is that the baseline doubles as a record across
releases: it answers "is a cold fit still 8 seconds?", which is the question the
compilation-cache work existed to change.
