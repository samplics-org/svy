# Contributing to svy

Thanks for your interest in improving **svy**! This guide keeps it short and practical.

> tl;dr — Fork → feature branch → small PR with tests/docs → CI green → review → merge.

---

## Ground rules

- Be kind and constructive. We follow the spirit of the [Contributor Covenant](https://www.contributor-covenant.org/) Code of Conduct.
- No breaking changes without discussion (open an issue first).
- Keep PRs small and focused (under ~400 lines of diff when possible; split otherwise).

---

## Monorepo layout

This is a **uv workspace** — one repository, three packages, one shared virtual environment at the root.

| Package | What it is |
|---|---|
| [`packages/svy`](packages/svy) | End-to-end surveys: design, sample, analyze, report (pure Python) |
| [`packages/svy-io`](packages/svy-io) | SAS/SPSS/Stata I/O with Polars, powered by ReadStat + PyO3 (Rust native extension) |
| [`packages/svy-rs`](packages/svy-rs) | Internal Rust extension for `svy` — do not depend on it directly |

---

## Dev setup

### Prerequisites

- [uv](https://docs.astral.sh/uv/) (manages Python and the workspace; Python version is pinned in `.python-version`)
- Rust toolchain (stable, via `rustup`) — only needed for `svy-io` / `svy-rs` native builds
- C build tools for `svy-io`: Xcode CLT (macOS), MSVC Build Tools (Windows), `build-essential` (Linux)

### Setup

```bash
git clone https://github.com/samplics-org/svy.git
cd svy
make deps          # uv sync — installs all workspace deps into ./.venv
```

**One venv, at the root.** The workspace resolves every package into the root `./.venv`.
Do **not** create per-package virtual environments or run `uv venv` / `uv lock` inside
`packages/*` — `uv run` from any package directory automatically uses the root environment.

### Native builds

```bash
make build-svy-io           # build the svy-io native extension
# or, inside packages/svy-io:
make dev                    # debug build (fast iteration)
make build                  # release build
```

`uv sync` and `uv run` rebuild svy-rs or svy-io (release mode) whenever their Rust or
ReadStat sources change, so the first `uv run` after a native edit takes a few minutes.

> Tip: install `sccache` and set `RUSTC_WRAPPER=sccache` to speed up Rust rebuilds.

---

## Test, lint, format

Run from the repo root:

```bash
make test-all      # tests for all packages
make lint          # ruff check across all packages
make fmt           # ruff format --check
make ci            # full local pipeline: lint + fmt + test

# Or directly:
uv run pytest                       # whole workspace
uv run pytest packages/svy-io/tests # one package

# Rust (if you touch native code), in packages/svy-rs or packages/svy-io/native/svyreadstat_rs;
# the Rust checks workflow runs the same. svy-rs needs --no-default-features to link the tests.
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```

svy-sae has two test tiers. The default tier runs on every svy-sae PR and must stay fast:
CI sets `SVY_SAE_TEST_BUDGET=90`, which fails any default test whose setup or call takes
longer than 90 s. Set the same variable locally to check a new test. Long reference runs
(R sae/emdi comparisons, large bootstraps) are marked `@pytest.mark.slow`, and each should
keep a small default-tier counterpart. The slow tier runs nightly in CI, before every
svy-sae release, and locally with `make test-slow` in `packages/svy-sae`.

Lint/format/type-check settings (ruff, mypy, pytest) are configured once in the root
`pyproject.toml` and apply to all packages. Keep PRs green in CI by running these locally.

---

## Making changes

1. **Branch**: `git checkout -b feat/spss-user-missing-range`
2. **Commit style**: [Conventional Commits](https://www.conventionalcommits.org/), scoped by package where useful:
   - `feat(svy): add poststratification to ReplicateDesign`
   - `fix(svy-io): guard long string error path in Stata reader`
   - `docs: clarify read_sav user_na behavior`
3. **Tests**: add or adjust tests next to the code you change (`packages/<pkg>/tests/`).
   Prefer tiny generated fixtures over large binary files; add round-trip tests when
   changing I/O behavior; cover edge cases (encodings, missing values, temporals).
4. **Editing a `Sample`** (svy): a `Sample` tracks derived state — data version,
   design history, internal design columns, singleton detection, metadata — and
   each piece has one maintainer. Code that changes a sample never assigns
   `sample._data` or `sample._design` directly; it goes through the wrangling
   functions (`mutate` for columns, `filter_records` for rows, `rename_columns` /
   `remove_columns` for the schema) and `sample.update_design(...)` (one call per
   user-visible step). `weighting.adjust` and `wrangling.lag` show the shape.
5. **Docs**: update README examples and docstrings if public behavior changes.
   The outputs shown in the READMEs are generated: run `make readme-svy` after editing a snippet. The svy test suite fails when they drift.
6. **PR**: explain the "why", link issues, note trade-offs, keep CI green.

### svy-io API guidance

- **Naming**: `read_*` / `write_*` by format. Readers return `(polars.DataFrame, metadata_dict)`; do **not** return Pandas.
- **New options are keyword-only**; reuse common names across formats:
  `cols_skip`, `n_max`, `rows_skip`, `coerce_temporals`, `zap_empty_str`, `factorize`, `levels`, `ordered`.
- Keep metadata **JSON-serializable** and documented in docstrings.
- **Errors**: raise clear `ValueError` / `RuntimeError` with actionable, format-specific context.

### Native (Rust/PyO3) contributions

- Follow the [Rust guide](docs/rust-guide.md) for svy-rs and svy-io.
- Keep the FFI boundary small and ergonomic in Python.
- Prefer safe Rust; clearly justify any `unsafe` and guard it with tests.
- Map ReadStat errors to Python exceptions with context (file, variable, format).
- `rustfmt` and `clippy -D warnings` must pass.

---

## Vendored ReadStat (git subtree)

`packages/svy-io/ReadStat` is upstream [WizardMac/ReadStat](https://github.com/WizardMac/ReadStat)
vendored as a **git subtree**, currently pinned to **v1.1.9**. It is *not* a git submodule:
maturin bundles `ReadStat/src/**` into every wheel and sdist, so the sources must live in
the repository itself — and a plain `git clone` is always complete (no `--recursive`).

**Rules:**

- **Never hand-edit, reformat, or format-on-save files under `ReadStat/`** (add the
  directory to your editor's format exclusions). Local edits turn every future update
  into a conflict-ridden merge. Patch upstream instead, or work around it in
  `packages/svy-io/native/readstat-sys`.
- **Never run ReadStat's own autotools build in-tree** (`autogen.sh`, `configure`, `make`).
  The Rust build script compiles the C sources directly with the `cc` crate; autotools
  artifacts just pollute the tree.

**Updating to a new upstream release** (from `packages/svy-io`, with a clean working tree):

```bash
make update-readstat REF=v1.1.10   # any upstream tag or commit SHA
make dev && make test              # rebuild and verify before pushing
```

This wraps `git subtree pull --squash` and produces two commits: a squashed snapshot of
the upstream tree and a merge recording the exact ref. Review the diff for API changes
that affect `native/readstat-sys/wrapper.h` before merging.

---

## Versioning & releases

- **svy** uses calendar versions from 2026.0: `YYYY.MINOR`, with patches as
  `YYYY.MINOR.MICRO`. The year names the API generation, not the release date, so
  2026.x releases may ship in 2027. Only a new year (`2027.0`) may break code;
  releases within a year add features and fix bugs.
- To rename or remove part of svy's API, deprecate it during the year with
  `svy.utils.deprecated` or `deprecated_param`, naming the replacement, and remove
  it no earlier than the next `YYYY.0`.
- Estimates are part of the API: a change to an R-validated reference value gets
  a CHANGELOG entry under **Fixed** giving the old and new values.
- **svy-rs**, **svy-io** and **svy-sae** use SemVer. svy pins svy-rs exactly, and
  svy-rs is not a public API.
- Document user-facing changes in the affected package's `CHANGELOG.md`
  (`packages/svy/`, `packages/svy-io/`, `packages/svy-rs/` or `packages/svy-sae/`),
  Keep a Changelog style. Add each entry under `[Unreleased]` in the same PR that makes the
  change, written for readers — *what changed and why it matters*, not a raw
  commit summary.
- On release, rename that package's `[Unreleased]` section to the new version +
  date, open a fresh empty `[Unreleased]`, and update the compare/tag links at
  the bottom of the file.
- Packages are published separately; tagging a release (e.g. `svy-v2026.0`,
  `svy-rs-v0.22.0`) triggers CI wheel builds (manylinux/macOS/Windows for native
  packages).
- Every `YYYY.0` of svy is first tagged as a release candidate (`svy-v2026.0rc1`).
  PyPI marks it a pre-release, so `pip install svy` skips it unless asked with
  `--pre` or an exact version.
- Before tagging svy-sae, run its slow tier on the release commit: `make test-slow`
  in `packages/svy-sae`, or the svy-sae Tests workflow by manual dispatch.

---

## Reporting issues & security

- Bugs/requests: open a GitHub issue with a minimal repro (small sample file if possible).
- Security concerns: do **not** open a public issue — use GitHub Security Advisories or
  contact the maintainers privately.

---

## License & ownership

By contributing, you agree your contributions are licensed under the project's license
(see `LICENSE` files at the root and in each package).

Thank you! 🙌
