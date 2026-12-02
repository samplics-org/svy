"""Prepare benchmark inputs from the synthetic census.

The raw files under ``data/WB`` are large (a 720 MB household census, a 2.2 GB
individual census) and ``data/`` is gitignored, so they exist only on machines
where someone has put them there. Both facts shape this module:

- Re-parsing 720 MB of CSV on every run would dominate the timings we care
  about, so a trimmed parquet copy is cached under ``benchmarks/.cache``
  (itself gitignored) and rebuilt only when missing.
- A checkout without the data must degrade to a clear skip rather than a
  traceback, which is what ``available()`` is for.

The survey is 8,000 households; the census is 2,501,755. Areas nest as
geo1 (10) -> geo2 (61) -> ea (5,940), of which 59 and 320 respectively appear
in the sample — so ``ea`` also exercises prediction for out-of-sample areas.
"""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "WB"
CACHE = Path(__file__).resolve().parent / ".cache"

CENSUS_CSV = RAW / "WLD_2023_SYNTH-CEN-HLD-EN_v01_M.csv"
CENSUS_IND_CSV = RAW / "WLD_2023_SYNTH-CEN-IND-EN_v01_M.csv"
SURVEY_CSV = RAW / "WLD_2023_SYNTH-SVY-HLD-EN_v01_M.csv"

CENSUS_PQ = CACHE / "wb_census_hld.parquet"
CENSUS_IND_PQ = CACHE / "wb_census_ind.parquet"
SURVEY_PQ = CACHE / "wb_survey_hld.parquet"

#: Enough covariates to make the model non-trivial without making the benchmark
#: about matrix width. All are present in both the survey and the census, which
#: is the constraint a real poverty-mapping model works under.
COLUMNS = ["geo1", "geo2", "ea", "hhsize", "rooms", "bedrooms", "pc_exp"]

#: The outcome is logged: on the raw scale the between-area signal is weaker and
#: the fit is a less representative piece of work to time.
OUTCOME = "log_pc"
COVARIATES = ["hhsize", "rooms", "bedrooms"]


def available() -> bool:
    return CENSUS_CSV.exists() and SURVEY_CSV.exists()


def why_unavailable() -> str:
    missing = [p.name for p in (CENSUS_CSV, SURVEY_CSV) if not p.exists()]
    return f"Census fixtures missing from {RAW}: {', '.join(missing)}"


def prepare() -> tuple[Path, Path]:
    """Return (survey, census) parquet paths, building the cache if needed."""
    import polars as pl

    CACHE.mkdir(parents=True, exist_ok=True)
    if not SURVEY_PQ.exists():
        (
            pl.scan_csv(SURVEY_CSV)
            .select(COLUMNS)
            .with_columns(pl.col("pc_exp").log().alias(OUTCOME))
            .sink_parquet(SURVEY_PQ)
        )
    if not CENSUS_PQ.exists():
        (
            pl.scan_csv(CENSUS_CSV)
            .select(COLUMNS)
            .with_columns(pl.col("pc_exp").log().alias(OUTCOME))
            .sink_parquet(CENSUS_PQ)
        )
    return SURVEY_PQ, CENSUS_PQ


def census_slice(scale: int) -> Path:
    """Return a census parquet of `scale` rows, materialising it once.

    Sampling inside each benchmark child was costing more than the fit it was
    setting up: drawing 2.5M rows without replacement from a 2,501,755-row frame
    is close to a full permutation, repeated for every cold and warm run. The
    slices are cut once, with a fixed seed so the same rows are used on every run
    and across a record/check pair.
    """
    import polars as pl

    _, census_pq = prepare()
    if scale <= 0:
        return census_pq
    out = CACHE / f"wb_census_hld_{scale}.parquet"
    if not out.exists():
        cen = pl.read_parquet(census_pq)
        if scale < cen.height:
            cen = cen.sample(n=scale, seed=0)
        cen.write_parquet(out)
    return out


if __name__ == "__main__":
    import sys

    if not available():
        sys.exit(why_unavailable())
    s, c = prepare()
    import polars as pl

    print(f"survey: {pl.scan_parquet(s).select(pl.len()).collect().item():>10,} rows  {s}")
    print(f"census: {pl.scan_parquet(c).select(pl.len()).collect().item():>10,} rows  {c}")


def prepare_individuals() -> Path:
    """The 10M-person census, with geography joined on from the household file.

    The individual file carries no geographic columns at all — only `hid`, which
    links to the household census. So an area model cannot use it directly; the
    join is a precondition, not a convenience. Household attributes come along
    with it, each person inheriting their household's, which is what a unit-level
    model against an individual frame would use anyway.
    """
    import polars as pl

    CACHE.mkdir(parents=True, exist_ok=True)
    if CENSUS_IND_PQ.exists():
        return CENSUS_IND_PQ

    hld = (
        pl.scan_csv(CENSUS_CSV)
        .select(["hid", "geo1", "geo2", "ea", "hhsize", "rooms", "bedrooms", "pc_exp"])
        .with_columns(pl.col("pc_exp").log().alias(OUTCOME))
    )
    (
        pl.scan_csv(CENSUS_IND_CSV)
        .select(["hid", "age", "sex"])
        .join(hld, on="hid", how="inner")
        .sink_parquet(CENSUS_IND_PQ)
    )
    return CENSUS_IND_PQ
