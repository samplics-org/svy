"""Self-contained imputation and MI estimation benchmark harness.

Measures end-to-end wall-clock latency (best of repeats) across:
  * single imputation (`mean`, `ratio`, `regression`, `regression + residual`, `hotdeck`, `pmm`)
  * multiple imputation (`n_imputations=10`)
  * replicate reimputation (`R=50` replicates) and fused replicate estimation / GLM refits
  * Taylor variance addition for single imputation (with FPC and domain-defining hotdeck)
  * batched MI Taylor estimation (`mean`, `total`, `ratio`, `prop`, `median`, `quantile`, grouped)

Each case prints a machine-readable line:

    BENCH\t<label>\t<rows>\t<ms>

Usage:
    uv run python benchmarks/bench_imputation.py
    uv run python benchmarks/bench_imputation.py --rows 32000 --reps 5
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import polars as pl

import svy

from svy.errors import ExperimentalWarning


MIN_TIME_S = 0.2


def best_ms(fn, reps: int) -> float:
    """Warm once, then return best wall-clock ms over at least `reps` runs and MIN_TIME_S."""
    fn()
    best = float("inf")
    t_start = time.perf_counter()
    count = 0
    while count < reps or (time.perf_counter() - t_start) < MIN_TIME_S:
        t0 = time.perf_counter()
        fn()
        dt = (time.perf_counter() - t0) * 1000.0
        if dt < best:
            best = dt
        count += 1
        if count >= 20:
            break
    return best


def gen_survey(n: int, *, n_reps: int = 50, seed: int = 42) -> tuple[svy.Sample, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_strata = 20
    psu_per = 25
    st = rng.integers(0, n_strata, n)
    psu = st * psu_per + rng.integers(0, psu_per, n)
    c1 = rng.integers(0, 10, n)
    c2 = rng.integers(0, 5, n)
    x1 = rng.gamma(4.0, 2.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    cat_x = rng.integers(0, 4, n)
    by_col = rng.integers(0, 8, n)
    w = rng.uniform(0.5, 3.0, n)
    y = 5.0 + 2.0 * x1 - 1.5 * x2 + 3.0 * cat_x + 0.5 * c1 + rng.normal(0.0, 2.0, n)
    y_ser = pl.Series("y", y).set(pl.Series(rng.random(n) < 0.25), None)
    cat_ser = pl.Series("cat", rng.choice(["a", "b", "c", "d", "e"], size=n)).set(
        pl.Series(rng.random(n) < 0.25), None
    )
    rep_w = np.ascontiguousarray(w[None, :] * rng.gamma(2.0, 0.5, (n_reps, n)), dtype=np.float64)
    df = pl.DataFrame(
        {
            "st": st,
            "psu": psu,
            "c1": c1,
            "c2": c2,
            "x1": x1,
            "x2": x2,
            "cat_x": cat_x,
            "by": by_col,
            "w": w,
            "y": y_ser,
            "cat": cat_ser,
            "pop_n": np.full(n, psu_per * 4, dtype=np.int64),
        }
    )
    sample = svy.Sample(df, svy.Design(stratum="st", psu="psu", wgt="w", pop_size="pop_n"))
    return sample, rep_w


def run_size(n: int, reps: int) -> None:
    sample, rep_w = gen_survey(n, n_reps=50)
    base_no_fpc = sample.update_design(pop_size=None)
    x_terms = ["x1", "x2", svy.Cat("cat_x")]
    cells = ["c1", "c2"]

    cases: list[tuple[str, object]] = [
        ("impute_mean_50cells", lambda: sample.imputation.impute("y", method="mean", cells=cells)),
        (
            "impute_ratio_50cells",
            lambda: sample.imputation.impute("y", method="ratio", x="x1", cells=cells),
        ),
        (
            "impute_reg_50cells",
            lambda: sample.imputation.impute("y", method="regression", x=x_terms, cells=cells),
        ),
        (
            "impute_reg_resid_50cells",
            lambda: sample.imputation.impute(
                "y", method="regression", x=x_terms, cells=cells, add_residual=True, rng=1
            ),
        ),
        (
            "impute_hotdeck_50cells",
            lambda: sample.imputation.impute("y", method="hotdeck", cells=cells, rng=1),
        ),
        (
            "impute_mi10_pmm_50cells",
            lambda: sample.imputation.impute(
                "y", method="pmm", x=x_terms, cells=cells, n_donors=5, n_imputations=10, rng=1
            ),
        ),
        (
            "impute_mi10_reg_resid_50cells",
            lambda: sample.imputation.impute(
                "y", method="regression", x=x_terms, cells=cells, n_imputations=10, rng=1
            ),
        ),
        (
            "impute_mi10_hotdeck_50cells",
            lambda: sample.imputation.impute(
                "y", method="hotdeck", cells=cells, n_imputations=10, rng=1
            ),
        ),
    ]

    for label, fn in cases:
        ms = best_ms(fn, reps)
        print(f"BENCH\t{label}\t{n}\t{ms:.2f}")

    # Replicate reimputation (R=50)
    from svy.imputation._impute import Imputer

    s_reg = sample.imputation.impute(
        "y", method="regression", x=x_terms, cells=cells, add_residual=True, rng=1
    )
    s_hd = sample.imputation.impute("y", method="hotdeck", cells=cells, rng=1)
    s_cat = sample.imputation.impute("cat", method="hotdeck", cells=cells, rng=1)
    w = sample.data["w"].to_numpy()
    imp_reg = Imputer(s_reg.imputation.records[0], s_reg._data, s_reg._data["y_imp"], w)
    imp_hd = Imputer(s_hd.imputation.records[0], s_hd._data, s_hd._data["y_imp"], w)
    for label, fn in [
        ("reimpute_r50_reg_resid", lambda: imp_reg.replicate_batch(rep_w, redraw=True)),
        ("reimpute_r50_hotdeck", lambda: imp_hd.replicate_batch(rep_w, redraw=True)),
        ("taylor_reg_fpc_mean", lambda: s_reg.estimation.mean("y")),
        ("taylor_reg_fpc_mean_by8", lambda: s_reg.estimation.mean("y", by="by")),
        ("taylor_hd_fpc_mean_by8", lambda: s_hd.estimation.mean("y", by="by")),
        ("taylor_hd_domain_fpc_mean_bycat", lambda: s_cat.estimation.mean("x1", by="cat")),
        ("taylor_hd_domain_fpc_prop_by8", lambda: s_cat.estimation.prop("cat", by="by")),
    ]:
        ms = best_ms(fn, reps)
        print(f"BENCH\t{label}\t{n}\t{ms:.2f}")

    # Fused replicate estimation and GLM (R=50 bootstrap replicates)
    rep_df = sample.data.with_columns(
        [pl.Series(f"b{r + 1}", rep_w[r]) for r in range(rep_w.shape[0])]
        + [(pl.col("x1") > pl.col("x1").median()).cast(pl.Int64).alias("bin")]
    )
    rep_sample = svy.Sample(
        rep_df,
        svy.Design(
            stratum="st",
            psu="psu",
            wgt="w",
            rep_wgts=svy.BootstrapWgts(prefix="b", n_reps=rep_w.shape[0]),
        ),
    )
    sr_reg = rep_sample.imputation.impute(
        "y", method="regression", x=x_terms, cells=cells, add_residual=True, rng=1
    )
    sr_cat = rep_sample.imputation.impute("cat", method="hotdeck", cells=cells, rng=1)
    for label, fn in [
        ("reimpute_est_r50_mean", lambda: sr_reg.estimation.mean("y", method="replication")),
        (
            "reimpute_est_r50_total_by8",
            lambda: sr_reg.estimation.total("y", by="by", method="replication"),
        ),
        (
            "reimpute_est_r50_prop_by8",
            lambda: sr_cat.estimation.prop("cat", by="by", method="replication"),
        ),
        (
            "reimpute_glm_r50_gaussian",
            lambda: sr_reg.glm.continuous("y", x=["x1", svy.Cat("by")], method="replication"),
        ),
        (
            "reimpute_glm_r50_binary",
            lambda: sr_reg.glm.binary("bin", x=["y", svy.Cat("by")], method="replication"),
        ),
    ]:
        ms = best_ms(fn, reps)
        print(f"BENCH\t{label}\t{n}\t{ms:.2f}")

    # MI M=10 estimation
    s_mi = base_no_fpc.imputation.impute(
        "y", method="hotdeck", cells=cells, n_imputations=10, rng=1
    ).imputation.impute("cat", method="hotdeck", cells=cells, n_imputations=10, rng=2)
    for label, fn in [
        ("mi10_mean", lambda: s_mi.estimation.mean("y")),
        ("mi10_mean_by8", lambda: s_mi.estimation.mean("y", by="by")),
        ("mi10_total_by8", lambda: s_mi.estimation.total("y", by="by")),
        ("mi10_ratio_by8", lambda: s_mi.estimation.ratio("y", "x1", by="by")),
        ("mi10_prop_by8", lambda: s_mi.estimation.prop("cat", by="by")),
        ("mi10_median_by8", lambda: s_mi.estimation.median("y", by="by")),
        (
            "mi10_quantile3_by8",
            lambda: s_mi.estimation.quantile("y", p=[0.25, 0.5, 0.75], by="by"),
        ),
        ("mi10_glm_gaussian", lambda: s_mi.glm.continuous("y", x=["x1", svy.Cat("by")])),
        ("mi10_tabulate", lambda: s_mi.categorical.tabulate("cat", "by")),
        (
            "mi10_ttest",
            lambda: s_mi.categorical.ttest("y", group="cat_x", where=svy.col("cat_x") < 2),
        ),
        ("mi10_ranktest", lambda: s_mi.categorical.ranktest("y", group="cat_x")),
    ]:
        ms = best_ms(fn, reps)
        print(f"BENCH\t{label}\t{n}\t{ms:.2f}")

    # MI M=10 replicate-weight estimation
    sr_mi = rep_sample.imputation.impute(
        "y", method="hotdeck", cells=cells, n_imputations=10, rng=1
    ).imputation.impute("cat", method="hotdeck", cells=cells, n_imputations=10, rng=2)
    for label, fn in [
        ("mi10_rep50_mean", lambda: sr_mi.estimation.mean("y", method="replication")),
        (
            "mi10_rep50_prop_by8",
            lambda: sr_mi.estimation.prop("cat", by="by", method="replication"),
        ),
    ]:
        ms = best_ms(fn, reps)
        print(f"BENCH\t{label}\t{n}\t{ms:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[32_000, 150_000])
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=ExperimentalWarning)
    for n in args.rows:
        run_size(n, args.reps)


if __name__ == "__main__":
    main()
