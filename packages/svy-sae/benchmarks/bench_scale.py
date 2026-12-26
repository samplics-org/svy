"""Measure EBP at production scale, and project the cost of a full run.

The EBP bootstrap is the one path in this library whose replicates are not free:
each rebuilds the whole Monte Carlo simulation, so cost grows with
census x n_mc x n_reps rather than being absorbed by compilation. That makes
"how long would the real job take" a question worth measuring rather than
guessing, and an easy one to get wrong by extrapolating from a small fixture.

Runs a ladder of census sizes at a fixed n_mc, fits the per-replicate cost, and
projects a target configuration from it. Nothing here is timed in a process that
has already compiled the same shapes — every point is a fresh subprocess.

    uv run python benchmarks/bench_scale.py                    # household census
    uv run python benchmarks/bench_scale.py --individuals      # 10M, joins geography
    uv run python benchmarks/bench_scale.py --target-reps 2000 --target-mc 200

The default ladder takes a few minutes. --target-* only projects; it does not run
the target, because at 10M x 200 x 2000 the projection is ~5.3 hours (measured
at 9.6s per replicate against the individual census; see the README table).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile

from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

CHILD = '''
import json, sys, time, resource
import polars as pl
from svy_sae import Indicator, UnitLevel

cfg = json.loads(sys.argv[1])
smp = pl.read_parquet(cfg["survey"])
cen = pl.read_parquet(cfg["census"])
if cfg["rows"] and cfg["rows"] < cen.height:
    cen = cen.head(cfg["rows"])

t0 = time.perf_counter()
UnitLevel(smp).ebp(
    y="log_pc", x=["hhsize", "rooms"], area=cfg["area"], pop_data=cen,
    transformation="none", indicators=Indicator.FGT(line=8.0, alpha=[0, 1]),
    n_mc=cfg["n_mc"], n_reps=cfg["n_reps"], rng=1,
)
print(json.dumps({
    "rows": cen.height,
    "seconds": time.perf_counter() - t0,
    "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
}))
'''


def run(survey, census, rows, n_mc, n_reps, area):
    cfg = json.dumps({"survey": str(survey), "census": str(census), "rows": rows,
                      "n_mc": n_mc, "n_reps": n_reps, "area": area})
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "child.py"
        f.write_text(CHILD)
        p = subprocess.run([sys.executable, str(f), cfg], capture_output=True, text=True, cwd=ROOT)
    if p.returncode != 0:
        sys.exit(f"failed at rows={rows} n_reps={n_reps}:\n{p.stderr[-1500:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--individuals", action="store_true",
                    help="use the 10M individual census (joins geography from the household file)")
    ap.add_argument("--rows", type=int, nargs="+", default=[100_000, 250_000, 1_000_000])
    ap.add_argument("--n-mc", type=int, default=50)
    ap.add_argument("--reps", type=int, nargs=2, default=[0, 50],
                    metavar=("BASE", "WITH"), help="two replicate counts, to separate fixed cost")
    ap.add_argument("--target-rows", type=int, default=10_000_000)
    ap.add_argument("--target-mc", type=int, default=200)
    ap.add_argument("--target-reps", type=int, default=2000)
    args = ap.parse_args()

    sys.path.insert(0, str(HERE))
    import _fixtures

    if not _fixtures.available():
        sys.exit(_fixtures.why_unavailable())
    survey, census = _fixtures.prepare()
    area = "geo2"

    if args.individuals:
        census = _fixtures.prepare_individuals()

    base_reps, with_reps = args.reps
    print(f"{'rows':>12} {'n_reps':>7} {'seconds':>9} {'peak GB':>8}   per-replicate")
    per_rep = {}
    for rows in args.rows:
        a = run(survey, census, rows, args.n_mc, base_reps, area)
        b = run(survey, census, rows, args.n_mc, with_reps, area)
        cost = (b["seconds"] - a["seconds"]) / max(with_reps - base_reps, 1)
        per_rep[a["rows"]] = cost
        for r, res in ((base_reps, a), (with_reps, b)):
            print(f"{res['rows']:>12,} {r:>7} {res['seconds']:>8.2f}s {res['peak_gb']:>7.2f}", end="")
            print(f"   {cost:>7.3f}s" if r == with_reps else "")

    # Cost per replicate grows about linearly in census x n_mc; scale the largest
    # measured point rather than fitting a curve to three noisy ones.
    biggest = max(per_rep)
    scaled = per_rep[biggest] * (args.target_rows / biggest) * (args.target_mc / args.n_mc)
    total = scaled * args.target_reps
    print(f"\nprojection for {args.target_rows:,} rows, n_mc={args.target_mc}, "
          f"n_reps={args.target_reps}:")
    print(f"  ~{scaled:,.1f}s per replicate  ->  ~{total/3600:,.1f} hours")
    print("  (linear in census x n_mc; memory stays bounded by the batching, time does not)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
