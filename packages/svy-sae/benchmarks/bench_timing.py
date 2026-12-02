"""Time what a user waits for: cold start, and a fit from a cold compilation cache.

Emits one ``BENCH<TAB>label<TAB>scale<TAB>ms`` line per measurement, which
check_regression.py parses. The label carries the phase:

    boot    a fresh interpreter reaching the point of being able to fit
    cold    a fit with an empty compilation cache, paying full XLA compilation
    warm    the same fit with that cache populated — the repeat-run case

Every measurement runs in its own subprocess, because both things being measured
happen once per interpreter: the second `import` is free, and the second fit
reuses the in-process jit cache. A warm fit is only warm because an earlier
*process* left cache entries on disk.

JAX_COMPILATION_CACHE_DIR points at a scratch directory for the whole run, so
benchmarking never reads or evicts the real cache, and a cold measurement is
genuinely cold rather than a function of what was run yesterday.

Usage:
    uv run python benchmarks/bench_timing.py
    uv run python benchmarks/bench_timing.py --reps 5 --only fh --only import
"""

from __future__ import annotations

import argparse
import shutil
import statistics
import subprocess
import sys
import tempfile

from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHILD = HERE / "_child.py"

#: (case, label, scales, kind). A scale of 0 means the case takes no size argument.
#:
#: The default plan stops at 1M census rows. The full 2.5M is behind --heavy
#: because eblup/ea peaks at ~1.5 GB there — 5,940 areas padded to the largest
#: area's 935 households is a 5940x935x5 tensor, of which ~2.2x is padding — and
#: several of those back to back put this machine into swap, turning a 53-second
#: suite into 33 minutes of wall time at 7% CPU. Worth being able to measure,
#: not worth paying for on every run.
#: (case, label, scales, kind, reps). `reps` is the method's replication count —
#: bootstrap replicates for eblup, Monte Carlo draws for ebp, unused elsewhere.
#: A label repeats a case under different reps; that is deliberate, since analytical
#: and bootstrap MSE are different enough workloads to track separately.
PLAN = [
    ("import", "import/package", [0], "boot", 0),
    ("first-fit-access", "import/first-fit-access", [0], "boot", 0),
    ("fh", "fh/geo2", [0], "fit", 0),
    ("eblup-geo2", "eblup/geo2", [250_000, 1_000_000], "fit", 0),
    ("eblup-ea", "eblup/ea", [250_000], "fit", 0),
    # 500 replicates is a realistic count and costs almost nothing extra: the BHF
    # bootstrap resamples the 8,000-household sample and reaches the census only
    # through per-area aggregates, so neither replicates nor census size move it
    # much (2.3 s at 2.5M x 500). There is no cheaper proxy worth using.
    ("eblup-geo2", "eblup/geo2 bootstrap-500", [250_000], "fit", 500),
    # EBP is the one that scales, so it is pinned small by default.
    ("ebp", "ebp/geo2 mc-50", [250_000], "fit", 50),
    # Area-level models on seeded synthetic data; the scale is the number of areas.
    # SAR's dense algebra is O(m^3), so its bootstrap (a refit per replicate) is
    # pinned small here and measured at 900 areas only under --heavy.
    ("fh-sar", "fh-sar/grid", [400, 900], "fit", 0),
    ("fh-sar", "fh-sar/grid bootstrap-200", [225], "fit", 200),
    ("fh-rao-yu-t5", "fh-rao-yu/T5", [300, 3_000], "fit", 0),
    ("fh-rao-yu-t10", "fh-rao-yu/T10", [3_000], "fit", 0),
]

#: Added when --heavy is passed. Same tuple shape as PLAN.
HEAVY = [
    ("eblup-geo2", "eblup/geo2", [2_500_000], "fit", 0),
    ("eblup-ea", "eblup/ea", [2_500_000], "fit", 0),
    ("eblup-geo2", "eblup/geo2 bootstrap-500", [2_500_000], "fit", 500),
    ("ebp", "ebp/geo2 mc-50", [1_000_000], "fit", 50),
    ("fh-sar", "fh-sar/grid bootstrap-200", [900], "fit", 200),
]

GROUPS = {name for name, _, _, _, _ in PLAN + HEAVY}

#: Cases that build their own inputs, so they run without the synthetic census files.
DATA_FREE = {"import", "first-fit-access", "fh-sar", "fh-rao-yu-t5", "fh-rao-yu-t10"}


def run_child(case: str, scale: int, reps: int, cache_dir: Path) -> float:
    env = {
        "JAX_COMPILATION_CACHE_DIR": str(cache_dir),
        "PATH": "/usr/bin:/bin",
        "HOME": str(Path.home()),
    }
    proc = subprocess.run(
        [sys.executable, str(CHILD), case, str(scale), str(reps)],
        capture_output=True, text=True, cwd=ROOT, env=env, check=False,
    )
    if proc.returncode != 0:
        tail = (proc.stderr.strip().splitlines() or ["failed"])[-1]
        raise RuntimeError(f"{case}@{scale}/{reps}: {tail}")
    for line in proc.stdout.splitlines():
        if line.startswith("ELAPSED "):
            return float(line.split()[1])
    raise RuntimeError(f"{case}@{scale}/{reps}: no ELAPSED line in {proc.stdout!r}")


def emit(label: str, scale: int, seconds: float) -> None:
    print(f"BENCH\t{label}\t{scale}\t{seconds * 1000:.2f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=3, help="repeats per measurement (median wins)")
    ap.add_argument("--only", action="append", choices=sorted(GROUPS),
                    help="restrict to a case (repeatable)")
    ap.add_argument("--heavy", action="store_true",
                    help="also run the full 2.5M-row census (needs ~2 GB free)")
    args = ap.parse_args()

    sys.path.insert(0, str(HERE))
    import _fixtures

    wanted = set(args.only) if args.only else GROUPS
    needs_data = bool(wanted - DATA_FREE)
    if needs_data and not _fixtures.available():
        sys.stderr.write(f"SKIP\t{_fixtures.why_unavailable()}\n")
        wanted &= DATA_FREE
        if not wanted:
            return 0
    if needs_data and _fixtures.available():
        # Cut every slice up front, so no child pays for it and the timings below
        # differ only in the work being measured.
        _fixtures.prepare()
        for case, _, scales, kind, _reps in PLAN + (HEAVY if args.heavy else []):
            if kind == "fit" and case in wanted and case not in DATA_FREE:
                for scale in scales:
                    _fixtures.census_slice(scale)

    scratch = Path(tempfile.mkdtemp(prefix="svy_sae_bench_"))
    try:
        for case, label, scales, kind, reps in PLAN + (HEAVY if args.heavy else []):
            if case not in wanted:
                continue
            for scale in scales:
                tag = f"{label}_{scale}".replace("/", "_").replace(" ", "_")
                if kind == "boot":
                    samples = [
                        run_child(case, scale, reps, scratch / "boot")
                        for _ in range(args.reps)
                    ]
                    emit(f"{label} boot", scale, statistics.median(samples))
                    continue

                cold = []
                for i in range(args.reps):
                    d = scratch / f"{tag}_cold{i}"          # private, empty: truly cold
                    cold.append(run_child(case, scale, reps, d))
                    shutil.rmtree(d, ignore_errors=True)
                emit(f"{label} cold", scale, statistics.median(cold))

                warm_dir = scratch / f"{tag}_warm"
                run_child(case, scale, reps, warm_dir)       # prime, discard
                warm = [run_child(case, scale, reps, warm_dir) for _ in range(args.reps)]
                emit(f"{label} warm", scale, statistics.median(warm))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
