"""Compare a timing run against a recorded baseline and flag regressions.

A local tool, not a CI gate. The baseline holds absolute milliseconds, which
only mean something on the machine that recorded them; hosted runners are
shared vCPUs whose run-to-run spread would swamp anything worth catching, and a
noisy gate is one people learn to ignore. Run it before a release, or after
touching the import path, the kernels, or anything that changes what gets
compiled.

Absolute numbers earn their keep by making the baseline a record across
releases: it answers "is a cold fit still 8 seconds?", which is the question the
cache work existed to change.

Usage:
    uv run python benchmarks/check_regression.py --record   # deliberate; commit it
    uv run python benchmarks/check_regression.py            # check the working tree
    uv run python benchmarks/check_regression.py --before a.txt --after b.txt

Exit codes: 0 clean, 1 regression.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import threading

from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_BASELINE = HERE / "baselines" / "timing.json"

#: Below this, a difference is noise. Cold measurements spawn a fresh interpreter
#: and compile from scratch, so their spread is wider than an in-process timing —
#: locally 5-15% run to run, which a tighter threshold would report as regressions.
DEFAULT_THRESHOLD = 1.25

#: If *everything* slowed by roughly the same large factor, the cause is the
#: machine, not the code — a thermal-throttled or busy laptop. Saying so beats
#: printing a wall of regressions and letting someone conclude they broke it.
ENVIRONMENT_MEDIAN_RATIO = 2.0


def run_bench(reps: int | None, only: list[str] | None) -> str:
    cmd = [sys.executable, str(HERE / "bench_timing.py")]
    if reps:
        cmd += ["--reps", str(reps)]
    for name in only or []:
        cmd += ["--only", name]
    # Streamed rather than captured: a full record run is several minutes, most of
    # it spent compiling in a child process, and a silent terminal for that long
    # reads as a hang. Each measurement is echoed as it lands. stderr is drained
    # on a thread while stdout streams — reading the pipes one after the other
    # deadlocks once the child fills the stderr pipe buffer.
    lines: list[str] = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None and proc.stderr is not None
    stderr_chunks: list[str] = []
    drain = threading.Thread(target=lambda: stderr_chunks.append(proc.stderr.read()))
    drain.start()
    for line in proc.stdout:
        lines.append(line)
        parts = line.strip().split("\t")
        if len(parts) == 4 and parts[0] == "BENCH":
            print(f"  {parts[1]:<32}{_scale_label(parts[2]):>12}{float(parts[3]):>10.1f}ms", flush=True)
    drain.join()
    stderr = "".join(stderr_chunks)
    if proc.wait() != 0:
        sys.stderr.write(stderr)
        raise SystemExit(f"benchmark harness failed with code {proc.returncode}")
    for line in stderr.splitlines():
        if line.startswith("SKIP"):
            print(f"  skipped: {line.split(chr(9))[1]}")
    return "".join(lines)


def parse_bench(text: str) -> dict[str, dict[str, float]]:
    """Parse ``BENCH<TAB>label<TAB>scale<TAB>ms`` into {label: {scale: ms}}."""
    out: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 4 and parts[0] == "BENCH":
            out.setdefault(parts[1], {})[parts[2]] = float(parts[3])
    return out


def machine_id() -> str:
    return f"{platform.system()} {platform.machine()} / py{platform.python_version()}"


def record(path: Path, results: dict, note: str) -> None:
    try:
        import svy_sae

        version = getattr(svy_sae, "__version__", "unknown")
    except Exception:
        version = "unknown"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "svy_sae_version": version,
        "machine": machine_id(),
        "note": note,
        "results": results,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    n = sum(len(v) for v in results.values())
    print(f"Recorded {n} measurements for svy-sae {version} -> {path}")
    print(f"  machine: {payload['machine']}")


def _scale_label(scale: str) -> str:
    return "-" if scale == "0" else f"{int(scale):,}"


def compare(before: dict, after: dict, threshold: float) -> int:
    common = [
        (label, scale)
        for label in sorted(after)
        for scale in sorted(after[label], key=int)
        if label in before and scale in before[label]
    ]
    if not common:
        print("No overlapping benchmarks to compare.")
        return 1

    ratios = [after[lb][sc] / before[lb][sc] for lb, sc in common if before[lb][sc] > 0]
    median_ratio = statistics.median(ratios)
    if median_ratio > ENVIRONMENT_MEDIAN_RATIO:
        print(f"\n!! Every benchmark is ~{median_ratio:.1f}x slower than the baseline.")
        print("   That pattern is environmental, not a code regression — a busy or")
        print("   thermally throttled machine, or a baseline from different hardware.")
        print("   Re-run on a quiet machine before reading anything into this.\n")

    width = max(len(lbl) for lbl, _ in common) + 2
    print(f"\n{'benchmark':<{width}}{'scale':>12}{'baseline':>12}{'now':>11}{'change':>10}")
    print("-" * (width + 45))

    regressions, improvements = [], 0
    for label, scale in common:
        b, a = before[label][scale], after[label][scale]
        ratio, flag = a / b, ""
        if ratio > threshold:
            flag, _ = "  REGRESSION", regressions.append((label, scale, ratio))
        elif ratio < 1 / threshold:
            flag = "  faster"
            improvements += 1
        print(
            f"{label:<{width}}{_scale_label(scale):>12}{b:>10.1f}ms{a:>9.1f}ms"
            f"{(ratio - 1) * 100:>+9.1f}%{flag}"
        )

    seen = set(common)
    new = sorted({lb for lb in after for sc in after[lb] if (lb, sc) not in seen})
    missing = sorted({lb for lb in before for sc in before[lb] if (lb, sc) not in seen})
    if new:
        print(f"\nNew since baseline (not compared): {', '.join(new)}")
    if missing:
        print(f"Missing from this run: {', '.join(missing)}")

    print()
    if regressions:
        print(f"FAIL: {len(regressions)} regression(s) beyond {threshold:.2f}x")
        for label, scale, ratio in regressions:
            print(f"  {label} @ {_scale_label(scale)}: {ratio:.2f}x")
        print("\nIf this is expected, re-record with --record.")
        return 1

    msg = f"OK: no regression beyond {threshold:.2f}x"
    if improvements:
        msg += f" ({improvements} case(s) faster — consider re-recording)"
    print(msg)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", action="store_true", help="write a new baseline")
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--before", type=Path, help="a saved BENCH output to use as baseline")
    ap.add_argument("--after", type=Path, help="a saved BENCH output to check")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--only", action="append")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--note", default="", help="recorded alongside the baseline")
    args = ap.parse_args()

    if args.before and args.after:
        return compare(
            parse_bench(args.before.read_text()),
            parse_bench(args.after.read_text()),
            args.threshold,
        )

    if args.record:
        print("Recording baseline...")
        record(args.baseline, parse_bench(run_bench(args.reps, args.only)), args.note)
        return 0

    if not args.baseline.exists():
        print(f"No baseline at {args.baseline}. Create one with --record.")
        return 1

    payload = json.loads(args.baseline.read_text())
    print(f"Baseline: svy-sae {payload.get('svy_sae_version')} on {payload.get('machine')}")
    if payload.get("machine") != machine_id():
        print(f"  WARNING: this machine is {machine_id()}.")
        print("  Absolute timings do not carry across machines; treat the table below")
        print("  as unreliable.")
    print("Running benchmarks...")
    return compare(payload["results"], parse_bench(run_bench(args.reps, args.only)), args.threshold)


if __name__ == "__main__":
    raise SystemExit(main())
