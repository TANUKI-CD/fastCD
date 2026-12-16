#!/usr/bin/env python3
"""Benchmark the SIMD kernels of multiplication against the scalar code.

For each dimension the script runs the C runner fastcd_simd_benchmark once.
The runner multiplies one corpus of generated elements with every operation
that the kernels serve: single quasilinear products, batches with the
quasilinear, direct, Cariow-Cariowa, and automatic algorithms, and single
products and batches over C. It times each operation with the scalar code and
with every lane count that the processor runs, 2 with SSE2 or AArch64 SIMD, 4
with AVX2, and 8 with AVX-512, selecting each in turn in one process.

By default a corpus has 256 real elements, which are also 128 complex ones,
and a dimension has 24 balanced blocks, with two warmup passes per task and
at least 20 ms per observation. The runner times all blocks in one process,
each at its own stack offset. Outside timing it checks that every lane count
returns the bits of the scalar code, and it reports a digest of the results
of each operation. The digests depend only on the operands and the
arithmetic, so two machines that report the same digests computed the same
products bit for bit.

The script pins itself to one CPU where the system allows it, which is
Linux. On a processor whose cores differ in speed, name a fast core with
--cpu. macOS has no pinning, and the run is left to the scheduler there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

try:
    from . import benchmark as real_benchmark
except ImportError:  # Support direct execution from this directory
    import benchmark as real_benchmark

OPERATIONS = (
    "real_single",
    "real_batch",
    "direct_batch",
    "cariow_cariowa_batch",
    "auto_batch",
    "complex_single",
    "complex_batch",
)
TITLES = {
    "real_single": "Single quasilinear products over R",
    "real_batch": "Batches of quasilinear products over R",
    "direct_batch": "Batches of direct products over R",
    "cariow_cariowa_batch": "Batches of Cariow-Cariowa products over R",
    "auto_batch": "Batches with the automatic algorithm over R",
    "complex_single": "Single quasilinear products over C",
    "complex_batch": "Batches of quasilinear products over C",
}


def cpu_description() -> str:
    """Return the processor model from whichever source the system has.

    Linux on x86 names it in /proc/cpuinfo, Linux on other processors through
    lscpu, and macOS through sysctl.
    """
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    for command, prefix in (
        (["lscpu"], "model name:"),
        (["sysctl", "-n", "machdep.cpu.brand_string"], ""),
    ):
        try:
            output = subprocess.run(
                command, capture_output=True, text=True, check=True
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
        names = [
            line[len(prefix) :].strip()
            for line in output.splitlines()
            if line.lower().startswith(prefix) and line[len(prefix) :].strip()
        ]
        if names:
            # A processor with two kinds of cores has a model name for each
            return ", ".join(dict.fromkeys(names))
    return platform.processor() or platform.machine() or "unknown CPU"


def summary(run: dict[str, Any]) -> dict[str, Any]:
    """Summarize each task per product and form the paired speedups.

    A speedup divides the scalar time of a block by the time of a lane count
    in the same block, so values above 1 favor the kernels.
    """
    values: dict[str, dict[int, list[float]]] = {}
    for o in sorted(run["observations"], key=lambda o: o["block"]):
        by_lanes = values.setdefault(o["operation"], {})
        by_lanes.setdefault(o["lanes"], []).append(o["elapsed_ns"] / o["products"])
    return {
        operation: {
            "ns_per_product": {
                str(lanes): real_benchmark.summarize(v) for lanes, v in by_lanes.items()
            },
            "speedup": {
                str(lanes): real_benchmark.paired_ratio(by_lanes[1], v)
                for lanes, v in by_lanes.items()
                if lanes != 1
            },
        }
        for operation, by_lanes in values.items()
    }


def results_digest(runs: list[dict[str, Any]]) -> str:
    """Hash the digests of every dimension and operation into one value."""
    digest = hashlib.sha256()
    for run in sorted(runs, key=lambda run: run["dimension"]):
        for operation in sorted(run["digests"]):
            digest.update(
                f"{run['dimension']} {run['trials']} {operation} "
                f"{run['digests'][operation]}\n".encode()
            )
    return digest.hexdigest()


def _speedup(stats: dict[str, Any], lanes: int) -> str:
    if str(lanes) not in stats["speedup"]:
        return ""
    ratio = stats["speedup"][str(lanes)]
    lo, hi = ratio["ci95"]
    if lo is None:
        return f"{ratio['geometric_mean']:.2f}"
    return f"{ratio['geometric_mean']:.2f} ({lo:.2f}-{hi:.2f})"


def report(path: Path, document: dict[str, Any]) -> None:
    configuration = document["configuration"]
    metadata = document["metadata"]
    lanes = [n for n in metadata["lanes"] if n != 1]
    lines = [
        "# SIMD kernel benchmark",
        "",
        f"Measured {configuration['trials']:,} real elements per dimension, "
        f"which are half as many complex ones, in {configuration['blocks']} "
        f"blocks at separate stack offsets, on {document['cpu']}.",
        "",
        f"The build selects {metadata['simd']} on this processor and was "
        f"compiled with {metadata['compiler']}. "
        + (
            "The kernels ran with "
            + ", ".join(str(n) for n in lanes)
            + (" lanes." if lanes != [1] else " lane.")
            if lanes
            else "It has no SIMD kernels, so only the scalar code ran."
        ),
        "",
        "Scalar times are means in ns per product. Speedups are paired "
        "geometric means with 95% Student-t intervals. Each divides the scalar "
        "time by the time of a lane count, so values above 1 favor the kernels.",
    ]
    for operation in OPERATIONS:
        rows = [
            (run["dimension"], run["summary"][operation])
            for run in document["runs"]
            if operation in run["summary"]
        ]
        if not rows:
            continue
        lines += [
            "",
            f"## {TITLES[operation]}",
            "",
            "| N | Scalar, ns | " + " | ".join(f"{n} lanes" for n in lanes) + " |",
            "|---:|---:|" + "---|" * len(lanes),
        ]
        for dimension, stats in rows:
            lines.append(
                f"| {dimension} | {stats['ns_per_product']['1']['mean']:.2f} | "
                + " | ".join(_speedup(stats, n) for n in lanes)
                + " |"
            )
    lines += [
        "",
        "## Results",
        "",
        "Outside timing, every lane count returned the bits of the scalar code "
        "for every operation at every dimension.",
        "",
        f"Results digest: `{document['results_digest']}`",
        "",
        "The digest covers the scalar results of every operation at every "
        "dimension. It depends only on the operands and the arithmetic, so a "
        "run with the same dimensions and elements on another machine reports "
        "the same digest exactly when it computed the same products bit for "
        "bit.",
        "",
        "Raw observations, the per-operation digests, the runner, and the "
        "build and source hashes are recorded in the adjacent JSON.",
        "",
    ]
    path.write_text("\n".join(lines))


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build-metadata", type=Path)
    parser.add_argument("--dimensions", default="16,32,64,128,256,512,1024,2048,4096")
    parser.add_argument(
        "--trials", type=int, default=256, help="real elements in the corpus"
    )
    parser.add_argument("--blocks", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--min-time-ms", type=float, default=20)
    parser.add_argument("--cpu", type=int)
    parser.add_argument(
        "--max-direct-dimension",
        type=int,
        default=1024,
        help="largest dimension at which direct batches are timed",
    )
    parser.add_argument("--subprocess-timeout", type=float, default=3600)
    args = parser.parse_args(argv)
    if args.output.suffix == ".md":
        parser.error("output and Markdown report paths must differ")
    if (
        args.trials < 16
        or args.trials % 16
        or args.blocks < 2
        or args.warmup < 0
        or args.max_direct_dimension < 1
        or not math.isfinite(args.min_time_ms)
        or args.min_time_ms < 0
        or not math.isfinite(args.subprocess_timeout)
        or args.subprocess_timeout <= 0
    ):
        parser.error(
            "trials must be a positive multiple of 16, which fills the lanes "
            "over R and over C, and at least two blocks are required"
        )
    try:
        args.dimension_list = sorted({int(v) for v in args.dimensions.split(",")})
    except ValueError:
        parser.error("dimensions must be integers")
    if any(n < 1 or n & (n - 1) for n in args.dimension_list):
        parser.error("dimensions must be positive powers of two")
    for path in (
        args.output,
        args.output.with_suffix(".md"),
        args.output.with_name(args.output.stem + ".partial.json"),
    ):
        if path.exists():
            parser.error(f"refusing to overwrite {path}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    if args.cpu is None and hasattr(os, "sched_getaffinity"):
        args.cpu = min(os.sched_getaffinity(0))
    if args.cpu is not None:
        if not hasattr(os, "sched_setaffinity"):
            raise ValueError("CPU affinity is unavailable on this platform")
        os.sched_setaffinity(0, {args.cpu})
    args.runner = args.runner.resolve()
    metadata = real_benchmark.run_json([str(args.runner), "--metadata"])
    if metadata.get("schema") != "fastcd-simd-1":
        raise ValueError("runner must name fastcd_simd_benchmark")
    root = Path(__file__).resolve().parents[1]
    document: dict[str, Any] = {
        "schema": "fastcd-simd-report-1",
        "cpu": cpu_description(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "configuration": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "git": real_benchmark.git_state(root),
        "metadata": metadata,
        "provenance": real_benchmark.provenance(args),
        "cpu_state_before": real_benchmark.cpu_state(args.cpu),
        "runs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.stem + ".partial.json")
    for n in args.dimension_list:
        print(f"N={n}: verifying and timing", flush=True)
        start = time.monotonic()
        run = real_benchmark.run_json(
            [
                str(args.runner),
                "--dimension",
                str(n),
                "--trials",
                str(args.trials),
                "--blocks",
                str(args.blocks),
                "--warmup",
                str(args.warmup),
                "--min-time-ms",
                f"{args.min_time_ms:g}",
                "--max-direct-dimension",
                str(args.max_direct_dimension),
            ],
            args.subprocess_timeout,
        )
        if run.get("agreement") is not True:
            raise RuntimeError("runner did not compare the lane counts")
        run.update({"summary": summary(run), "wall_seconds": time.monotonic() - start})
        document["runs"].append(run)
        partial.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    document["results_digest"] = results_digest(document["runs"])
    document["cpu_state_after"] = real_benchmark.cpu_state(args.cpu)
    if real_benchmark.provenance(args) != document["provenance"]:
        raise ValueError("build changed during the run; discard timings")
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    report(args.output.with_suffix(".md"), document)
    partial.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
