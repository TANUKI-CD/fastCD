#!/usr/bin/env python3
"""Benchmark the SIMD kernels of multiplication against the scalar code.

For each dimension the script runs the C runner fastcd_simd_benchmark once.
The runner multiplies one corpus of generated elements with every operation
that the kernels serve: single quasilinear products, batches with the
quasilinear, direct, Cariow-Cariowa, and automatic algorithms, and single
products and batches over C. It times each operation with the scalar code and
with every lane count that the processor runs, 2 with SSE2 or AArch64 SIMD, 4
with AVX2, and 8 with AVX-512, selecting each in turn, in balanced blocks
within one process, each block at its own stack offset.

By default a corpus has 256 real elements, which are also 128 complex ones,
and a dimension has 24 blocks, with two warmup passes for each operation and
lane count and at least 20 ms per observation.

Outside timing the runner checks that every lane count returns the bits of
the scalar code and reports a digest of the scalar results of each
operation, which the script combines into one results digest. The digests
depend only on the operands and the arithmetic, so two machines that report
the same digests computed the same products bit for bit. The script writes
the observations and their summaries to the JSON file --output and a
Markdown report beside it.

Where the system supports it, as Linux does, the script pins itself to one
CPU, by default the first one it may use among those with the highest
maximum frequency, so that on a processor whose cores differ in speed it
measures a fast core; the report names the model of that core. Elsewhere,
as on macOS, the run is left to the scheduler and --cpu is an error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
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

layout = real_benchmark.report


def summary(run: dict[str, Any]) -> dict[str, Any]:
    """Summarize the time per product of each operation at each lane count.

    The speedup of a lane count is the geometric mean, over blocks, of the
    scalar time divided by its time in the same block, so values above 1
    favor the kernels.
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


def speedup(stats: dict[str, Any], lanes: int) -> str:
    """Render the speedup of one lane count over the scalar code, if it ran."""
    if str(lanes) not in stats["speedup"]:
        return ""
    return layout.ratio(stats["speedup"][str(lanes)], 2)


def report(path: Path, document: dict[str, Any]) -> None:
    """Write the report of a run of the SIMD protocol."""
    configuration = document["configuration"]
    metadata = document["metadata"]
    lanes = [n for n in metadata["lanes"] if n != 1]
    timed = ", ".join(["1 (scalar)", *map(str, lanes)])
    lines = ["# SIMD kernels of multiplication", "", *layout.paragraph(
        "fastCD has SIMD kernels of real and complex multiplication that carry several",
        "independent computations in the lanes of each instruction, 2 with SSE2 or AArch64",
        "SIMD, 4 with AVX2, and 8 with AVX-512, and every lane count returns the bits of the",
        "scalar code. This report measures what the kernels gain on the machine specified in",
        "this report, timing each operation that they serve with the scalar code and with",
        "every lane count that the processor runs, and it records a digest of the results",
        "that other machines can be compared with."),
        "## The run", "", *layout.facts([
            ("Processor", layout.processor(document["cpu"], document.get("machine"),
                                           configuration["cpu"])),
            ("Compiler", str(metadata["compiler"])),
            ("Kernels selected", layout.kernels({"simd": metadata["simd"],
                                                  "simd_lanes": max(metadata["lanes"])})),
            ("Lane counts timed", timed),
            ("Source", layout.source(document.get("git"))),
            ("Corpus", f"{layout.count(configuration['trials'], 'real elements')} per "
                       f"dimension, which are also {configuration['trials'] // 2:,} complex "
                       "ones"),
            ("Blocks", f"{configuration['blocks']} per dimension"),
        ]),
        "## Reading the tables", "", *layout.paragraph(
            "Each section below is one *operation*, a kind of call that the kernels serve: a",
            "single product or a batch, over R or over C, with one algorithm. A single product",
            "runs its own arithmetic in the lanes, while a batch puts one product in each",
            "lane."),
        *layout.paragraph(
            "A block takes one observation of every operation at every lane count, at its own",
            "stack offset. The scalar time is the mean over the blocks in ns per product.",
            *(["Each speedup divides the scalar time by the time of a lane count within each",
               "block and gives the geometric mean with its 95% Student-t interval, so a value",
               "above 1 means that the kernels were the faster. At a dimension below the",
               "smallest that a kernel serves, every lane count runs the scalar code and the",
               "speedup is 1."] if lanes else
              ["The build has no SIMD kernels, so the tables give the scalar times alone."]))]
    for operation in OPERATIONS:
        rows = [(run["dimension"], run["summary"][operation]) for run in document["runs"]
                if operation in run["summary"]]
        if not rows:
            continue
        lines += [f"## {TITLES[operation]}", "",
                  " | ".join(["| N", "Scalar, ns", *(f"{n} lanes" for n in lanes)]) + " |",
                  "|---:|---:|" + ":---|" * len(lanes)]
        for dimension, stats in rows:
            cells = [str(dimension), f"{stats['ns_per_product']['1']['mean']:.2f}",
                     *(speedup(stats, n) for n in lanes)]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Results", "", *layout.paragraph(
        "Outside the timers, the runner compared the output of every lane count with the",
        "output of the scalar code, for every operation at every dimension, and all of them",
        "were identical bit for bit."),
        f"Results digest: `{document['results_digest']}`", "", *layout.paragraph(
        "The digest is a SHA-256 over the scalar results of every operation at every",
        "dimension. It depends only on the operands and the arithmetic, so a run with the same",
        "dimensions and corpus size on another machine reports the same digest exactly when it",
        "computed the same products bit for bit.")]
    lines += layout.recorded(
        "every observation", "the digest of each operation at each dimension",
        "the settings of the run", "the hashes of the runner and of every source file",
        "the build record")
    path.write_text("\n".join(lines))


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runner", type=Path, required=True, help="the fastcd_simd_benchmark executable")
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write; the Markdown report is written beside it")
    parser.add_argument("--build-metadata", type=Path, help="build record of the runner (default: the one beside the runner)")
    parser.add_argument("--dimensions", default="16,32,64,128,256,512,1024,2048,4096", help="comma-separated powers of two")
    parser.add_argument(
        "--trials", type=int, default=256, help="real elements in the corpus"
    )
    parser.add_argument("--blocks", type=int, default=24, help="timing blocks per dimension")
    parser.add_argument("--warmup", type=int, default=2, help="untimed corpus passes before each observation")
    parser.add_argument("--min-time-ms", type=float, default=20, help="minimum duration of one observation, in ms")
    parser.add_argument("--cpu", type=int, help="logical CPU to pin to (Linux; default: the first allowed CPU of the highest maximum frequency)")
    parser.add_argument(
        "--max-direct-dimension",
        type=int,
        default=1024,
        help="largest dimension at which direct batches are timed",
    )
    parser.add_argument("--subprocess-timeout", type=float, default=3600, help="seconds allowed for one run of the runner")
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
    if args.cpu is None:
        args.cpu = real_benchmark.default_cpu()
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
        "cpu": real_benchmark.cpu_name(args.cpu),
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
