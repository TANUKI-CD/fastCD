#!/usr/bin/env python3
"""Benchmark direct and quasilinear multiplication over C and odd finite fields.

For each field and dimension, a cell, the script writes, or reuses, a
deterministic corpus of operand pairs and runs the C runner
fastcd_domains_benchmark once. The runner verifies every pair outside timing
and then times the two algorithms in each mode of --modes, in balanced blocks
within that one process, each block at its own stack offset; with --baseline,
it also times the complex product formed from three real quasilinear products.
The script summarizes the blocks as benchmark.py does and writes a JSON result
and a Markdown table.

By default a cell has 10,000 pairs and 24 blocks, with two warmup passes per
task and at least 20 ms per observation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from . import benchmark as real_benchmark
except ImportError:  # Support direct execution from this directory
    import benchmark as real_benchmark

DEFAULT_FIELDS = "3:1,5:1,13:1,3:5,5:2,13:5,65521:1,65521:2,2147483647:1,0:2"

layout = real_benchmark.report


def corpus(
    path: Path, p: int, d: int, n: int, trials: int, seed: int
) -> dict[str, Any]:
    """Write x then y in native canonical format, with a manifest of both.

    An existing corpus with a manifest is reused when the two agree with each
    other and with this configuration; otherwise ValueError is raised.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(np.uint32 if p else np.complex128)
    entropy = [seed, p, d, n, trials]
    config = {
        "char": p,
        "deg": d,
        "dimension": n,
        "trials": trials,
        "seed": entropy,
        "dtype": dtype.str,
        "generator": "PCG64",
    }
    manifest_path = path.with_suffix(".json")
    if path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest["config"] != config
            or manifest["sha256"] != real_benchmark.sha256_file(path)
            or path.stat().st_size != 2 * trials * n * (d * 4 if p else 16)
        ):
            raise ValueError(f"existing corpus or manifest differs: {path}")
        return manifest
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
    with path.open("wb") as output:
        for _ in range(2):
            if p:
                values = rng.integers(0, p, (trials, n, d), dtype=np.uint32)
            else:
                values = rng.standard_normal((trials, n)) + 1j * rng.standard_normal(
                    (trials, n)
                )
            np.asarray(values, dtype=dtype).tofile(output)
    manifest = {
        "config": config,
        "sha256": real_benchmark.sha256_file(path),
        "bytes": path.stat().st_size,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def summary(run: dict[str, Any]) -> dict[str, Any]:
    """Summarize paired blocks separately by mode and algorithm."""
    result: dict[str, Any] = {}
    for mode in ("single", "batch"):
        observations = [o for o in run["observations"] if o["mode"] == mode]
        if not observations:
            continue
        names = sorted({o["algorithm"] for o in observations})
        values = {
            a: [
                o["elapsed_ns"] / o["operations"]
                for o in observations
                if o["algorithm"] == a
            ]
            for a in names
        }
        result[mode] = {
            "ns_per_product": {
                a: real_benchmark.summarize(v) for a, v in values.items()
            },
            "ratios_to_quasilinear": {
                a: real_benchmark.paired_ratio(v, values["quasilinear"])
                for a, v in values.items()
                if a != "quasilinear"
            },
        }
    return result


def report(path: Path, document: dict[str, Any]) -> None:
    """Write the report of a run of the domains protocol."""
    configuration = document["configuration"]
    runs = document["runs"]
    fields = list(dict.fromkeys(layout.field(run["char"], run["deg"]) for run in runs))
    dimensions = sorted({run["dimension"] for run in runs})
    cell = "field and dimension"
    lines = ["# Multiplication over complex coefficients and finite fields", "", *layout.paragraph(
        "Over the complex numbers and over finite fields, fastCD multiplies with the direct",
        "and the quasilinear algorithm, and it selects direct multiplication through dimension",
        "4 and the quasilinear algorithm above it. This report times both algorithms in each",
        "field at each dimension, to show where the quasilinear algorithm becomes the faster",
        "on the machine specified in this report. `docs/benchmark.md` describes the method in",
        "full and interprets the archived run."),
        "## The run", "", *layout.facts([
            ("Processor", layout.processor(document["cpu"], None, configuration["cpu"])),
            ("Multiplication kernels over C", layout.kernels(document.get("metadata") or {})),
            ("Source", layout.source(document.get("git"))),
            ("Fields", ", ".join(fields)),
            ("Dimensions", ", ".join(map(str, dimensions))),
            ("Corpus", f"{layout.count(configuration['trials'], 'operand pairs')} per {cell}, "
                       f"seed {configuration['seed']}"),
            ("Blocks", f"{configuration['blocks']} per {cell}"),
        ]),
        "## Reading the table", "", *layout.paragraph(
            "A row is one field at one dimension in one mode: in batch mode an observation",
            "makes one batch call for the whole corpus, and in single mode it makes one call",
            "for each pair. `F(p^d)` is the field with `p^d` elements, and the JSON file",
            "records the polynomial that defines each extension."),
        *layout.paragraph(
            "A block takes one observation of each algorithm in each mode, at its own stack",
            "offset, and a time is the mean over the blocks in ns per product. The last column",
            "divides the time of direct multiplication by that of the quasilinear algorithm",
            "within each block and gives the geometric mean of these ratios with its 95%",
            "Student-t interval, so a value above 1 means that quasilinear was the faster."),
        "## Times", "",
        "| Field | N | Mode | Direct | Quasilinear | Direct / quasilinear |",
        "|:---|---:|:---|---:|---:|:---|"]
    for run in runs:
        for mode, stats in run["summary"].items():
            means = stats["ns_per_product"]
            lines.append(
                f"| {layout.field(run['char'], run['deg'])} | {run['dimension']} | {mode} | "
                f"{means['direct']['mean']:.2f} | {means['quasilinear']['mean']:.2f} | "
                f"{layout.ratio(stats['ratios_to_quasilinear']['direct'])} |")
    lines.append("")
    lines += layout.backends(runs, "backend", "each finite-field row")
    if configuration.get("baseline"):
        lines += ["## Three real products", "", *layout.paragraph(
            "A complex product can also be formed from three real quasilinear products, and",
            "the runner timed that construction as a third task. The last column divides its",
            "time by the time of the quasilinear product over C within each block, so a value",
            "above 1 means that the product over C was the faster."),
            "| N | Mode | Three real products | Three real / quasilinear |",
            "|---:|:---|---:|:---|"]
        for run in runs:
            for mode, stats in run["summary"].items():
                if "three_real" in stats["ns_per_product"]:
                    lines.append(
                        f"| {run['dimension']} | {mode} | "
                        f"{stats['ns_per_product']['three_real']['mean']:.2f} | "
                        f"{layout.ratio(stats['ratios_to_quasilinear']['three_real'])} |")
        lines.append("")
    finite = any(run["char"] for run in runs)
    complex_runs = any(not run["char"] for run in runs)
    lines += ["## Verification", "", *layout.paragraph(
        "Before timing, the runner computed every product of every corpus with both",
        "algorithms in both modes and compared it with a schoolbook evaluation that shares no",
        "code with the library.",
        "Over a finite field the comparison is exact." if finite else "",
        "Over C the reference accumulates in `long double`, and a product passes when its"
        " error is within a bound scaled by the norms of the operands." if complex_runs else "",
        "Every product passed.")]
    lines += layout.recorded(
        "every observation", "the settings of the run", "the modulus and the backend of every cell",
        "the hashes of the corpora, the runner, and every source file", "the build record")
    path.write_text("\n".join(lines))


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True, help="the fastcd_domains_benchmark executable")
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write; the Markdown report is written beside it")
    parser.add_argument("--build-metadata", type=Path, help="build record of the runner (default: the one beside the runner)")
    parser.add_argument(
        "--corpora", type=Path, default=Path("benchmark-corpora/domains"),
        help="directory for the operand corpora",
    )
    parser.add_argument("--fields", default=DEFAULT_FIELDS, help="comma-separated char:deg pairs, where C is 0:2")
    parser.add_argument("--dimensions", default="2,4,8,16,32,64,128,256,512,1024", help="comma-separated powers of two")
    parser.add_argument("--trials", type=int, default=10000, help="operand pairs per cell")
    parser.add_argument("--blocks", type=int, default=24, help="timing blocks per cell")
    parser.add_argument("--warmup", type=int, default=2, help="untimed corpus passes before each observation")
    parser.add_argument("--min-time-ms", type=float, default=20, help="minimum duration of one observation, in ms")
    parser.add_argument("--seed", type=int, default=20261103, help="seed of the corpora")
    parser.add_argument("--cpu", type=int, help="logical CPU to pin to (Linux; default: the first allowed CPU of the highest maximum frequency)")
    parser.add_argument("--modes", default="batch,single", help="comma-separated subset of batch,single")
    parser.add_argument("--subprocess-timeout", type=float, default=3600, help="seconds allowed for one run of the runner")
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="also measure the three-real-product baseline (complex fields only)",
    )
    args = parser.parse_args(argv)
    if args.output.suffix.lower() == ".md":
        parser.error("output and Markdown report paths must differ")
    if (
        args.trials < 1
        or args.blocks < 2
        or args.warmup < 0
        or not math.isfinite(args.min_time_ms)
        or args.min_time_ms < 0
        or args.seed < 0
        or not math.isfinite(args.subprocess_timeout)
        or args.subprocess_timeout <= 0
    ):
        parser.error("positive trials and a balanced block count are required")
    try:
        args.dimension_list = sorted({int(v) for v in args.dimensions.split(",")})
        args.field_pairs = [
            tuple(map(int, v.split(":"))) for v in args.fields.split(",")
        ]
    except ValueError:
        parser.error("dimensions must be integers and fields must be char:deg pairs")
    if any(n < 1 or n & (n - 1) for n in args.dimension_list):
        parser.error("dimensions must be positive powers of two")
    if any(
        len(f) != 2
        or f[0] < 0
        or f[1] < 1
        or f[1] > 12
        or (f[0] == 0 and f[1] != 2)
        or (f[0] and (f[0] < 3 or f[0] > 2147483647 or f[0] % 2 == 0))
        for f in args.field_pairs
    ):
        parser.error("fields are char:deg pairs (C is 0:2)")
    modes = args.modes.split(",")
    if any(mode not in ("single", "batch") for mode in modes):
        parser.error("modes must be a comma-separated subset of batch,single")
    args.modes = tuple(m for m in ("batch", "single") if m in modes)
    if args.blocks % ((3 if args.baseline else 2) * len(args.modes)):
        parser.error("the block count must be a multiple of the number of tasks, which is one for "
                     "each algorithm in each mode")
    if args.baseline and any(p for p, _ in args.field_pairs):
        parser.error(
            "--baseline requires --fields 0:2; finite comparisons use the flint protocol"
        )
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
    root = Path(__file__).resolve().parents[1]
    document = {
        "schema": "fastcd-domains-report-1",
        "cpu": real_benchmark.cpu_name(args.cpu),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "configuration": vars(args).copy(),
        "git": real_benchmark.git_state(root),
        "metadata": metadata,
        "provenance": real_benchmark.provenance(args),
        "cpu_state_before": real_benchmark.cpu_state(args.cpu),
        "runs": [],
    }
    document["configuration"] = {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.stem + ".partial.json")
    for p, d in args.field_pairs:
        for n in args.dimension_list:
            path = args.corpora / f"p{p}-d{d}-n{n}-t{args.trials}-s{args.seed}.bin"
            manifest = corpus(path, p, d, n, args.trials, args.seed)
            print(f"char={p}, deg={d}, N={n}: verifying and timing", flush=True)
            start = time.monotonic()
            command = [
                str(args.runner),
                "--corpus",
                str(path.resolve()),
                "--char",
                str(p),
                "--deg",
                str(d),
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
                "--mode",
                "both" if len(args.modes) == 2 else args.modes[0],
                "--baseline",
                str(int(args.baseline)),
            ]
            run = real_benchmark.run_json(command, args.subprocess_timeout)
            if run["verified"] != args.trials:
                raise RuntimeError("runner did not verify the complete corpus")
            run.update(
                {
                    "summary": summary(run),
                    "corpus": manifest,
                    "wall_seconds": time.monotonic() - start,
                }
            )
            document["runs"].append(run)
            partial.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    document["cpu_state_after"] = real_benchmark.cpu_state(args.cpu)
    if real_benchmark.provenance(args) != document["provenance"]:
        raise ValueError("build changed during the run; discard timings")
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    report(args.output.with_suffix(".md"), document)
    partial.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
