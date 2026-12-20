#!/usr/bin/env python3
"""Compare fastCD's finite-field multiplication with FLINT's.

FLINT (Fast Library for Number Theory) is an independent exact-arithmetic C
library. For each finite field, the script writes, or reuses, a corpus of
operands and runs the C runner fastcd_flint_benchmark once per workload and
dimension, which verifies both backends and times them in blocks whose first
backend alternates. The scalar workload multiplies field elements with the
public field multiplication of fastCD and of FLINT. The cd workload multiplies
Cayley-Dickson elements with fastcd_ff_cd_mul and, since FLINT has no
Cayley-Dickson multiplication, with fastCD's quasilinear schedule
instantiated on FLINT's field arithmetic. Both backends use the same operands
and defining polynomial, and the two workloads of --workloads are reported
separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from . import benchmark as common
    from . import domains
except ImportError:
    import benchmark as common
    import domains

DEFAULT_FIELDS = ",".join(
    f for f in domains.DEFAULT_FIELDS.split(",") if not f.startswith("0:")
)

layout = common.report


def parse_fields(text: str) -> list[tuple[int, int]]:
    """Reject invalid fields before producing a corpus or starting a run."""
    try:
        fields = [tuple(map(int, f.split(":"))) for f in text.split(",")]
    except ValueError as error:
        raise ValueError("fields must be comma-separated char:deg pairs") from error
    for field in fields:
        if len(field) != 2:
            raise ValueError("fields must be comma-separated char:deg pairs")
        p, d = field
        if not 3 <= p <= 2147483647 or p % 2 == 0 or not 1 <= d <= 12:
            raise ValueError(
                "FLINT fields require an odd prime <= 2147483647 and deg 1..12"
            )
        if any(p % divisor == 0 for divisor in range(3, math.isqrt(p) + 1, 2)):
            raise ValueError(f"characteristic {p} is not prime")
    if len(fields) != len(set(fields)):
        raise ValueError("fields must not contain duplicates")
    return [(p, d) for p, d in fields]


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True, help="the fastcd_flint_benchmark executable")
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write; the Markdown report is written beside it")
    parser.add_argument("--build-metadata", type=Path, help="build record of the runner (default: the one beside the runner)")
    parser.add_argument("--corpora", type=Path, default=Path("benchmark-corpora/flint"),
                        help="directory for the operand corpora")
    parser.add_argument("--fields", default=DEFAULT_FIELDS, help="comma-separated char:deg pairs, where C is 0:2")
    parser.add_argument("--dimensions", default="2,4,8,16,32,64,128,256,512,1024", help="comma-separated powers of two")
    parser.add_argument(
        "--workloads", default="scalar,cd", help="comma-separated subset of scalar,cd (default: both)"
    )
    parser.add_argument("--trials", type=int, default=10000, help="operand pairs per cell")
    parser.add_argument("--blocks", type=int, default=24, help="timing blocks per cell")
    parser.add_argument("--warmup", type=int, default=2, help="untimed corpus passes before each observation")
    parser.add_argument("--min-time-ms", type=float, default=20, help="minimum duration of one observation, in ms")
    parser.add_argument("--seed", type=int, default=20261104, help="seed of the corpora")
    parser.add_argument("--cpu", type=int, help="logical CPU to pin to (Linux; default: the first allowed CPU of the highest maximum frequency)")
    parser.add_argument("--subprocess-timeout", type=float, default=3600, help="seconds allowed for one run of the runner")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() == ".md":
        parser.error("output and Markdown report paths must differ")
    if (
        args.trials < 1
        or args.blocks < 2
        or args.blocks % 2
        or args.warmup < 0
        or not math.isfinite(args.min_time_ms)
        or args.min_time_ms < 0
        or args.seed < 0
        or not math.isfinite(args.subprocess_timeout)
        or args.subprocess_timeout <= 0
    ):
        parser.error(
            "use positive trials and a positive timeout, an even positive block count, and "
            "nonnegative warmup and minimum time"
        )
    try:
        args.field_pairs = parse_fields(args.fields)
        args.dimension_list = sorted({int(n) for n in args.dimensions.split(",")})
        if any(n < 1 or n > 1024 or n & (n - 1) for n in args.dimension_list):
            raise ValueError("dimensions must be powers of two from 1 through 1024")
        workloads = args.workloads.split(",")
        if any(w not in ("scalar", "cd") for w in workloads):
            raise ValueError("workloads must be a comma-separated subset of scalar,cd")
        args.workloads = tuple(w for w in ("scalar", "cd") if w in workloads)
    except ValueError as error:
        parser.error(str(error))
    return args


def dependency_files(runner: Path) -> dict[str, str]:
    """Hash resolved shared libraries when the platform exposes their paths."""
    command = (
        ["otool", "-L", str(runner)]
        if sys.platform == "darwin"
        else ["ldd", str(runner)]
    )
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return {}
    files = {}
    for line in result.stdout.splitlines():
        words = line.strip().split()
        candidates = words[2:3] if len(words) > 2 and words[1] == "=>" else words[:1]
        for word in candidates:
            path = Path(word)
            if (
                path.is_absolute()
                and path.is_file()
                and path.resolve() != runner.resolve()
            ):
                files[str(path.resolve())] = common.sha256_file(path)
    return dict(sorted(files.items()))


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Bind the runner, its configured FLINT, and the loaded library files."""
    for path in (
        args.output,
        args.output.with_suffix(".md"),
        args.output.with_name(args.output.stem + ".partial.json"),
    ):
        if path.exists():
            raise ValueError(f"refusing to overwrite {path}")
    args.runner = args.runner.resolve()
    if args.build_metadata is None:
        candidates = list(args.runner.parent.glob("fastcd-flint-build-*.txt"))
        if len(candidates) != 1:
            raise ValueError(
                "rebuild with FASTCD_BUILD_FLINT_BENCHMARK=ON; supply --build-metadata if needed"
            )
        args.build_metadata = candidates[0]
    metadata = common.run_json(
        [str(args.runner), "--metadata"], args.subprocess_timeout
    )
    if metadata.get("schema") != "fastcd-flint-1":
        raise ValueError("--runner must name fastcd_flint_benchmark")
    if metadata["flint_compile_version"] != metadata["flint_runtime_version"]:
        raise ValueError(
            "the runner was compiled with one FLINT version and loads another; rebuild it "
            "against the installed FLINT"
        )
    identity = common.provenance(args)
    record = dict(
        line.split("=", 1)
        for line in identity["build_record"].splitlines()
        if "=" in line
    )
    library = Path(record["flint_library"])
    if common.sha256_file(library) != record["flint_library_sha256"]:
        raise ValueError(
            "FLINT library changed since configuration; rebuild the runner"
        )
    headers = Path(record["flint_include"]) / "flint"
    digest = hashlib.sha256(
        "".join(
            f"{common.sha256_file(h)}  {h.name}\n" for h in sorted(headers.glob("*.h"))
        ).encode()
    ).hexdigest()
    if digest != record["flint_headers_sha256"]:
        raise ValueError(
            "FLINT headers changed since configuration; rebuild the runner"
        )
    dependencies = dependency_files(args.runner)
    if any(
        "libflint" in Path(name).name and checksum != record["flint_library_sha256"]
        for name, checksum in dependencies.items()
    ):
        raise ValueError("loaded FLINT library differs from the configured library")
    return {
        "metadata": metadata,
        "provenance": identity,
        "runtime_dependencies_sha256": dependencies,
    }


def summarize(run: dict[str, Any], blocks: int) -> dict[str, Any]:
    """Pair by block identity, checking verification and identical workloads."""
    values: dict[str, list[float]] = {}
    all_checksums = set()
    for backend in ("fastcd", "flint"):
        samples = sorted(
            (o for o in run["observations"] if o["backend"] == backend),
            key=lambda o: o["block"],
        )
        if [o["block"] for o in samples] != list(range(blocks)):
            raise ValueError("missing or duplicate paired observation blocks")
        if any(
            o["verified_pairs"] != run["trials"]
            or o["passes"] != run["passes"]
            or o["operations"] != run["trials"] * run["passes"]
            or o["elapsed_ns"] <= 0
            for o in samples
        ):
            raise ValueError("unverified or unmatched timed corpus replay")
        all_checksums.update(o["checksum"] for o in samples)
        values[backend] = [o["elapsed_ns"] / o["operations"] for o in samples]
    if len(run["observations"]) != 2 * blocks or len(all_checksums) != 1:
        raise ValueError("backend checksums or observation counts differ")
    if run["verified"] != run["trials"]:
        raise ValueError("runner did not independently verify the full corpus")
    return {
        "ns_per_product": {b: common.summarize(v) for b, v in values.items()},
        "flint_over_fastcd": common.paired_ratio(values["flint"], values["fastcd"]),
    }


def report(path: Path, document: dict[str, Any]) -> None:
    """Write the report of a run of the FLINT protocol."""
    metadata = document["metadata"]
    configuration = document["configuration"]
    runs = document["runs"]
    fields = list(dict.fromkeys(layout.field(run["char"], run["deg"]) for run in runs))
    dimensions = sorted({run["dimension"] for run in runs if run["kind"] == "cd"})
    lines = ["# Finite-field arithmetic against FLINT", "", *layout.paragraph(
        "FLINT (Fast Library for Number Theory) is an independent C library for exact",
        "arithmetic, and it is the kind of mature library on which fastCD could have built",
        "its products over finite fields. fastCD instead has a finite-field kernel of its",
        "own, and this report gives the measurement behind that choice, timing the same work",
        "with fastCD's kernel and with FLINT's field arithmetic. It describes these two",
        "implementations on the machine specified in this report and is not a comparison of",
        "the libraries in general. `docs/benchmark.md` describes the method in full and",
        "interprets the archived run."),
        "## The run", "", *layout.facts([
            ("Processor", layout.processor(document["cpu"], None, configuration["cpu"])),
            ("FLINT", f"{metadata['flint_runtime_version']}, one thread"),
            ("Source", layout.source(document.get("git"))),
            ("Fields", ", ".join(fields)),
            ("Dimensions", ", ".join(map(str, dimensions)) if dimensions else None),
            ("Corpus", f"{layout.count(configuration['trials'], 'operand pairs')} per cell, seed "
                       f"{configuration['seed']}"),
            ("Blocks", f"{configuration['blocks']} per cell"),
        ]),
        "## The two workloads", "", *layout.paragraph(
            "The *field* workload multiplies two field elements, and a cell of it is one",
            "field. fastCD's side is `fastcd_ff_field_mul`, and FLINT's side is `nmod_mul` in",
            "a prime field and `fq_nmod_mul` in an extension, on the same defining polynomial."),
        *layout.paragraph(
            "The *Cayley-Dickson* workload multiplies two elements of dimension `N` over the",
            "field, and a cell of it is one field at one dimension. fastCD's side is `fastcd_ff_cd_mul`. FLINT has no Cayley-Dickson product, so",
            "its side is fastCD's own quasilinear schedule with every field operation carried",
            "out by FLINT, which makes the two sides perform the same field operations and",
            "differ in the arithmetic underneath and in how the elements are stored."),
        "## Reading the tables", "", *layout.paragraph(
            "Both sides multiply the same operands for the same number of passes over the",
            "corpus, in blocks that time one side and then the other, the first side",
            "alternating from block to block and each block running at its own stack offset.",
            "Setup, the conversion of the operands to FLINT's types, and allocation are outside",
            "the timers, and everything a FLINT call does internally is inside them."),
        *layout.paragraph(
            "A time is the mean over the blocks in ns per product, where a product is one field",
            "multiplication in the first table and one Cayley-Dickson product in the second.",
            "The last column divides FLINT's time by fastCD's within each block and gives the geometric mean of these",
            "ratios with its 95% Student-t interval, so a value above 1 means that fastCD was",
            "the faster.")]
    for kind, title in (("scalar", "Field multiplication"), ("cd", "Cayley-Dickson products")):
        selected = [run for run in runs if run["kind"] == kind]
        if not selected:
            continue
        # One field multiplication has no dimension
        size = kind == "cd"
        lines += [f"## {title}", "",
                  "| Field | " + ("N | " if size else "") + "fastCD | FLINT | FLINT / fastCD |",
                  "|:---|" + ("---:|" if size else "") + "---:|---:|:---|"]
        for run in selected:
            means = run["summary"]["ns_per_product"]
            lines.append(
                f"| {layout.field(run['char'], run['deg'])} | "
                + (f"{run['dimension']} | " if size else "")
                + f"{means['fastcd']['mean']:.2f} | {means['flint']['mean']:.2f} | "
                f"{layout.ratio(run['summary']['flint_over_fastcd'])} |")
        lines.append("")
    lines += layout.backends(runs, "fastcd_backend", "each row of Cayley-Dickson products")
    lines += ["## Verification", "", *layout.paragraph(
        "The runner computed a reference for every operand pair with schoolbook arithmetic on",
        "ordinary remainders, which shares no code with fastCD or with FLINT. After every",
        "observation it compared the output of the last pass with the reference, exactly, and",
        "both sides passed in every observation.")]
    lines += layout.recorded(
        "every observation", "the settings of the run", "the modulus and the backend of every cell",
        "the versions and the hash of the FLINT library",
        "the hashes of the corpora, the runner, and every source file", "the build record")
    path.write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    identity = preflight(args)
    if args.cpu is None:
        args.cpu = common.default_cpu()
    if args.cpu is not None:
        if not hasattr(os, "sched_setaffinity"):
            raise ValueError("CPU affinity is unavailable on this platform")
        os.sched_setaffinity(0, {args.cpu})
    document: dict[str, Any] = {
        "schema": "fastcd-flint-report-1",
        "status": "incomplete",
        "cpu": common.cpu_name(args.cpu),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "git": common.git_state(Path(__file__).resolve().parents[1]),
        "configuration": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        **identity,
        "cpu_state_before": common.cpu_state(args.cpu),
        "runs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.stem + ".partial.json")
    partial.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    for p, d in args.field_pairs:
        for kind in args.workloads:
            dimensions = [1] if kind == "scalar" else args.dimension_list
            for n in dimensions:
                path = args.corpora / f"p{p}-d{d}-n{n}-t{args.trials}-s{args.seed}.bin"
                manifest = domains.corpus(path, p, d, n, args.trials, args.seed)
                print(f"FLINT {kind}: char={p}, deg={d}, N={n}", flush=True)
                command = [
                    str(args.runner),
                    "--corpus",
                    str(path.resolve()),
                    "--kind",
                    kind,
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
                    "--seed",
                    str(args.seed),
                ]
                started = time.monotonic()
                run = common.run_json(command, args.subprocess_timeout)
                run.update(
                    {
                        "summary": summarize(run, args.blocks),
                        "corpus": manifest,
                        "wall_seconds": time.monotonic() - started,
                    }
                )
                document["runs"].append(run)
                partial.write_text(
                    json.dumps(document, indent=2, allow_nan=False) + "\n"
                )
    # Reject the run if the executable, source, build record, or dependencies
    # changed while observations were collected
    if (
        common.provenance(args) != identity["provenance"]
        or dependency_files(args.runner) != identity["runtime_dependencies_sha256"]
    ):
        raise ValueError(
            "build or runtime dependencies changed during the run; discard timings"
        )
    document.update({"status": "ok", "cpu_state_after": common.cpu_state(args.cpu)})
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    report(args.output.with_suffix(".md"), document)
    partial.unlink()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
