#!/usr/bin/env python3
"""Compare fastCD with two other Cayley-Dickson libraries in speed and error.

The script measures real multiplication in three libraries on the same
operand pairs. Kyosu is a C++ library whose elements have their dimension as
a template parameter and whose product evaluates the doubling formula.
hypercomplex is a Python package that does the same on Python objects.

Kyosu and the C interface of fastCD are timed by benchmarks/compare.cpp,
which the script compiles once for each dimension against the Kyosu and EVE
headers in --kyosu and --eve and the fastCD library --library. A *task* is
one library in one mode: Kyosu and fastCD each multiply one pair per call
and many pairs at once, where many at once means one product in each lane of
an eve::wide value for Kyosu and one batch call for fastCD. A block runs the
runner of a dimension once, as a new process that takes one observation of
each task, and the order of the tasks rotates from block to block.

hypercomplex and pyfastcd, the Python interface of fastCD, are timed from
Python on elements that were built beforehand, pyfastcd in both modes and
hypercomplex one product per call, which is its only mode. Both must be
importable by the interpreter that runs the script.

The script then compares the products of every task with the exact product
of the same operands in rational arithmetic and reports the error of each as
eta = ||z_hat - z||_2 / (u ||x||_2 ||y||_2), where u = 2^-53.

Compiling Kyosu takes time and memory that grow about fivefold with each
doubling of the dimension, so --kyosu-max bounds the dimensions of its
single products and --wide-max those of its products on eve::wide, and a
runner that the compiler fails to build within --compile-memory-gb is
recorded as such instead of ending the run. At a dimension without Kyosu the
runner is compiled without it and times fastCD alone. Where the system refuses that
limit, as macOS does, the dimension bounds alone keep a compilation within
the memory of the machine. --hypercomplex-max bounds the
dimensions of hypercomplex, whose product takes seconds at dimension 1024.
"""

from __future__ import annotations

import argparse
import importlib.metadata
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
    from . import benchmark as real_benchmark
except ImportError:  # Support direct execution from this directory
    import benchmark as real_benchmark

layout = real_benchmark.report

NATIVE_TASKS = ("kyosu_single", "kyosu_wide", "fastcd_single", "fastcd_batch")
PYTHON_TASKS = ("hypercomplex", "pyfastcd_single", "pyfastcd_batch")
TITLES = {
    "kyosu_single": "Kyosu",
    "kyosu_wide": "Kyosu, `eve::wide`",
    "fastcd_single": "fastCD",
    "fastcd_batch": "fastCD, batch",
    "hypercomplex": "hypercomplex",
    "pyfastcd_single": "pyfastcd",
    "pyfastcd_batch": "pyfastcd, batch",
}
# The tasks whose times each table of ratios divides, slower library first
RATIOS = (
    ("kyosu_single", "fastcd_single"),
    ("kyosu_wide", "fastcd_batch"),
    ("hypercomplex", "pyfastcd_single"),
)
UNIT_ROUNDOFF = 2.0**-53
# The pairs of a runner's dump, which the error measurements use
DUMPED = 64


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kyosu", type=Path, required=True,
                        help="include directory of Kyosu")
    parser.add_argument("--eve", type=Path, required=True, help="include directory of EVE")
    parser.add_argument("--library", type=Path, required=True,
                        help="static fastCD library that the runners link")
    parser.add_argument("--include", type=Path,
                        default=Path(__file__).resolve().parents[1] / "include",
                        help="include directory of fastCD (default: include/ of this tree)")
    parser.add_argument("--build-dir", type=Path, required=True,
                        help="directory for the runners and their dumps")
    parser.add_argument("--output", type=Path, required=True,
                        help="JSON result path; a Markdown report is written next to it")
    parser.add_argument("--cxx", default="c++", help="C++20 compiler (default: c++)")
    parser.add_argument("--cxx-flags", default="-O3 -march=native -DNDEBUG",
                        help="flags of the runners (default: -O3 -march=native -DNDEBUG)")
    parser.add_argument("--dimensions", default="2,4,8,16,32,64,128,256,512,1024",
                        help="comma-separated dimensions")
    parser.add_argument("--kyosu-max", type=int, default=512,
                        help="largest dimension of Kyosu's single products (default: 512)")
    parser.add_argument("--wide-max", type=int, default=256,
                        help="largest dimension of Kyosu on eve::wide (default: 256)")
    parser.add_argument("--hypercomplex-max", type=int, default=256,
                        help="largest dimension of hypercomplex (default: 256)")
    parser.add_argument("--compile-memory-gb", type=float, default=16.0,
                        help="address space that one compilation may use (default: 16)")
    parser.add_argument("--compile-timeout", type=float, default=3600.0,
                        help="seconds that one compilation may take (default: 3600)")
    parser.add_argument("--doubles", type=int, default=16384,
                        help="doubles of one operand array of a corpus, which sets the "
                             "number of pairs at each dimension (default: 16384)")
    parser.add_argument("--blocks", type=int, default=24, help="timing blocks (default: 24)")
    parser.add_argument("--min-time-ms", type=float, default=20.0,
                        help="least time of one observation (default: 20)")
    parser.add_argument("--python-seconds", type=float, default=0.25,
                        help="time that one observation of a Python task aims for, which "
                             "sets how many pairs it multiplies (default: 0.25)")
    parser.add_argument("--cpu", type=int, help="logical CPU (Linux default: a fastest CPU)")
    args = parser.parse_args(argv)
    args.dimension_list = [int(value) for value in args.dimensions.split(",")]
    for n in args.dimension_list:
        if n < 2 or n & (n - 1):
            parser.error("dimensions must be powers of two, 2 or larger")
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    return args


def pairs_at(args: argparse.Namespace, n: int) -> int:
    """Return the operand pairs of the corpus of one dimension."""
    return max(32, args.doubles // n)


def compile_runner(args: argparse.Namespace, n: int, kyosu: bool, wide: bool) -> dict[str, Any]:
    """Compile compare.cpp for one dimension and record what it took."""
    binary = args.build_dir / f"compare-{n}{'-wide' if wide else '' if kyosu else '-fastcd'}"
    command = [args.cxx, "-std=c++20", *args.cxx_flags.split(), f"-DDIM={n}",
               f"-DCOMPARE_KYOSU={int(kyosu)}", f"-DCOMPARE_WIDE={int(wide)}",
               "-ftemplate-depth=8192",
               f"-I{args.kyosu}", f"-I{args.eve}", f"-I{args.include}",
               str(Path(__file__).with_name("compare.cpp")), str(args.library),
               "-o", str(binary)]
    # The module exists on POSIX systems only, where the runners are built
    import resource

    limit = int(args.compile_memory_gb * 2**30)

    def bound() -> None:
        # macOS refuses a limit on the address space, and the compiler then runs without one
        try:
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ValueError, OSError):
            pass

    start = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    try:
        done = subprocess.run(command, capture_output=True, text=True, preexec_fn=bound,
                              timeout=args.compile_timeout, check=False)
        status, message = done.returncode, done.stderr.strip().splitlines()[-1:]
    except subprocess.TimeoutExpired:
        status, message = -1, ["compilation timed out"]
    # ru_maxrss counts bytes on macOS and kilobytes elsewhere
    peak = max(before, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    record = {"command": command, "built": status == 0, "kyosu": kyosu, "wide": wide,
              "seconds": time.monotonic() - start,
              "peak_rss_kb": peak // 1024 if sys.platform == "darwin" else peak,
              "message": None if status == 0 else " ".join(message)[:300]}
    if status == 0:
        record["binary"] = str(binary)
        record["sha256"] = real_benchmark.sha256_file(binary)
    return record


def build(args: argparse.Namespace, n: int) -> dict[str, Any]:
    """Build the runner of one dimension with as much of Kyosu as compiles.

    The attempts go from Kyosu with eve::wide through Kyosu alone to fastCD
    alone, starting where the bounds of the run allow, and stop at the first
    that the compiler builds.
    """
    forms = [(True, True), (True, False), (False, False)]
    if n > args.wide_max:
        forms = forms[1:]
    if n > args.kyosu_max:
        forms = forms[-1:]
    attempts = []
    for kyosu, wide in forms:
        attempts.append(compile_runner(args, n, kyosu, wide))
        if attempts[-1]["built"]:
            break
    runner = attempts[-1] if attempts[-1]["built"] else None
    return {"attempts": attempts, "runner": runner,
            "kyosu_failed": n <= args.kyosu_max and not (runner and runner["kyosu"]),
            "wide_failed": n <= args.wide_max and bool(runner and runner["kyosu"]
                                                       and not runner["wide"])}


def exact_products(x: np.ndarray, y: np.ndarray) -> list[tuple[list[Any], float]]:
    """Return the exact product of each pair and u times its norm product."""
    # Both need gmpy2, which only the error measurements use
    import gmpy2

    try:
        from . import stability
    except ImportError:  # Support direct execution from this directory
        import stability

    n = x.shape[1]
    signs = stability.sign_table(n)
    products = []
    for a, b in zip(x, y, strict=True):
        fa, fb = [gmpy2.mpq(float(v)) for v in a], [gmpy2.mpq(float(v)) for v in b]
        z = [gmpy2.mpq(0)] * n
        for j in range(n):
            row, left = signs[j], fa[j]
            for k in range(n):
                term = left * fb[k]
                z[j ^ k] = z[j ^ k] + term if row[k] == 1 else z[j ^ k] - term
        norms = math.sqrt(float(sum(v * v for v in fa)) * float(sum(v * v for v in fb)))
        products.append((z, UNIT_ROUNDOFF * norms))
    return products


def errors(values: np.ndarray, exact: list[tuple[list[Any], float]]) -> dict[str, Any]:
    """Summarize eta of the computed products of the leading pairs."""
    import gmpy2

    etas = []
    for row, (z, scale) in zip(values, exact, strict=False):
        squared = sum((gmpy2.mpq(float(v)) - w) ** 2 for v, w in zip(row, z, strict=True))
        etas.append(math.sqrt(float(squared)) / scale)
    return {"pairs": len(etas), "median": float(np.median(etas)), "max": float(max(etas))}


def python_tasks(args: argparse.Namespace, n: int, x: np.ndarray, y: np.ndarray,
                 blocks: int) -> tuple[dict[str, list[float]], dict[str, np.ndarray],
                                       dict[str, int]]:
    """Time the Python tasks of one dimension and return their products."""
    import pyfastcd

    algebra = pyfastcd.Algebra(dimension=n)
    batch_x, batch_y = algebra.array(x), algebra.array(y)
    single_x, single_y = [algebra(v) for v in x], [algebra(v) for v in y]
    tasks: dict[str, Any] = {
        "pyfastcd_single": lambda count: [a * b for a, b in zip(
            single_x[:count], single_y[:count], strict=True)],
        "pyfastcd_batch": lambda count: algebra.multiply(batch_x, batch_y),
    }
    products = {
        "pyfastcd_single": np.array([np.asarray((a * b).coefficients)
                                     for a, b in zip(single_x, single_y, strict=True)]),
        "pyfastcd_batch": np.asarray(algebra.multiply(batch_x, batch_y).coefficients),
    }
    counts = {"pyfastcd_single": len(x), "pyfastcd_batch": len(x)}
    if n <= args.hypercomplex_max:
        from hypercomplex import cd_algebra

        kind = cd_algebra(n.bit_length() - 1)
        hyper_x = [kind(*map(float, v)) for v in x]
        hyper_y = [kind(*map(float, v)) for v in y]
        start = time.perf_counter()
        first = hyper_x[0] * hyper_y[0]
        one = time.perf_counter() - start
        counts["hypercomplex"] = max(1, min(len(x), int(args.python_seconds / max(one, 1e-9))))
        tasks["hypercomplex"] = lambda count: [a * b for a, b in zip(
            hyper_x[:count], hyper_y[:count], strict=True)]
        kept = [first, *(a * b for a, b in zip(hyper_x[1:counts["hypercomplex"]],
                                               hyper_y[1:counts["hypercomplex"]],
                                               strict=True))]
        products["hypercomplex"] = np.array([value.coefficients() for value in kept],
                                            dtype=float)
    observations: dict[str, list[float]] = {name: [] for name in tasks}
    names = list(tasks)
    for block in range(blocks):
        for turn in range(len(names)):
            name = names[(turn + block) % len(names)]
            count, passes = counts[name], 1
            while True:
                start = time.perf_counter()
                for _ in range(passes):
                    tasks[name](count)
                elapsed = time.perf_counter() - start
                if elapsed >= args.min_time_ms * 1e-3:
                    break
                passes *= 2
            observations[name].append(elapsed / (passes * count) * 1e9)
    return observations, products, counts


def measure(args: argparse.Namespace, n: int) -> dict[str, Any]:
    """Run every task of one dimension and summarize its times and errors."""
    pairs = pairs_at(args, n)
    built = build(args, n)
    runner = built["runner"]
    run: dict[str, Any] = {"dimension": n, "build": built, "observations": {}}
    dump = args.build_dir / f"products-{n}.f64"
    products: dict[str, np.ndarray] = {}
    if runner:
        observations: dict[str, list[float]] = {}
        for block in range(args.blocks):
            command = [runner["binary"], str(pairs), f"{args.min_time_ms:g}", str(block)]
            line = real_benchmark.run_json(command + ([str(dump)] if block == 0 else []))
            for name, value in line["ns"].items():
                observations.setdefault(name, []).append(value)
            run.update({"pairs": line["pairs"], "lanes": line["lanes"],
                        "fastcd_kernels": line["fastcd_kernels"]})
        run["observations"].update(observations)
        data = np.fromfile(dump)
        kept = min(run["pairs"], DUMPED)
        x, y, *native = (block.reshape(kept, n) for block in np.split(data, 6))
        products.update({name: values for name, values in zip(NATIVE_TASKS, native, strict=True)
                         if name in observations})
        dump.unlink()
    else:
        # The operands of a dimension without a runner come from the script
        rng = np.random.default_rng([20261219, n])
        kept = min(pairs, DUMPED)
        x, y = rng.uniform(-1.0, 1.0, (kept, n)), rng.uniform(-1.0, 1.0, (kept, n))
        run["pairs"] = pairs
    observations, python_products, counts = python_tasks(args, n, x, y, args.blocks)
    run["observations"].update(observations)
    run["python_pairs"] = counts
    products.update(python_products)
    checked = kept if n <= 128 else min(kept, 16)
    exact = exact_products(x[:checked], y[:checked])
    run["eta"] = {name: errors(values, exact) for name, values in products.items()}
    run["summary"] = {name: real_benchmark.summarize(values)
                      for name, values in run["observations"].items()}
    run["ratios"] = {f"{slow}/{fast}": real_benchmark.paired_ratio(run["observations"][slow],
                                                                    run["observations"][fast])
                     for slow, fast in RATIOS
                     if slow in run["observations"] and fast in run["observations"]}
    return run


def listed(dimensions: list[str]) -> str:
    """Name one dimension or several in a sentence."""
    if len(dimensions) == 1:
        return f"dimension {dimensions[0]}"
    if len(dimensions) == 2:
        return f"dimensions {dimensions[0]} and {dimensions[1]}"
    return f"dimensions {', '.join(dimensions[:-1])}, and {dimensions[-1]}"


def time_cell(run: dict[str, Any], name: str) -> str:
    stats = run["summary"].get(name)
    return "" if stats is None else layout.interval(stats["mean"], stats["ci95"], 2)


def table(document: dict[str, Any], names: tuple[str, ...], ratio: str) -> list[str]:
    """Render the times of some tasks and the ratio of the first two of them."""
    slow, fast = ratio.split("/")
    lines = [" | ".join(["| N", *(TITLES[name] for name in names),
                         f"{TITLES[slow]} / {TITLES[fast]}"]) + " |",
             "|---:|" + ":---|" * (len(names) + 1)]
    for run in document["runs"]:
        cells = [str(run["dimension"]), *(time_cell(run, name) for name in names),
                 layout.ratio(run["ratios"][ratio], 2) if ratio in run["ratios"] else ""]
        lines.append("| " + " | ".join(cells) + " |")
    return [*lines, ""]


def report(path: Path, document: dict[str, Any]) -> None:
    """Write the report of a comparison run."""
    configuration, versions = document["configuration"], document["versions"]
    runs = document["runs"]
    failed = [f"{run['dimension']}" for run in runs if run["build"]["kyosu_failed"]]
    narrow = [f"{run['dimension']}" for run in runs if run["build"]["wide_failed"]]
    lanes = max((run.get("lanes", 1) for run in runs), default=1)
    lines = ["# Comparison with Kyosu and hypercomplex", "", *layout.paragraph(
        "Kyosu, a C++ library, and hypercomplex, a Python package, also multiply",
        "Cayley-Dickson elements over R, and both evaluate the doubling formula, whose cost",
        "grows with the square of the dimension. This report measures the real product of",
        "fastCD against theirs on the machine specified in this report, in time and in",
        "rounding error, to show at which dimensions each library is the faster and that the",
        "speed of fastCD does not come at the cost of accuracy."),
        "## The run", "", *layout.facts([
            ("Processor", layout.processor(document["cpu"], document.get("machine"),
                                           configuration["cpu"])),
            ("Compiler of the runners", f"{versions['cxx']}, `{configuration['cxx_flags']}`"),
            ("fastCD", f"{versions['fastcd']}, {layout.source(document.get('git'))}, "
                       f"kernels {runs[0].get('fastcd_kernels', 'not reported')}"),
            ("Kyosu and EVE", f"{versions['kyosu']} and {versions['eve']}"),
            ("hypercomplex", versions["hypercomplex"]),
            ("Python and NumPy", f"{versions['python']} and {versions['numpy']}"),
            ("Corpus", f"{configuration['doubles']:,} doubles per operand array, and at "
                       "least 32 pairs, of coordinates uniform in [-1, 1]"),
            ("Blocks", f"{configuration['blocks']} per dimension"),
        ]),
        "## Reading the tables", "", *layout.paragraph(
            "The libraries differ in how a caller multiplies many pairs, so the report",
            "compares like with like in two modes. In the first, each product is one call:",
            "Kyosu's operator on two elements, and one validated call of `fastcd_mul_f64`.",
            "In the second, many products run at once: Kyosu multiplies two `eve::wide`",
            f"values, which hold one element in each of {lanes} SIMD lanes and which the caller",
            "packs before the timer starts, and fastCD makes one validated batch call for the",
            "whole corpus. hypercomplex has only the first mode."),
        *layout.paragraph(
            "A block takes one observation of every task, and the order of the tasks rotates",
            "from block to block. A time is the mean over the blocks in ns per product,",
            "followed in brackets by its two-sided 95% Student-t interval. A ratio divides the",
            "time of the other library by the time of fastCD within each block and gives the",
            "geometric mean with the same kind of interval, so a value above 1 means that",
            "fastCD was the faster."),
        *layout.paragraph(
            "Kyosu fixes the dimension of an element when a program is compiled, and its",
            "runners were built with the flags in the table above, which let the compiler use",
            "every instruction set of the processor, fused multiply-add included. The fastCD",
            "library is the default build, which selects its kernels when a product runs and",
            "never contracts a multiplication and an addition. A blank cell marks a task that",
            "did not run at that dimension."),
        "## One product per call", "", *table(document, ("kyosu_single", "fastcd_single"),
                                               "kyosu_single/fastcd_single"),
        "## Many products at once", "", *table(document, ("kyosu_wide", "fastcd_batch"),
                                                "kyosu_wide/fastcd_batch"),
        "## From Python", "", *layout.paragraph(
            "These times include the cost of the Python call. The elements of both packages",
            "were built before the timer started, and the batch of pyfastcd is one call on two",
            "arrays of elements."),
        *table(document, ("hypercomplex", "pyfastcd_single", "pyfastcd_batch"),
               "hypercomplex/pyfastcd_single"),
        "## Rounding error", "", *layout.paragraph(
            "The error of a computed product `z_hat` of `x` and `y` is",
            "`eta = ||z_hat - z||_2 / (u ||x||_2 ||y||_2)`, where `z` is the exact product,",
            "computed in rational arithmetic, the norms are Euclidean, and `u = 2^-53`. Each",
            "cell gives the median and the largest `eta` over the leading pairs of the",
            "corpus, 64 of them through dimension 128 and 16 above, or fewer where a task",
            "multiplied fewer."),
        " | ".join(["| N", *(TITLES[name] for name in (*NATIVE_TASKS, *PYTHON_TASKS))]) + " |",
        "|---:|" + ":---|" * (len(NATIVE_TASKS) + len(PYTHON_TASKS))]
    for run in runs:
        cells = [str(run["dimension"])]
        for name in (*NATIVE_TASKS, *PYTHON_TASKS):
            eta = run["eta"].get(name)
            cells.append("" if eta is None else f"{eta['median']:.2f} / {eta['max']:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    limits = [f"Kyosu's single products were measured through dimension "
              f"{configuration['kyosu_max']}, its products on `eve::wide` through "
              f"{configuration['wide_max']}, and hypercomplex through "
              f"{configuration['hypercomplex_max']}, because the cost of compiling Kyosu and "
              "the time of a hypercomplex product grow quickly with the dimension."]
    if narrow:
        limits.append(f"At {listed(narrow)} the compiler did not build the runner "
                      f"with `eve::wide` within {configuration['compile_memory_gb']:g} GB, so "
                      "only Kyosu's single products were measured there.")
    if failed:
        limits.append(f"At {listed(failed)} the compiler built no runner with "
                      "Kyosu within that limit.")
    lines += ["## Limits of the run", "", *layout.paragraph(*limits)]
    lines += layout.recorded(
        "every observation", "the error statistics of each task",
        "the command, the duration, and the peak memory of each compilation",
        "the versions of the libraries", "the settings of the run")
    path.write_text("\n".join(lines))


def header_version(root: Path, pattern: str) -> str:
    """Describe a header-only library by the commit of its checkout, if it has one."""
    done = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
                          capture_output=True, text=True, check=False)
    return f"commit `{done.stdout.strip()}`" if done.returncode == 0 else pattern


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    if args.cpu is None:
        args.cpu = real_benchmark.default_cpu()
    if args.cpu is not None:
        if not hasattr(os, "sched_setaffinity"):
            raise ValueError("CPU affinity is unavailable on this platform")
        os.sched_setaffinity(0, {args.cpu})
    import pyfastcd

    args.library, args.build_dir = args.library.resolve(), args.build_dir.resolve()
    args.build_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    compiler = subprocess.run([args.cxx, "--version"], capture_output=True, text=True,
                              check=True).stdout.splitlines()[0]
    document: dict[str, Any] = {
        "schema": "fastcd-compare-1",
        "cpu": real_benchmark.cpu_name(args.cpu),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "configuration": {k: str(v) if isinstance(v, Path) else v
                          for k, v in vars(args).items()},
        "git": real_benchmark.git_state(Path(__file__).resolve().parents[1]),
        "versions": {
            "cxx": compiler,
            "fastcd": pyfastcd.__version__,
            "kyosu": header_version(args.kyosu, "version not recorded"),
            "eve": header_version(args.eve, "version not recorded"),
            "hypercomplex": importlib.metadata.version("hypercomplex"),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "library_sha256": real_benchmark.sha256_file(args.library),
        "cpu_state_before": real_benchmark.cpu_state(args.cpu),
        "runs": [],
    }
    partial = args.output.with_name(args.output.stem + ".partial.json")
    for n in args.dimension_list:
        print(f"N={n}: building and timing", flush=True)
        document["runs"].append(measure(args, n))
        partial.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    document["cpu_state_after"] = real_benchmark.cpu_state(args.cpu)
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    report(args.output.with_suffix(".md"), document)
    partial.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
