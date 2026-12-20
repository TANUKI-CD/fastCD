#!/usr/bin/env python3
"""Compare fastCD's three multiplication algorithms and report the crossover.

The script writes, or reuses, one deterministic corpus of random operand pairs
per dimension and times every algorithm over it in two modes with the C runner
fastcd_benchmark, starting a new runner process for every observation. Batch
mode makes one batch call per corpus pass and single mode one single-product
call per pair, and both run the SIMD kernels that the library selects on the
processor, which the report names.

Each block times every (algorithm, mode) task once, in an order shuffled once
and then rotated by one position per block, and the first block of each task
also verifies the pairs, all of them by default, against the recursive oracle
of tests/reference_cd.h. The rotation gives every task each position equally
often when the block count is divisible by the number of tasks, which is six
where both modes of all three algorithms are timed, and four where
Cariow-Cariowa is not. The default of 24 blocks satisfies both, as does every
multiple of 12.

The observations are summarized with means, two-sided 95% Student-t
intervals, paired ratios against the quasilinear algorithm, and the paired
single/batch ratio of each algorithm.

Example (from a configured build directory ``build``):

    python3 benchmarks/benchmark.py --runner build/fastcd_benchmark \
        --output benchmark-results/results-current.json --cpu 0

The option ``--protocol`` selects another benchmark, run by protocols.py:
``domains`` times direct against quasilinear multiplication over C and odd
finite fields, ``flint`` compares fastCD with FLINT (Fast Library for Number
Theory), an independent exact-arithmetic C library, using a runner built only
when FASTCD_BUILD_FLINT_BENCHMARK is on, and ``all`` runs the real benchmark
followed by those two. ``sums`` times the fused sums of products against a
batch of products and, with ``--blas``, against a matrix product; it is not
part of ``all``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from . import report
except ImportError:  # Support direct execution from this directory
    import report

ALGORITHMS = ("direct", "cariow_cariowa", "quasilinear")
MODES = ("batch", "single")
BASELINE = "quasilinear"
CC_MAX_DIMENSION = 1024
# Default --max-cc-dimension: every dimension Cariow-Cariowa supports
CC_TIMING_CAP = CC_MAX_DIMENSION

# Two-sided 95% Student-t values t(0.975, df) for df = 1..30, with the
# slightly conservative df = 30 value used for larger df
T95 = (
    float("nan"), 12.7062047364, 4.30265272975, 3.18244630528, 2.77644510520,
    2.57058183564, 2.44691185114, 2.36462425101, 2.30600413503, 2.26215716285,
    2.22813885196, 2.20098516008, 2.17881282966, 2.16036865646, 2.14478668792,
    2.13144954556, 2.11990529922, 2.10981557783, 2.10092204024, 2.09302405441,
    2.08596344727, 2.07961384473, 2.07387306790, 2.06865761042, 2.06389856163,
    2.05953855275, 2.05552943864, 2.05183051648, 2.04840714180, 2.04522964213,
    2.04227245630,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runner", type=Path, required=True,
                        help="runner for the selected protocol (all uses fastcd_benchmark)")
    parser.add_argument("--protocol",
                        choices=("real", "domains", "flint", "sums", "all"),
                        default="real", help="benchmark protocol (default: real)")
    parser.add_argument("--counts", default="1024",
                        help="sums: comma-separated elements per sample")
    parser.add_argument("--blas", type=Path,
                        help="sums: shared BLAS library providing cblas_dgemm")
    parser.add_argument("--blas-symbol", default="cblas_dgemm", help="sums: name of the dgemm function in the BLAS library")
    parser.add_argument("--blas-ilp64", action="store_true",
                        help="sums: the BLAS library takes 64-bit integers")
    parser.add_argument("--blas-name", help="sums: BLAS name for the report")
    parser.add_argument("--fields", help="domains and flint: comma-separated char:deg pairs, where C is 0:2")
    parser.add_argument("--domain-runner", type=Path,
                        help="all: the fastcd_domains_benchmark executable (default: beside --runner)")
    parser.add_argument("--flint-runner", type=Path,
                        help="all: the fastcd_flint_benchmark executable (default: beside --runner)")
    parser.add_argument("--domain-build-metadata", type=Path, help="all: build record of the domains runner (default: the one beside it)")
    parser.add_argument("--flint-build-metadata", type=Path, help="all: build record of the FLINT runner (default: the one beside it)")
    parser.add_argument("--workloads", default="scalar,cd",
                        help="flint: comma-separated subset of scalar,cd (default: both)")
    parser.add_argument("--build-metadata", type=Path,
                        help="fastcd-build-CONFIG.txt (default: beside the runner)")
    parser.add_argument("--output", type=Path, required=True,
                        help="JSON result path; a Markdown table is written next to it")
    parser.add_argument("--dimensions", default="2,4,8,16,32,64,128,256,512,1024",
                        help="comma-separated powers of two")
    parser.add_argument("--trials", type=int, default=None,
                        help="multiplication pairs per dimension (default: 10000; "
                             "sums: 8192 elements)")
    parser.add_argument("--blocks", type=int, default=None,
                        help="timing blocks; each yields one observation per task "
                             "(multiples of 12 keep the task order fully balanced; "
                             "default: 24; sums: 60)")
    parser.add_argument("--modes", default=",".join(MODES),
                        help="comma-separated subset of batch,single")
    parser.add_argument("--warmup", type=int, default=2, help="untimed corpus passes")
    parser.add_argument("--min-time-ms", type=float, default=20.0,
                        help="minimum duration of one observation")
    parser.add_argument("--seed", type=int, default=20260906, help="seed of the corpora")
    parser.add_argument("--norm-min", type=float, default=0.5, help="smallest norm of an operand")
    parser.add_argument("--norm-max", type=float, default=2.0, help="upper bound of the norm of an operand")
    parser.add_argument("--corpora", type=Path, default=Path("benchmark-corpora"),
                        help="directory holding corpus-nN.f64 files and manifest.json")
    parser.add_argument("--max-direct-dimension", type=int, default=None,
                        help="largest dimension at which direct multiplication "
                             "is timed (default: 1024; sums: 64)")
    parser.add_argument("--max-cc-dimension", type=int, default=CC_TIMING_CAP,
                        help="largest dimension at which Cariow-Cariowa is timed "
                             "(default: every dimension the library supports)")
    parser.add_argument("--verify-trials", type=int, default=None,
                        help="pairs verified in the first block (default: all)")
    parser.add_argument("--cpu", type=int, default=None,
                        help="logical CPU (Linux default: first allowed CPU of the highest maximum frequency)")
    parser.add_argument("--subprocess-timeout", type=float, default=3600.0,
                        help="seconds allowed for one runner invocation")
    arguments = parser.parse_args()
    sums = arguments.protocol == "sums"
    if arguments.trials is None:
        arguments.trials = 8192 if sums else 10000
    if arguments.blocks is None:
        arguments.blocks = 60 if sums else 24
    if arguments.max_direct_dimension is None:
        arguments.max_direct_dimension = 64 if sums else 1024
    if arguments.trials < 1 or arguments.blocks < 1 or arguments.warmup < 0:
        parser.error("trials and blocks must be positive; warmup must be nonnegative")
    if not math.isfinite(arguments.min_time_ms) or arguments.min_time_ms < 0:
        parser.error("min-time-ms must be finite and nonnegative")
    if not (0 < arguments.norm_min <= arguments.norm_max < math.inf):
        parser.error("norm bounds must be finite and 0 < norm-min <= norm-max")
    if arguments.verify_trials is not None and not 1 <= arguments.verify_trials <= arguments.trials:
        parser.error("verify-trials must be between 1 and trials")
    modes = arguments.modes.split(",")
    if any(mode not in MODES for mode in modes):
        parser.error("modes must be a comma-separated subset of batch,single")
    arguments.modes = tuple(mode for mode in MODES if mode in modes)
    if arguments.output.suffix.lower() == ".md":
        parser.error("output must not use a .md suffix; JSON and Markdown "
                     "paths must differ")
    return arguments


def cpu_state(cpu: int | None) -> dict[str, Any]:
    """Record sysfs frequency-scaling and SMT settings that affect timing."""

    base = Path("/sys/devices/system/cpu")
    files: dict[str, Path | None] = {
        "scaling_governor": (base / f"cpu{cpu}" / "cpufreq" / "scaling_governor"
                             if cpu is not None else None),
        "intel_pstate_no_turbo": base / "intel_pstate" / "no_turbo",
        "cpufreq_boost": base / "cpufreq" / "boost",
        "smt_control": base / "smt" / "control",
    }
    state: dict[str, Any] = {}
    for key, path in files.items():
        try:
            state[key] = None if path is None else path.read_text().strip()
        except OSError:
            state[key] = None
    return state


def default_cpu() -> int | None:
    """Return the CPU that a run uses when none is named, or None without pinning.

    It is the first CPU the process may use among those with the highest
    maximum frequency, so on a processor whose cores differ in speed a run
    measures a fast core. Where the system reports no frequencies it is the
    first CPU the process may use.
    """

    if not hasattr(os, "sched_getaffinity"):
        return None
    allowed = sorted(os.sched_getaffinity(0))
    frequencies: dict[int, int] = {}
    for cpu in allowed:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq")
        try:
            frequencies[cpu] = int(path.read_text())
        except (OSError, ValueError):
            return allowed[0]
    return max(allowed, key=lambda cpu: (frequencies[cpu], -cpu))


def cpu_name(cpu: int | None = None) -> str:
    """Return the processor model from whichever source the system has.

    With a CPU number the name is that of its core, which matters on a
    processor with two kinds of cores; lscpu reports it on Linux. Otherwise
    Linux on x86 names the processor in /proc/cpuinfo, Linux on other
    processors through lscpu, and macOS through sysctl.
    """

    if cpu is not None:
        try:
            output = subprocess.run(["lscpu", "-e=CPU,MODELNAME"], capture_output=True, text=True,
                                    check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            output = ""
        for line in output.splitlines()[1:]:
            fields = line.split(None, 1)
            if len(fields) == 2 and fields[0] == str(cpu) and fields[1].strip() not in ("", "-"):
                return fields[1].strip()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    for command, prefix in ((["lscpu"], "model name:"),
                            (["sysctl", "-n", "machdep.cpu.brand_string"], "")):
        try:
            output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
        names = [line[len(prefix):].strip() for line in output.splitlines()
                 if line.lower().startswith(prefix) and line[len(prefix):].strip()]
        if names:
            # A processor with two kinds of cores has a model name for each
            return ", ".join(dict.fromkeys(names))
    return platform.processor() or platform.machine() or "unknown CPU"


def dimension_seed(master: int, dimension: int) -> list[int]:
    return [master, dimension]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(root: Path) -> dict[str, Any]:
    """Return the checked-out commit, its describe name, and a dirty flag.

    ``dirty`` is true when tracked files differ from the commit. Every field
    is None when *root* is not inside a git checkout or git is unavailable,
    so that runs from an extracted source archive still work.
    """

    def run(*args: str) -> str | None:
        try:
            completed = subprocess.run(["git", "-C", str(root), *args],
                                       capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return completed.stdout.strip()

    commit = run("rev-parse", "HEAD")
    if not commit:
        return {"commit": None, "dirty": None, "describe": None}
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit,
            "dirty": None if status is None else bool(status),
            "describe": run("describe", "--tags", "--always", "--dirty")}


def provenance(arguments: argparse.Namespace) -> dict[str, Any]:
    """Bind the executable and build options to the source tree being tested."""

    runner = arguments.runner.resolve()
    metadata = arguments.build_metadata
    if metadata is None:
        candidates = list(runner.parent.glob("fastcd-build-*.txt"))
        if len(candidates) != 1:
            raise SystemExit("rebuild the runner with CMake and supply --build-metadata "
                             "if its build record is not unique or is in another directory")
        metadata = candidates[0]
    record = metadata.read_text()
    build_id = run_json([str(runner), "--metadata"])["build_id"]
    if record.splitlines()[0] != f"build_id={build_id}":
        raise SystemExit("runner and build record differ; rebuild the runner")
    root = Path(__file__).resolve().parents[1]
    for line in record.split("source_sha256:\n", 1)[1].splitlines():
        expected, name = line.split("  ", 1)
        if sha256_file(root / name) != expected:
            raise SystemExit(f"source changed since configuration: {name}; rebuild the runner")
    return {"runner": str(runner), "runner_sha256": sha256_file(runner),
            "build_record": record, "build_record_sha256": sha256_file(metadata)}


def generate_corpus(path: Path, dimension: int, trials: int, seed: list[int],
                    norm_min: float, norm_max: float) -> dict[str, Any]:
    """Write native float64 [3][trials][dimension]: x, y, and a spare block."""

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    values = rng.uniform(-1.0, 1.0, size=(3, trials, dimension))
    norms = np.linalg.norm(values, axis=-1)
    for operand, trial in np.argwhere(norms == 0.0):
        values[operand, trial, 0] = 1.0
        norms[operand, trial] = 1.0
    radii = rng.uniform(norm_min, norm_max, size=(3, trials))
    values /= norms[..., np.newaxis]
    values *= radii[..., np.newaxis]
    np.ascontiguousarray(values, dtype=np.float64).tofile(path)
    return {"file": path.name, "dimension": dimension, "trials": trials, "seed": seed,
            "sha256": sha256_file(path), "bytes": path.stat().st_size,
            "layout": "float64 in native byte order: three blocks of [trial][coordinate] in C "
                      "order, which are x, y, and an unused block",
            "direction": "independent coordinates uniform on [-1, 1), scaled to unit norm",
            "radius": f"norm uniform on [{norm_min}, {norm_max})",
            "rng": "NumPy Generator(PCG64)"}


def prepare_corpora(arguments: argparse.Namespace, dimensions: list[int]) -> dict[str, Any]:
    directory = arguments.corpora
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    protocol = {"generator": "PCG64 seeded with SeedSequence([seed, dimension]); every operand is "
                             "scaled to unit norm and then to its norm",
                "trials": arguments.trials, "seed": arguments.seed,
                "norm_min": arguments.norm_min, "norm_max": arguments.norm_max,
                "byteorder": sys.byteorder}
    manifest: dict[str, Any] = {"protocol": protocol, "corpora": {}}
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing.get("protocol") == protocol:
            manifest = existing
    for dimension in dimensions:
        path = directory / f"corpus-n{dimension}.f64"
        entry = manifest["corpora"].get(str(dimension))
        expected_bytes = 3 * arguments.trials * dimension * 8
        if entry and path.exists() and path.stat().st_size == expected_bytes \
                and sha256_file(path) == entry["sha256"]:
            continue
        print(f"generating corpus N={dimension}", file=sys.stderr)
        manifest["corpora"][str(dimension)] = generate_corpus(
            path, dimension, arguments.trials, dimension_seed(arguments.seed, dimension),
            arguments.norm_min, arguments.norm_max)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def run_json(command: list[str], timeout: float | None = None) -> dict[str, Any]:
    try:
        completed = subprocess.run(command, capture_output=True, text=True,
                                   timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"runner exceeded {timeout} s: {' '.join(command)}") from error
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"runner produced no JSON: {' '.join(command)}\n"
                           f"{completed.stderr}") from error
    if completed.returncode != 0 and result.get("status") not in ("verification_failure",):
        raise RuntimeError(f"runner failed: {' '.join(command)}\n{completed.stderr}")
    return result


def available_algorithms(dimension: int, arguments: argparse.Namespace,
                         cc_limit: int = CC_MAX_DIMENSION) -> list[str]:
    """List the algorithms timed at *dimension* under the runner's cc_limit."""

    names = []
    for name in ALGORITHMS:
        if name == "cariow_cariowa" and dimension > min(cc_limit,
                                                        arguments.max_cc_dimension):
            continue
        if name == "direct" and dimension > arguments.max_direct_dimension:
            continue
        names.append(name)
    return names


def task_result(name: str, mode: str, observations: list[float],
                raw: list[dict[str, Any]], verification: dict[str, Any],
                workspace: int) -> dict[str, Any]:
    """Collect the observations of one task and whether its products verified."""

    checksums_match = len({item["checksum"] for item in raw}) == 1
    valid = verification["mismatched_trials"] == 0 and checksums_match
    return {"algorithm": name, "mode": mode,
            "status": "ok" if valid else "verification_failure",
            "workspace_doubles": workspace, "observations_ns_per_product": observations,
            "observations": raw, "checksums_match": checksums_match,
            "summary": summarize(observations), "verification": verification}


def kernels_at(dimension: int, runner_metadata: dict[str, Any]) -> list[str]:
    """List the specialized kernels that the runner has at *dimension*.

    A kernel is a fixed circuit for one algebra, which a caller selects by
    name and the library never selects automatically. The runner reports each
    with its dimension, and a runner built before the library had any reports
    none.
    """

    return [name for name, supported in runner_metadata.get("kernels", {}).items()
            if supported == dimension]


def absent_status(name: str, dimension: int, arguments: argparse.Namespace,
                  cc_limit: int) -> tuple[str, str]:
    """Return the status and reason of an algorithm that was not timed.

    ``unavailable`` means the runner does not support the algorithm at this
    dimension; ``not_timed`` means it is available but above a timing cap.
    """

    if name == "cariow_cariowa" and dimension > cc_limit:
        return "unavailable", f"not supported above dimension {cc_limit}"
    if name == "cariow_cariowa":
        return "not_timed", ("available, but above the Cariow-Cariowa timing cap "
                             "(--max-cc-dimension)")
    return "not_timed", "available, but above the direct timing cap (--max-direct-dimension)"


def absent_label(result: dict[str, Any]) -> str:
    """Render the table cell of an algorithm that was not timed."""

    return "not timed" if result["status"] == "not_timed" else "unavailable"


def summarize(values: list[float]) -> dict[str, Any]:
    count = len(values)
    mean = math.fsum(values) / count
    if count > 1:
        variance = math.fsum((v - mean) ** 2 for v in values) / (count - 1)
        sd = math.sqrt(variance)
        se = sd / math.sqrt(count)
        half = T95[min(count - 1, 30)] * se
        ci = [mean - half, mean + half]
    else:
        sd = se = None
        ci = [None, None]
    ordered = sorted(values)
    return {"count": count, "mean": mean, "sd": sd, "se": se, "ci95": ci,
            "median": ordered[count // 2] if count % 2 else
            0.5 * (ordered[count // 2 - 1] + ordered[count // 2]),
            "min": ordered[0], "max": ordered[-1]}


def paired_ratio(competitor: list[float], baseline: list[float]) -> dict[str, Any]:
    logs = [math.log(c / b) for c, b in zip(competitor, baseline, strict=True)]
    stats = summarize(logs)
    wins = sum(1 for c, b in zip(competitor, baseline, strict=True) if c < b)
    losses = sum(1 for c, b in zip(competitor, baseline, strict=True) if c > b)
    return {"definition": "geometric mean over the blocks of competitor_ns / baseline_ns",
            "paired_blocks": stats["count"],
            "geometric_mean": math.exp(stats["mean"]),
            "ci95": [None if v is None else math.exp(v) for v in stats["ci95"]],
            "competitor_faster_blocks": wins, "competitor_slower_blocks": losses}


def fastest_label(results: dict[str, Any]) -> str:
    """Name the algorithm with the lowest verified mean, or a tie.

    The fastest two algorithms tie when the 95% interval of their paired
    per-block ratio contains one, so the label never claims a winner the data
    cannot support.
    """

    verified = sorted((r for r in results.values() if r["status"] == "ok"),
                      key=lambda r: r["summary"]["mean"])
    if not verified:
        return "none verified"
    first = report.algorithm(verified[0]["algorithm"])
    if len(verified) == 1:
        return first
    ratio = paired_ratio(verified[0]["observations_ns_per_product"],
                         verified[1]["observations_ns_per_product"])
    lo, hi = ratio["ci95"]
    if lo is not None and lo <= 1.0 <= hi:
        return f"tie ({first}, {report.algorithm(verified[1]['algorithm'])})"
    return first


def mode_table(document: dict[str, Any], mode: str) -> list[str]:
    """Render the times of one mode with the fastest and the selected algorithm."""

    selected = "default_batch_algorithm" if mode == "batch" else "default_algorithm"
    heads = [report.capitalized(report.algorithm(name)) for name in ALGORITHMS]
    lines = ["| N | " + " | ".join(heads) + " | Fastest | Selected |",
             "|---:|" + ":---|" * (len(heads) + 2)]
    for entry in document["results"]:
        results = entry["modes"][mode]
        row = [str(entry["dimension"])]
        for name in ALGORITHMS:
            result = results[name]
            row.append(report.interval(result["summary"]["mean"], result["summary"]["ci95"], 2)
                       if result["status"] == "ok" else absent_label(result))
        row += [fastest_label(results), report.algorithm(entry[selected])]
        lines.append("| " + " | ".join(row) + " |")
    return lines


def ratio_table(document: dict[str, Any], mode: str) -> list[str]:
    """Render the ratios of the other two algorithms to quasilinear in one mode."""

    lines = ["| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |", "|---:|:---|:---|"]
    for entry in document["results"]:
        cells = []
        for name in ("direct", "cariow_cariowa"):
            ratio = entry["ratios_vs_quasilinear"][mode].get(name)
            if ratio is None:
                cells.append(absent_label(entry["modes"][mode][name]))
            else:
                cells.append(f"{report.ratio(ratio)}, {ratio['competitor_faster_blocks']} of "
                             f"{ratio['paired_blocks']}")
        lines.append(f"| {entry['dimension']} | " + " | ".join(cells) + " |")
    return lines


def kernel_section(document: dict[str, Any]) -> list[str]:
    """Render the times of the specialized kernels, if the run timed any."""

    rows = []
    for entry in document["results"]:
        for mode, results in entry.get("kernels", {}).items():
            for name, result in results.items():
                selected = entry["default_batch_algorithm" if mode == "batch"
                                 else "default_algorithm"]
                ratio = result.get("ratio_vs_selected")
                rows.append([
                    f"`{name}`", str(entry["dimension"]), mode,
                    report.interval(result["summary"]["mean"], result["summary"]["ci95"], 2)
                    if result["status"] == "ok" else "failed verification",
                    "not available" if ratio is None else
                    f"{report.ratio(ratio)}, {ratio['competitor_faster_blocks']} of "
                    f"{ratio['paired_blocks']}",
                    report.algorithm(selected)])
    if not rows:
        return []
    return ["## Specialized kernels", "", *report.paragraph(
        "Besides its three algorithms, the library has kernels that are fixed circuits for",
        "one algebra. A caller selects such a kernel by name, and the library never selects",
        "one automatically. `octonion_rank44` multiplies octonions with 44 multiplications",
        "and 60 additions, where direct multiplication uses 64 and 56. The table gives the",
        "time of each kernel in ns per product and divides it by the time of the algorithm",
        "that the library selects at that dimension in that mode, so a ratio below 1 means",
        "that the kernel was the faster, and the count after it gives the blocks in which",
        "the kernel was the faster."),
        "| Kernel | N | Mode | Time | Kernel / selected | Selected |",
        "|:---|---:|:---|:---|:---|:---|",
        *("| " + " | ".join(row) + " |" for row in rows), ""]


def timing_caps(document: dict[str, Any]) -> list[str]:
    """Name the algorithms that the library supports but the run did not time."""

    protocol = document["protocol"]
    dimensions = protocol["dimensions"]
    cc_limit = int(document["runner_metadata"].get("cariow_cariowa_max_dimension",
                                                    CC_MAX_DIMENSION))
    notes = []
    cc_cap = min(cc_limit, protocol["max_cc_dimension"])
    if any(d > cc_cap for d in dimensions) and cc_limit > cc_cap:
        notes.append(f"Cariow-Cariowa was timed only through dimension {cc_cap} in this run, "
                     f"although the library supports it through dimension {cc_limit}.")
    if any(d > protocol["max_direct_dimension"] for d in dimensions):
        notes.append("Direct multiplication was timed only through dimension "
                     f"{protocol['max_direct_dimension']}.")
    return report.paragraph(*notes) if notes else []


def verification(document: dict[str, Any]) -> list[str]:
    """Describe the check of the products against the reference implementation."""

    checks = [result["verification"] for entry in document["results"]
              for results in entry["modes"].values() for result in results.values()
              if "verification" in result]
    verified = max((check["verified_trials"] for check in checks), default=0)
    failed = sum(check["mismatched_trials"] for check in checks)
    largest = max((check["max_norm_scaled_error"] for check in checks), default=0.0)
    outcome = ("Every product passed" if not failed else
               f"{report.count(failed, 'products')} failed, and their tasks have no times")
    return ["## Verification", "", *report.paragraph(
        "In the first block of each task, outside the timers, the runner compared",
        ("all " if verified == document["protocol"]["trials"] else "")
        + f"{report.count(verified, 'products')} of each corpus with the recursive reference",
        "implementation of `tests/reference_cd.h`, which shares no code with the library, and",
        "required every coordinate to agree within `128 * DBL_EPSILON * N * ||x|| * ||y||`.",
        f"{outcome}, and the largest difference in a coordinate was {largest:.2e} times the",
        "product of the operand norms.")]


def write_markdown(path: Path, document: dict[str, Any]) -> None:
    """Write the report of a run of the real protocol."""

    protocol = document["protocol"]
    modes = protocol["modes"]
    compiler = document["runner_metadata"]["compiler"]
    outcome = {"ok": "complete, every product verified",
               "verification_failure": "complete, with products that failed verification"}
    lines = ["# Multiplication over real coefficients", "", *report.paragraph(
        "fastCD multiplies real-coefficient elements with three algorithms, direct,",
        "Cariow-Cariowa, and quasilinear, and selects one of them automatically from the",
        "dimension. This report times all three at each dimension, in batches and in single",
        "products, to show which is the fastest on the machine specified in this report and",
        "whether it is the one that the library selects. `docs/benchmark.md` describes the",
        "method in full and interprets the archived run."),
        "## The run", "", *report.facts([
            ("Processor", report.processor(document["host"]["processor"],
                                           document["host"]["machine"], protocol["cpu"])),
            ("Compiler", f"{compiler['name']} {compiler['version']}"),
            ("Multiplication kernels", report.kernels(document["runner_metadata"])),
            ("Source", report.source(document["provenance"].get("git"))),
            ("Corpus", f"{report.count(protocol['trials'], 'operand pairs')} per dimension, "
                       f"seed {protocol['seed']}"),
            ("Blocks", f"{protocol['blocks']} per dimension"),
            ("Outcome", outcome.get(document["status"], document["status"])),
        ]), *timing_caps(document),
        "## Reading the tables", "", *report.paragraph(
            "Each algorithm is timed in two modes over the same corpus of operand pairs. In",
            "batch mode an observation makes one validated batch call for the whole corpus,",
            "which puts one product in each SIMD lane at the dimensions where the library has a",
            "batch kernel, and in single mode it makes one validated call for each pair."),
        *report.paragraph(
            "A block takes one observation of every algorithm in every mode, each in a new",
            "process, and the order of these tasks rotates from block to block. A time is the",
            "mean over the blocks, in ns per product, followed in brackets by its two-sided 95%",
            "Student-t interval. A ratio is the geometric mean of the ratios formed within each",
            "block, with the same kind of interval."),
        *report.paragraph(
            "The last two columns of the tables of times compare the measurement with the",
            "library. \"Fastest\" names the algorithm with the lowest mean, or a tie when the",
            "interval of the ratio between the two lowest means contains 1, and \"selected\"",
            "names the algorithm that the library selects automatically in that mode.")]
    for mode in modes:
        lines += [f"## {mode.capitalize()} products", "", "Times are in ns per product.", "",
                  *mode_table(document, mode), ""]
    lines += ["## Quasilinear against the other two algorithms", "", *report.paragraph(
        "Each cell divides the time of the named algorithm by the time of the quasilinear",
        "algorithm, so a value above 1 means that quasilinear was the faster, and the count",
        "after it gives the blocks in which the named algorithm was the faster.")]
    for mode in modes:
        lines += [f"**{mode.capitalize()} mode**", "", *ratio_table(document, mode), ""]
    if len(modes) == 2:
        heads = [report.capitalized(report.algorithm(name)) for name in ALGORITHMS]
        lines += ["## Single products against batches", "", *report.paragraph(
            "Each cell divides the time of a single product by the time of a batched product",
            "of the same algorithm, so a value above 1 means that batching was the faster."),
            "| N | " + " | ".join(heads) + " |", "|---:|" + ":---|" * len(heads)]
        for entry in document["results"]:
            cells = []
            for name in ALGORITHMS:
                ratio = entry["single_over_batch"].get(name)
                cells.append(absent_label(entry["modes"][modes[0]][name]) if ratio is None
                             else report.ratio(ratio))
            lines.append(f"| {entry['dimension']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += kernel_section(document)
    lines += verification(document)
    lines += report.recorded(
        "every observation", "the settings of the run",
        "the hashes of the corpora, the runner, and every source file",
        "the build record with the compiler options")
    path.write_text("\n".join(lines))


def main() -> int:
    arguments = parse_arguments()
    if arguments.protocol != "real":
        try:
            from . import protocols
        except ImportError:
            import protocols
        try:
            return protocols.run(arguments)
        except (ValueError, OSError, RuntimeError) as error:
            raise SystemExit(str(error)) from None
    dimensions = sorted({int(v) for v in arguments.dimensions.split(",")})
    for dimension in dimensions:
        if dimension <= 0 or dimension & (dimension - 1):
            raise SystemExit(f"dimension {dimension} is not a power of two")
    if arguments.cpu is None:
        arguments.cpu = default_cpu()
    if arguments.cpu is not None:
        if not hasattr(os, "sched_setaffinity"):
            raise SystemExit("CPU pinning requires Linux")
        os.sched_setaffinity(0, {arguments.cpu})
    if arguments.output.exists() or arguments.output.with_suffix(".md").exists():
        raise SystemExit(f"refusing to overwrite {arguments.output}")
    identity = provenance(arguments)
    git = git_state(Path(__file__).resolve().parents[1])
    if git["dirty"]:
        print("note: tracked files have uncommitted changes; the recorded commit "
              "does not describe the timed sources exactly", file=sys.stderr)
    runner_metadata = run_json([str(arguments.runner), "--metadata"],
                               arguments.subprocess_timeout)
    cc_limit = int(runner_metadata.get("cariow_cariowa_max_dimension",
                                       CC_MAX_DIMENSION))
    partial_path = arguments.output.with_name(arguments.output.stem + ".partial.json")
    manifest = prepare_corpora(arguments, dimensions)
    verify = arguments.trials if arguments.verify_trials is None else arguments.verify_trials
    rng = random.Random(arguments.seed)
    results_list: list[dict[str, Any]] = []
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    for dimension in dimensions:
        names = available_algorithms(dimension, arguments, cc_limit)
        kernel_names = kernels_at(dimension, runner_metadata)
        tasks = [(name, mode) for mode in arguments.modes
                 for name in [*names, *kernel_names]]
        base_order = list(tasks)
        rng.shuffle(base_order)
        observations: dict[tuple[str, str], list[float]] = {task: [] for task in tasks}
        raw: dict[tuple[str, str], list[dict[str, Any]]] = {task: [] for task in tasks}
        verification: dict[tuple[str, str], Any] = {}
        workspace: dict[str, int] = {}
        defaults: dict[str, str] = {}
        for block in range(arguments.blocks):
            shift = block % len(tasks)
            order = base_order[shift:] + base_order[:shift]
            for name, mode in order:
                command = [str(arguments.runner), "--corpus",
                           str(arguments.corpora / f"corpus-n{dimension}.f64"),
                           "--dimension", str(dimension), "--trials", str(arguments.trials),
                           "--algorithm", name, "--mode", mode, "--repeats", "1",
                           "--warmup", str(arguments.warmup),
                           "--min-time-ms", repr(arguments.min_time_ms),
                           "--verify-trials", str(verify if block == 0 else 0)]
                result = run_json(command, arguments.subprocess_timeout)
                observations[(name, mode)].append(result["observations"][0]["ns_per_operation"])
                raw[(name, mode)].append({"block": block, "order": order.index((name, mode)),
                                          "passes": result["corpus_passes_per_observation"],
                                          **result["observations"][0]})
                workspace[name] = result["workspace_doubles"]
                defaults["default_algorithm"] = result["default_algorithm"]
                defaults["default_batch_algorithm"] = result["default_batch_algorithm"]
                if block == 0:
                    verification[(name, mode)] = result["verification"]
            print(f"N={dimension} block {block + 1}/{arguments.blocks} done", file=sys.stderr)
        entry: dict[str, Any] = {"dimension": dimension, **defaults, "modes": {},
                                 "ratios_vs_quasilinear": {}, "single_over_batch": {}}

        for mode in arguments.modes:
            results: dict[str, Any] = {}
            for name in ALGORITHMS:
                if name not in names:
                    status, reason = absent_status(name, dimension, arguments, cc_limit)
                    results[name] = {"algorithm": name, "status": status,
                                     "reason": reason}
                    continue
                results[name] = task_result(name, mode, observations[(name, mode)], raw[(name, mode)],
                                            verification[(name, mode)], workspace[name])
            entry["modes"][mode] = results
            # The kernels stay apart from the algorithms, whose tables and
            # "fastest" labels compare the three algorithms only
            selected = defaults["default_batch_algorithm" if mode == "batch"
                                else "default_algorithm"]
            for name in kernel_names:
                result = task_result(name, mode, observations[(name, mode)], raw[(name, mode)],
                                     verification[(name, mode)], workspace[name])
                if result["status"] == "ok" and results.get(selected, {}).get("status") == "ok":
                    result["ratio_vs_selected"] = paired_ratio(
                        observations[(name, mode)], observations[(selected, mode)])
                entry.setdefault("kernels", {}).setdefault(mode, {})[name] = result
            entry["ratios_vs_quasilinear"][mode] = {}
            for name in names:
                if name != BASELINE and results[name]["status"] == "ok" \
                        and results[BASELINE]["status"] == "ok":
                    entry["ratios_vs_quasilinear"][mode][name] = paired_ratio(
                        observations[(name, mode)], observations[(BASELINE, mode)])
        if len(arguments.modes) == 2:
            for name in names:
                if all(entry["modes"][mode][name]["status"] == "ok" for mode in MODES):
                    entry["single_over_batch"][name] = paired_ratio(
                        observations[(name, "single")], observations[(name, "batch")])
        results_list.append(entry)
        # Save finished dimensions so an interrupted run keeps its results
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        partial_path.write_text(json.dumps(
            {"schema": "fastcd-benchmark-results-2-partial", "results": results_list},
            indent=2, allow_nan=False))
    document = {
        "schema": "fastcd-benchmark-results-2",
        "status": "verification_failure" if any(
            r["status"] == "verification_failure" for entry in results_list
            for group in (entry["modes"], entry.get("kernels", {}))
            for mode_results in group.values() for r in mode_results.values()) else "ok",
        "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": {"dimensions": dimensions, "trials": arguments.trials, "blocks": arguments.blocks,
                     "warmup": arguments.warmup, "min_time_ms": arguments.min_time_ms,
                     "seed": arguments.seed, "norm_min": arguments.norm_min,
                     "norm_max": arguments.norm_max, "verify_trials": verify,
                     "max_direct_dimension": arguments.max_direct_dimension,
                     "max_cc_dimension": arguments.max_cc_dimension,
                     "cariow_cariowa_supported_dimension": cc_limit,
                     "kernels": {name: supported for name, supported
                                 in runner_metadata.get("kernels", {}).items()
                                 if supported in dimensions},
                     "modes": list(arguments.modes),
                     "cpu": arguments.cpu, "method_order": "the (algorithm, mode) tasks in an order shuffled once and "
                                     "rotated by one position per block"},
        "host": {"machine": platform.machine(), "processor": cpu_name(arguments.cpu),
                 "system": platform.platform(), "python": sys.version.split()[0],
                 "numpy": np.__version__, "cpu_state": cpu_state(arguments.cpu)},
        "runner_metadata": runner_metadata, "provenance": {**identity, "git": git},
        "corpora": manifest, "results": results_list}
    if provenance(arguments) != identity:
        raise SystemExit("executable or build record changed during the run; discard timings")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(document, indent=2, allow_nan=False))
    write_markdown(arguments.output.with_suffix(".md"), document)
    partial_path.unlink(missing_ok=True)
    print(f"wrote {arguments.output} and {arguments.output.with_suffix('.md')}")
    return 0 if document["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
