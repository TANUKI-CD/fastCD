"""Define the files of a stability study directory and generate its summaries.

A study directory holds published files at its top level, which are
distributed with the repository, and raw results, corpora, and logs under
raw/, which stay on the machine that ran the study and are excluded from Git
and the source distributions. This module names both sets of files, writes
and reads SHA256SUMS, which covers both, computes the key figures and the
README from the results, and extracts or replaces the delimited sections of
docs/stability.md. It uses only the standard library, so that
tools/check_stability_archives.py can import it without NumPy.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

import report as layout

RAW = "raw"
# The format of the generated tables and README. A study records the format it
# was written in, and the checker regenerates the tables only of studies in
# the current format, since the files of an older study must not change.
REPORT_FORMAT = 2
ACCURACY_SECTION = "STABILITY ACCURACY"
SPEED_SECTION = "STABILITY SPEED PERFORMANCE"
SECTION_FILES = {ACCURACY_SECTION: "accuracy-tables.md", SPEED_SECTION: "speed-tables.md"}

PUBLISHED = {
    "README.md": "This description, generated from the results.",
    "SHA256SUMS": "The SHA-256 of every file of the study, the raw files included.",
    "study.json": "The two commits, the command, the host and software, the source hashes of the measured commit, and every step with its duration.",
    "builds.json": "The configure and build commands, the build records, the kernels that each library selects, and the SHA-256 of every library and runner.",
    "key-figures.json": "The figures that docs/stability.md quotes, computed from the results.",
    "accuracy-tables.md": "The accuracy tables that docs/stability.md shows.",
    "accuracy-summary.csv": "The error statistics of every domain, dimension, family, and algorithm.",
    "ties.json": "The exact comparison of the cases whose errors round to the same binary64 value in both builds.",
    "agreement.json": "The bitwise comparison of scalar, SIMD, single, and batched products, with the kernels that ran.",
    "release.json": "The bitwise comparison of the products of the measured build with those of an earlier release, on the stored operand pairs and on further Gaussian pairs.",
    "cc-accuracy-summary.json": "The Cariow-Cariowa errors of the two builds: the counts of improved, worsened, and tied cases, and statistics by dimension and family.",
    "speed-tables.md": "The times of the quasilinear product in the two builds.",
    "speed-summary.csv": "The medians and paired ratios behind that table.",
    "cc-speed-tables.md": "The times of the Cariow-Cariowa products in the two builds.",
    "cc-speed-summary.csv": "The medians and paired ratios of the Cariow-Cariowa, quasilinear, and direct times.",
    "block-size-tables.md": "The times of the quasilinear product with blocks of 4, 8, and 16 terms.",
    "block-size-summary.csv": "The medians and paired ratios behind that table.",
    "PLOTS.md": "The description of the six charts and the command that drew them.",
    "plot-data.json": "Every plotted value, with its cases, its count, and its bootstrap interval.",
    "plot-data.csv": "Every plotted value as a table.",
}
FIGURES = ("relative-error-real", "relative-error-complex", "speed-real-single", "speed-real-batch",
           "speed-complex-single", "speed-complex-batch")
FIGURE_FORMATS = ("svg", "pdf", "png")
STEPS = {
    "build-baseline-simd": "Build the baseline library.",
    "build-baseline-scalar": "Build the baseline library without the SIMD kernels.",
    "build-balanced-simd": "Build the measured library.",
    "build-balanced-scalar": "Build the measured library without the SIMD kernels.",
    "build-block-4": "Build the measured library with blocks of 4 terms, without the SIMD kernels.",
    "build-block-16": "Build the measured library with blocks of 16 terms, without the SIMD kernels.",
    "build-release-simd": "Build the library of the earlier release.",
    "accuracy": "Measure the error of every case against the exact product.",
    "accuracy-tables": "Write the accuracy tables and their CSV summary.",
    "ties": "Compare exactly the cases whose recorded errors are equal.",
    "agreement": "Compare scalar, SIMD, single, and batched products bit for bit.",
    "release": "Compare the products of the measured build and of the earlier release bit for bit.",
    "cc-accuracy": "Compare the Cariow-Cariowa errors of the two builds.",
    "speed": "Time the quasilinear product of the two builds.",
    "speed-tables": "Write the timing table and its CSV summary.",
    "cc-speed": "Time the Cariow-Cariowa products of the two builds.",
    "block-size": "Time the quasilinear product with blocks of 4, 8, and 16 terms.",
    "plots": "Time the algorithms of the measured build and draw the six charts.",
}
RAW_FILES = {
    "accuracy.json": "Every case of the accuracy measurements: the operand hashes, the seeds, and the error measures of each product.",
    "accuracy-corpus.npz": "The stored operands of the accuracy measurements.",
    "cc-accuracy.json": "Every compared Cariow-Cariowa case.",
    "speed.json": "Every timing observation of the quasilinear product in the two builds.",
    "speed-corpora/": "The operands of those timings.",
    "cc-speed.json": "Every timing observation of the Cariow-Cariowa comparison.",
    "cc-speed-corpora/": "The operands of the Cariow-Cariowa timings.",
    "block-size.json": "Every timing observation of the block sizes.",
    "block-size-corpora/": "The operands of the block-size timings.",
    "plot-timings.json": "Every timing observation behind the speed charts.",
    "plot-corpora/": "The operands of the chart timings.",
    "logs/": "The log of the study and the output of every step and build.",
}


def published_names() -> list[str]:
    figures = [f"{name}.{extension}" for name in FIGURES for extension in FIGURE_FORMATS]
    return [*PUBLISHED, *figures]


# ---------- Delimited sections of docs/stability.md ----------

def markers(label: str) -> tuple[str, str]:
    return f"<!-- BEGIN {label} -->", f"<!-- END {label} -->"


def extract_section(text: str, label: str) -> str:
    """Return the text between a pair of section markers, normalized."""
    start, end = markers(label)
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"document needs exactly one {start} and one {end}")
    body = text.split(start, 1)[1].split(end, 1)[0]
    return body.strip("\n") + "\n"


def replace_section(text: str, label: str, body: str) -> str:
    start, end = markers(label)
    extract_section(text, label)
    before, rest = text.split(start, 1)
    after = rest.split(end, 1)[1]
    return f"{before}{start}\n\n{body.strip(chr(10))}\n\n{end}{after}"


# ---------- Checksums ----------

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_checksums(directory: Path) -> int:
    """Write SHA256SUMS for every other file in the study directory."""
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    lines = [f"{sha256(p)}  {p.relative_to(directory).as_posix()}\n" for p in files]
    (directory / "SHA256SUMS").write_text("".join(lines))
    return len(lines)


def read_checksums(directory: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or len(digest) != 64 or name.startswith("/") or ".." in Path(name).parts:
            raise ValueError(f"malformed SHA256SUMS line in {directory}: {line!r}")
        if name in entries:
            raise ValueError(f"duplicate SHA256SUMS entry in {directory}: {name}")
        entries[name] = digest
    return entries


def is_raw(name: str) -> bool:
    return name == RAW or name.startswith(RAW + "/")


# ---------- Key figures ----------

def _median(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _case(row: dict[str, Any]) -> dict[str, Any]:
    return {"key": row["key"], "domain": row["domain"], "dimension": row["dimension"], "family": row["family"]}


def accuracy_figures(document: dict[str, Any]) -> dict[str, Any]:
    samples = document["samples"]
    names = {"S": "original_quasilinear", "B": "modified_quasilinear", "D": "direct"}

    def eta(row: dict[str, Any], label: str) -> float | None:
        value: float | None = row["algorithms"][names[label]]["normalized"]
        return value

    figures: dict[str, Any] = {"pairs": len(samples)}
    for domain in ("real", "complex"):
        rows = [r for r in samples if r["domain"] == domain]
        if not rows:
            continue
        dense = [r for r in rows if r["family"] in ("gaussian", "uniform")]
        ratios = []
        for n in sorted({r["dimension"] for r in dense}):
            group = [r for r in dense if r["dimension"] == n]
            ratios.append({"dimension": n, "median_eta_B_over_D":
                           _median([eta(r, "B") for r in group]) / _median([eta(r, "D") for r in group])})
        largest = {label: max((r for r in rows if eta(r, label) is not None), key=lambda r, label=label: eta(r, label))
                   for label in names}
        pooled = [r for r in dense if r["dimension"] >= 32]
        worse = [r for r in rows if not r["improved"] and not r["tied"]]
        by_difference = max(worse, key=lambda r: eta(r, "B") - eta(r, "S"), default=None)
        size = min(512, max(r["dimension"] for r in rows))

        def family_medians(family: str, n: int = size, group: list[dict[str, Any]] = rows) -> dict[str, Any] | None:
            selected = [r for r in group if r["family"] == family and r["dimension"] == n]
            if not selected:
                return None
            return {"dimension": n, "samples": len(selected),
                    **{f"median_eta_{label}": _median([eta(r, label) for r in selected]) for label in names},
                    **{f"median_relative_{label}": _median([r["algorithms"][names[label]]["relative"] for r in selected])
                       for label in names},
                    **{f"median_chi_{label}": _median([r["algorithms"][names[label]]["chi"] for r in selected])
                       for label in names}}

        figures[domain] = {
            "pairs": len(rows), "families": len({r["family"] for r in rows}),
            "dense_median_eta_B_over_D": ratios,
            "dense_median_eta_B_over_D_maximum": max(ratios, key=lambda r: r["median_eta_B_over_D"]) if ratios else None,
            "largest_eta": {label: {**_case(row), "eta": eta(row, label)} for label, row in largest.items()},
            "dense_from_32": {"pairs": len(pooled),
                              "B_better": sum(r["improved"] for r in pooled) / len(pooled) if pooled else None,
                              "B_worse": sum(not r["improved"] and not r["tied"] for r in pooled) / len(pooled) if pooled else None},
            "largest_increase_B_over_S": None if by_difference is None else
            {**_case(by_difference), "eta_S": eta(by_difference, "S"), "eta_B": eta(by_difference, "B")},
            "long_sum_cancellation": family_medians("long_sum_cancellation"),
            "repeated_blocks": family_medians("repeated_blocks"),
            "near_zero_divisor_52": family_medians("near_zero_divisor_52"),
        }
    return figures


def speed_figures(result: dict[str, Any]) -> dict[str, Any]:
    rows = result["summary"]

    def span(selected: list[dict[str, Any]], key: str) -> list[float] | None:
        values = [r[key] for r in selected]
        return [min(values), max(values)] if values else None

    def pick(domain: str, backend: str, minimum: int = 0, n: int | None = None) -> list[dict[str, Any]]:
        return [r for r in rows if r["domain"] == domain and r["backend"] == backend
                and r["dimension"] >= minimum and (n is None or r["dimension"] == n)]

    dimensions = sorted({r["dimension"] for r in rows if r["domain"] == "complex"})
    largest_real = max((r["dimension"] for r in rows if r["domain"] == "real"), default=None)
    return {
        "ratios": [{key: r[key] for key in ("domain", "backend", "mode", "dimension", "balanced_over_sequential",
                                           "balanced_over_sequential_95ci", "direct_control")} for r in rows],
        "real_simd_from_64": span(pick("real", "simd", 64), "balanced_over_sequential"),
        "real_scalar_from_64": span(pick("real", "scalar", 64), "balanced_over_sequential"),
        "complex_by_dimension": {str(n): span([r for r in rows if r["domain"] == "complex" and r["dimension"] == n],
                                              "balanced_over_sequential") for n in dimensions},
        "direct_control_real": span([r for r in rows if r["domain"] == "real"], "direct_control"),
        "direct_control_complex": span([r for r in rows if r["domain"] == "complex"], "direct_control"),
        "direct_over_balanced_real_largest": None if largest_real is None else
        {"dimension": largest_real, **{r["mode"]: r["direct_over_balanced"] for r in pick("real", "simd", n=largest_real)}},
        "backends": sorted({r["backend"] for r in rows}),
    }


def cc_speed_figures(result: dict[str, Any]) -> dict[str, Any]:
    rows = [r for r in result["summary"] if r["algorithm"] == "cariow_cariowa"]
    controls = [r["measured_over_baseline"] for r in result["summary"] if r["algorithm"] == "direct"]
    return {
        "ratios": [{key: r[key] for key in ("backend", "mode", "dimension", "measured_over_baseline",
                                           "measured_over_baseline_95ci")} for r in rows],
        "direct_control": [min(controls), max(controls)] if controls else None,
    }


def block_size_figures(result: dict[str, Any]) -> dict[str, Any]:
    figures: dict[str, Any] = {}
    for size in result["block_sizes"]:
        if size == result["reference_block_size"]:
            continue
        key = f"ratio_{size}_over_{result['reference_block_size']}"
        for domain in ("real", "complex"):
            values = [r[key] for r in result["summary"] if r["domain"] == domain]
            if values:
                figures[f"{key}_{domain}"] = [min(values), max(values)]
        figures[key] = [{"domain": r["domain"], "mode": r["mode"], "dimension": r["dimension"], "ratio": r[key]}
                        for r in result["summary"]]
    return figures


def key_figures(directory: Path) -> dict[str, Any]:
    """Collect the figures quoted in docs/stability.md from a finished study."""
    def load(name: str) -> dict[str, Any]:
        data: dict[str, Any] = json.loads((directory / name).read_text())
        return data

    cc_accuracy = load("cc-accuracy-summary.json")
    ties = load("ties.json")
    agreement = load("agreement.json")
    return {
        "schema": "fastcd-stability-key-figures-1",
        "accuracy": accuracy_figures(load(f"{RAW}/accuracy.json")),
        "ties": {key: ties[key] for key in ("recorded_ties", "identical_outputs", "equal_exact_errors",
                                            "balanced_smaller", "sequential_smaller", "unresolved_by_family")},
        "cc_accuracy": {key: cc_accuracy[key] for key in ("aggregate", "dense_by_dimension", "largest_baseline",
                                                          "largest_measured", "largest_increase")},
        "speed": speed_figures(load(f"{RAW}/speed.json")),
        "cc_speed": cc_speed_figures(load(f"{RAW}/cc-speed.json")),
        "block_size": block_size_figures(load(f"{RAW}/block-size.json")),
        "agreement": {"counts": agreement["counts"], "mismatches": len(agreement["mismatches"]),
                      "kernels": agreement.get("kernels")},
    }


# ---------- README ----------

def _duration(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest:02d} s" if minutes else f"{rest} s"


def _build_line(record: str, key: str) -> str:
    for line in record.splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1]
    return ""


def readme(directory: Path) -> str:
    """Generate the README of a finished study directory."""
    study = json.loads((directory / "study.json").read_text())
    builds = json.loads((directory / "builds.json").read_text())
    environment = study["environment"]
    record = builds["builds"]["balanced-simd"]["build_record"]
    selected = builds["builds"]["balanced-simd"].get("kernels")
    flags = " ".join(part for part in (_build_line(record, "configuration_flags"), _build_line(record, "options")) if part)
    accuracy_cpu = study["accuracy_cpu"] if study["accuracy_cpu"] is not None else "not pinned"
    scripts = ("the scripts of the measured commit" if study["tools"] == "measured commit"
               else f"the scripts in `{study['tools']}` instead of those of the measured commit")
    lines = [f"# Stability study of {study['date']}", ""]
    if study["profile"] != "full":
        lines += layout.paragraph(f"**This is a {study['profile']} run, made to test the tooling,",
                                  "and its numbers are not results.**")
    lines += [*layout.paragraph(
        "fastCD adds the long sums of the quasilinear product by balanced accumulation, in",
        "blocks of eight terms whose totals are combined pairwise, instead of adding them in",
        "sequence. This study measures what that order does to the error of a product and what",
        "it costs in time, by comparing two builds of the library that differ in it.",
        "[docs/stability.md](../../docs/stability.md) defines the error measures and",
        "interprets the results."),
        "## The two builds", "",
        *layout.item("Baseline", f"commit `{study['baseline_commit']}`, which adds the long sums "
                                 "in sequence."),
        *layout.item("Measured", f"commit `{study['commit']}`, which adds them by balanced "
                                 "accumulation."),
        "", *layout.paragraph(
            "Both commits contain the same direct multiplication, and the study checks that the",
            "two builds return identical direct products on every stored operand pair. Direct",
            "multiplication therefore serves twice: its error is the one that the quasilinear",
            "errors are compared with, and the ratio of its times in the two builds shows the",
            "noise between them."),
        "## What the study measures", "",
        *layout.item("Accuracy", "the error of the quasilinear product of both builds and of the "
                                 "direct product, against the exact product, on every case "
                                 "(`accuracy-tables.md`, `accuracy-summary.csv`)."),
        *layout.item("Ties", "an exact comparison of the cases in which the errors of the two "
                             "builds round to the same binary64 value (`ties.json`)."),
        *layout.item("Agreement", "a check that the scalar code, the SIMD kernels, single "
                                  "products, and batches return identical bits on every stored "
                                  "operand pair (`agreement.json`)."),
        *(layout.item("Earlier release", "a check that each named algorithm of the measured build "
                                         "returns the bits of an earlier release, on every stored "
                                         "operand pair and on further Gaussian pairs "
                                         "(`release.json`).")
          if (directory / "release.json").exists() else []),
        *layout.item("Cariow-Cariowa", "the errors and the times of Cariow-Cariowa products in "
                                       "the two builds, whose correction sums also differ in "
                                       "their order (`cc-accuracy-summary.json`, "
                                       "`cc-speed-tables.md`)."),
        *layout.item("Cost", "the times of the quasilinear product in the two builds "
                             "(`speed-tables.md`)."),
        *layout.item("Block size", "the times of the quasilinear product of the measured commit "
                                   "with blocks of 4, 8, and 16 terms (`block-size-tables.md`)."),
        *layout.item("Charts", "the median relative error and the speed of each algorithm of the "
                               "measured build (`PLOTS.md`)."),
        "", *layout.paragraph(
            "The accuracy measurements use the default builds, whose SIMD kernels return the bits",
            "of the scalar code, as the agreement check confirms. The timings that compare two",
            "builds use builds without the SIMD kernels of multiplication",
            "(`FASTCD_DISABLE_SIMD=1`), because the two commits can differ in those kernels as",
            "well as in the order of their sums, and because the kernels of the quasilinear",
            "product exist only for blocks of 8."),
        "## Host and software", "", *layout.facts([
            ("Processor", environment["cpu_model"]),
            ("Operating system", environment["platform"]),
            ("Compiler", f"{environment.get('compiler') or _build_line(record, 'version')} "
                         f"(`{_build_line(record, 'compiler')}`)"),
            ("Library flags", f"`{flags}`"),
            ("Multiplication kernels", f"{selected['name']}, {selected['lanes']} lanes"
                                       if selected else None),
            ("Python", environment["python"].split()[0]),
            ("NumPy, gmpy2, and MPFR", f"{environment['numpy']}, {environment['gmpy2']}, and "
                                       f"{environment['mpfr'].removeprefix('MPFR ')}"),
            ("Matplotlib", environment["matplotlib"]),
            ("Logical CPU of the timings", str(study["timing_cpu"])),
            ("Logical CPU of the accuracy measurements", str(accuracy_cpu)),
        ]),
        "## How it was produced", "", *layout.paragraph(
            "`benchmarks/stability_study.py` checked out both commits as clean worktrees, built",
            f"them, and ran the steps below with {scripts}."),
        "```sh", study["command_line"], "```", "",
        "| Step | What it does | Duration |", "|:---|:---|---:|",
    ]
    for name, step in study["steps"].items():
        lines.append(f"| {name} | {STEPS.get(name, '')} | {_duration(step['seconds'])} |")
    lines += ["", "## Published files", "",
              "These files are part of the repository and of the source distributions.", "",
              "| File | Contents |", "|:---|:---|"]
    for name, description in PUBLISHED.items():
        # README.md and SHA256SUMS are written after this text is generated
        if name in ("README.md", "SHA256SUMS") or (directory / name).exists():
            lines.append(f"| `{name}` | {description} |")
    if all((directory / f"{name}.{extension}").exists() for name in FIGURES for extension in FIGURE_FORMATS):
        lines.append("| `relative-error-*`, `speed-*` | The six charts that PLOTS.md describes, "
                     "each as SVG, PDF, and PNG. |")
    lines += ["", "## Raw files", "", *layout.paragraph(
        f"The files under `{RAW}/` stay on the machine that ran the study. Git and the source",
        "distributions leave them out, and `SHA256SUMS` lists them, so a copy can be checked."),
        "| Path | Contents |", "|:---|:---|"]
    for name, description in RAW_FILES.items():
        if (directory / RAW / name.rstrip("/")).exists():
            lines.append(f"| `{RAW}/{name}` | {description} |")
    lines += ["", "## Checking the study", "",
              "From the repository root:", "",
              "```sh", "python3 tools/check_stability_archives.py", "```", "",
              *layout.paragraph(
                  "The checker compares every published file with `SHA256SUMS`, compares the",
                  "tables in docs/stability.md with the tables in the newest study, and, where",
                  "the git history is available, compares the source files of the measured commit",
                  "with the hashes in `study.json`. With `--full` it also requires the raw files,",
                  "checks their hashes, and regenerates the tables of this study from the raw",
                  "results.")]
    return "\n".join(lines)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("key-figures", "readme", "checksums"), help="what to write: the key figures, the README, or SHA256SUMS")
    parser.add_argument("directory", type=Path, help="study directory")
    args = parser.parse_args()
    if args.action == "key-figures":
        figures = key_figures(args.directory)
        (args.directory / "key-figures.json").write_text(json.dumps(figures, indent=2, allow_nan=False) + "\n")
    elif args.action == "readme":
        (args.directory / "README.md").write_text(readme(args.directory))
    else:
        print(f"{write_checksums(args.directory)} files listed in {args.directory / 'SHA256SUMS'}")


if __name__ == "__main__":
    main()
