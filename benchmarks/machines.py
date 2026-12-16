#!/usr/bin/env python3
"""Combine the results of several machines into one Markdown report.

Each machine runs benchmark.py and simd.py for itself and writes a JSON file
per protocol. This script reads those files, grouped by a label for each
machine, and writes tables with one column per machine:

  python3 benchmarks/machines.py --output machines.md \\
      x86=results-x86.json x86=simd-x86.json \\
      arm=results-arm.json arm=simd-arm.json mac=simd-mac.json

A label may name a result of the real protocol, a result of the SIMD protocol,
or one of each, and the schema of a file says which it is. From the real
protocol the report gives, per dimension and mode, the fastest algorithm on
each machine beside the default of the library, and what the default costs
relative to the fastest. From the SIMD protocol it gives the speedup of the
widest kernels of each machine over the scalar code, and it compares the
digests of the results, which are equal exactly when the machines computed
the same products bit for bit.

The report takes every number from the JSON files and measures nothing. It
states whether the machines built the same source, which it decides from the
source hashes in their build records, so the comparison does not depend on a
git checkout on each machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

try:
    from . import benchmark as real_benchmark
    from . import simd
except ImportError:  # executed as a script
    import benchmark as real_benchmark
    import simd

layout = real_benchmark.report
REAL_SCHEMA = "fastcd-benchmark-results-2"
SIMD_SCHEMA = "fastcd-simd-report-1"


def source_identity(document: dict[str, Any]) -> str | None:
    """Hash the machine-independent source hashes of a build record."""
    record = (document.get("provenance") or {}).get("build_record") or ""
    marker = "source_sha256:"
    if marker not in record:
        return None
    return hashlib.sha256(record[record.index(marker):].strip().encode()).hexdigest()


def load(arguments: list[str]) -> dict[str, dict[str, Any]]:
    """Read LABEL=PATH arguments into the documents of each machine."""
    machines: dict[str, dict[str, Any]] = {}
    for argument in arguments:
        label, separator, name = argument.partition("=")
        if not separator or not label or not name:
            raise SystemExit(f"expected LABEL=PATH, got {argument!r}")
        path = Path(name)
        data = path.read_bytes()
        document = json.loads(data)
        kinds = {REAL_SCHEMA: "real", SIMD_SCHEMA: "simd"}
        kind = kinds.get(document.get("schema"))
        if kind is None:
            raise SystemExit(f"{path} is not a completed result of benchmark.py or simd.py")
        machine = machines.setdefault(label, {"files": []})
        if kind in machine:
            raise SystemExit(f"{label} has two results of the {kind} protocol")
        machine[kind] = document
        machine["files"].append((path.name, hashlib.sha256(data).hexdigest()))
    return machines


def describe(machine: dict[str, Any]) -> dict[str, str]:
    """Collect the processor, compiler, kernels, and source of one machine."""
    if "real" in machine:
        document = machine["real"]
        metadata = document["runner_metadata"]
        processor = f"{document['host']['processor']} ({document['host']['machine']})"
        compiler = f"{metadata['compiler']['name']} {metadata['compiler']['version']}"
        kernels = layout.kernels(metadata)
        git = document["provenance"].get("git")
    else:
        document = machine["simd"]
        metadata = document["metadata"]
        processor = f"{document['cpu']} ({document['machine']})"
        compiler = str(metadata["compiler"])
        kernels = layout.kernels({"simd": metadata["simd"], "simd_lanes": max(metadata["lanes"])})
        git = document.get("git")
    return {"processor": processor, "compiler": compiler, "kernels": kernels or "not recorded",
            "source": layout.source(git)}


def source_statement(machines: dict[str, dict[str, Any]]) -> list[str]:
    """Say whether every result was built from the same source files."""
    identities = {(label, kind): source_identity(machine[kind])
                  for label, machine in machines.items() for kind in ("real", "simd")
                  if kind in machine}
    if None in identities.values():
        return layout.paragraph("At least one build record has no source hashes, so the sources",
                                "of the results were not compared.")
    if len(set(identities.values())) == 1:
        return layout.paragraph("Every result was built from the same source files, as the",
                                "source hashes in the build records show.")
    groups: dict[str, list[str]] = {}
    for (label, kind), identity in identities.items():
        groups.setdefault(str(identity), []).append(f"{label} ({kind})")
    return layout.paragraph(
        "The results were not all built from the same source files. By the source hashes in",
        "the build records, the results fall into these groups of equal sources:",
        "; ".join(", ".join(group) for group in groups.values()) + ".")


def selected_cost(entry: dict[str, Any], mode: str) -> str:
    """Render the time of the selected algorithm over the lowest mean time."""
    results = entry["modes"][mode]
    selected = entry["default_batch_algorithm" if mode == "batch" else "default_algorithm"]
    verified = sorted((r for r in results.values() if r["status"] == "ok"),
                      key=lambda r: r["summary"]["mean"])
    if selected not in results or results[selected]["status"] != "ok":
        return "not timed"
    if verified[0]["algorithm"] == selected:
        return "fastest"
    return layout.ratio(real_benchmark.paired_ratio(
        results[selected]["observations_ns_per_product"],
        verified[0]["observations_ns_per_product"]))


def real_sections(machines: dict[str, dict[str, Any]]) -> list[str]:
    """Render the tables of the real protocol, one column per machine."""
    labels = [label for label, machine in machines.items() if "real" in machine]
    if not labels:
        return []
    entries = {label: {entry["dimension"]: entry for entry in machines[label]["real"]["results"]}
               for label in labels}
    dimensions = sorted({n for by_dimension in entries.values() for n in by_dimension})
    lines = ["## The automatic selection", "", *layout.paragraph(
        "The tables of this section come from the real protocol, which times the direct,",
        "Cariow-Cariowa, and quasilinear algorithms at each dimension. For each mode, the first",
        "table names the algorithm with the lowest mean time on each machine, or a tie when the",
        "interval of the ratio between the two lowest means contains 1, beside the algorithm",
        "that the library selects. The second gives what that selection costs where another",
        "algorithm had the lowest mean: the time of the selected algorithm divided by the",
        "lowest, as the geometric mean of the ratios within each block with its 95% interval.",
        "The third gives the time of the selected algorithm in ns per product.")]
    for mode in ("batch", "single"):
        timed = [label for label in labels if mode in machines[label]["real"]["protocol"]["modes"]]
        if not timed:
            continue
        key = "default_batch_algorithm" if mode == "batch" else "default_algorithm"
        columns = "| N | " + " | ".join(timed) + " |"
        lines += [f"### {mode.capitalize()} mode", "", "**Fastest algorithm**", "",
                  columns[:-1] + "| Selected |", "|---:|" + ":---|" * (len(timed) + 1)]
        for n in dimensions:
            cells = [real_benchmark.fastest_label(entries[label][n]["modes"][mode])
                     if n in entries[label] else "" for label in timed]
            selected = list(dict.fromkeys(layout.algorithm(entries[label][n][key])
                                          for label in timed if n in entries[label]))
            lines.append(f"| {n} | " + " | ".join(cells) + f" | {' / '.join(selected)} |")
        lines += ["", "**Selected algorithm over the fastest**", "",
                  columns, "|---:|" + ":---|" * len(timed)]
        for n in dimensions:
            cells = [selected_cost(entries[label][n], mode) if n in entries[label] else ""
                     for label in timed]
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines += ["", "**Time of the selected algorithm, ns per product**", "",
                  columns, "|---:|" + "---:|" * len(timed)]
        for n in dimensions:
            cells = []
            for label in timed:
                result = entries[label][n]["modes"][mode].get(entries[label][n][key]) \
                    if n in entries[label] else None
                cells.append(f"{result['summary']['mean']:.2f}"
                             if result is not None and result["status"] == "ok" else "")
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def widest(document: dict[str, Any]) -> int:
    """Return the largest lane count that a SIMD result timed."""
    return max(document["metadata"]["lanes"])


def agreement(machines: dict[str, dict[str, Any]], labels: list[str]) -> list[str]:
    """Compare the results digests of the machines that ran the same products."""
    documents = [machines[label]["simd"] for label in labels]
    lines = ["## Agreement of the results", "", *layout.paragraph(
        "Each machine reports a digest of its scalar results, and its own run already checked",
        "that every lane count returns those bits."),
        "| Machine | Results digest |", "|:---|:---|"]
    lines += [f"| {label} | `{document['results_digest']}` |"
              for label, document in zip(labels, documents, strict=True)]
    lines.append("")
    products = {tuple((run["dimension"], run["trials"]) for run in document["runs"])
                for document in documents}
    digests = {document["results_digest"] for document in documents}
    if len(labels) < 2:
        return lines
    if len(products) > 1:
        return lines + layout.paragraph(
            "The machines did not run the same dimensions and corpus, so their digests cannot",
            "be compared.")
    if len(digests) == 1:
        return lines + layout.paragraph(
            "The machines ran the same dimensions and corpus and report the same digest, so all",
            "of them computed the same products bit for bit.")
    return lines + layout.paragraph(
        "The machines ran the same dimensions and corpus and report different digests, so",
        "their products differ in at least one bit.")


def simd_sections(machines: dict[str, dict[str, Any]]) -> list[str]:
    """Render the speedups of the widest kernels, one column per machine."""
    labels = [label for label, machine in machines.items() if "simd" in machine]
    if not labels:
        return []
    lines = ["## The SIMD kernels", "", *layout.paragraph(
        "The tables of this section come from the SIMD protocol. Each cell divides the time of",
        "the scalar code on a machine by the time of the widest kernels that its processor",
        "runs, as the geometric mean of the ratios within each block with its 95% interval, so",
        "a value above 1 means that the kernels were the faster. A machine whose build has no",
        "kernels has no column.")]
    columns = [label for label in labels if widest(machines[label]["simd"]) > 1]
    for operation in simd.OPERATIONS:
        rows: dict[int, dict[str, str]] = {}
        for label in columns:
            document = machines[label]["simd"]
            for run in document["runs"]:
                stats = run["summary"].get(operation)
                if stats is not None:
                    cell = simd.speedup(stats, widest(document))
                    rows.setdefault(run["dimension"], {})[label] = cell
        if not any(cell for row in rows.values() for cell in row.values()):
            continue
        heads = [f"{label}, {widest(machines[label]['simd'])} lanes" for label in columns]
        lines += [f"### {simd.TITLES[operation]}", "",
                  "| N | " + " | ".join(heads) + " |", "|---:|" + ":---|" * len(columns)]
        for n in sorted(rows):
            lines.append(f"| {n} | " + " | ".join(rows[n].get(label, "") for label in columns)
                         + " |")
        lines.append("")
    return lines + agreement(machines, labels)


def render(machines: dict[str, dict[str, Any]]) -> str:
    """Render the whole report."""
    lines = ["# fastCD multiplication on several machines", "", *layout.paragraph(
        "This report puts the results of several machines side by side, each machine having",
        "measured itself with the real protocol, the SIMD protocol, or both. It shows whether",
        "the algorithm that the library selects automatically is the fastest on every machine,",
        "what the SIMD kernels gain on each, and whether the machines computed the same",
        "products bit for bit. The report of each machine, next to its JSON file, gives the",
        "settings of its run and the interval of every time."),
        "## The machines", "",
        "| Machine | Processor | Compiler | Multiplication kernels | Source |",
        "|:---|:---|:---|:---|:---|"]
    for label, machine in machines.items():
        row = describe(machine)
        lines.append(f"| {label} | {row['processor']} | {row['compiler']} | {row['kernels']} | "
                     f"{row['source']} |")
    lines += ["", *source_statement(machines)]
    lines += real_sections(machines)
    lines += simd_sections(machines)
    lines += ["## Input files", "", "| Machine | File | SHA-256 |", "|:---|:---|:---|"]
    for label, machine in machines.items():
        lines += [f"| {label} | {name} | `{digest}` |" for name, digest in machine["files"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="Markdown report to write")
    parser.add_argument("results", nargs="+", metavar="LABEL=PATH",
                        help="a result of benchmark.py or simd.py and the label of its machine")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.write_text(render(load(args.results)), encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
