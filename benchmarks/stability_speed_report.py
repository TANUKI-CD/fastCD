"""Render the timing table of sequential and balanced accumulation.

The table, computed from stability_speed.py results, is written to --tables
and, with --document, also into the delimited timing section of
docs/stability.md, and a CSV summary to --csv.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any

import report as layout
import stability_archive as archive

FIELDS = (
    "domain", "backend", "mode", "dimension", "sequential_quasilinear_ns", "balanced_quasilinear_ns",
    "balanced_over_sequential", "balanced_over_sequential_95ci", "sequential_direct_ns",
    "balanced_direct_ns", "direct_control", "direct_control_95ci", "direct_over_balanced",
)


def render(data: dict[str, Any]) -> str:
    """Return the timing table, without section markers."""
    if not data["completed"]:
        raise ValueError("timing study did not finish; refusing a partial table")
    cpus = ", ".join(map(str, data["affinity"]))
    lines = [*layout.paragraph(
        "The table gives the time of the quasilinear product in two builds that differ only in",
        "the order of its long sums: the baseline adds them in sequence, and the measured build",
        "adds them by balanced accumulation. Both builds are without the SIMD kernels of",
        "multiplication, so that the order of the sums is the only difference between their",
        "quasilinear products."),
        *layout.paragraph(
        f"The times are medians over {data['blocks']} paired blocks on logical CPU {cpus}, in",
        "ns per product, where a block times the same operands with both builds. \"Balanced /",
        "sequential\" is the median of the ratios within each block, with a paired bootstrap",
        "95% interval, so a value above 1 is the cost of balanced accumulation. The two builds",
        "contain the same direct multiplication, and \"direct control\" is the same ratio for",
        "the direct product, which shows the noise between the builds. \"Direct / balanced\"",
        "compares direct multiplication with the quasilinear product of the measured build, and",
        "a value above 1 means that the quasilinear product was the faster."),
        "| Coefficients | Mode | N | Sequential, ns | Balanced, ns | Balanced / sequential "
        "| Direct, ns | Direct / balanced | Direct control |",
        "|:---|:---|---:|---:|---:|:---|---:|---:|---:|",
    ]
    for row in data["summary"]:
        lines.append(
            f"| {row['domain']} | {row['mode']} | {row['dimension']} | "
            f"{row['sequential_quasilinear_ns']:.4g} | {row['balanced_quasilinear_ns']:.4g} | "
            f"{layout.interval(row['balanced_over_sequential'], row['balanced_over_sequential_95ci'])} | "
            f"{row['balanced_direct_ns']:.4g} | {row['direct_over_balanced']:.3f} | "
            f"{row['direct_control']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def summary_csv(data: dict[str, Any]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(data["summary"])
    return output.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="stability_speed.py JSON results")
    parser.add_argument("--tables", type=Path, required=True, help="Markdown table to write")
    parser.add_argument("--csv", type=Path, required=True, help="CSV summary to write")
    parser.add_argument("--document", type=Path, help="docs/stability.md, to update its timing section")
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    table = render(data)
    args.tables.write_text(table)
    args.csv.write_text(summary_csv(data))
    if args.document:
        text = args.document.read_text()
        args.document.write_text(archive.replace_section(text, archive.SPEED_SECTION, table))


if __name__ == "__main__":
    main()
