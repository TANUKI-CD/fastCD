#!/usr/bin/env python3
"""Render the accuracy tables and CSV summary from stability.py results.

The tables compare three products of the same stored operands: S, quasilinear
multiplication with sequential accumulation (the baseline library); B,
quasilinear multiplication with balanced accumulation (the measured library);
and D, direct multiplication. The tables are written to --tables and, with
--document, also into the delimited accuracy section of docs/stability.md,
and the CSV summary to --csv.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
from typing import Any

import report as layout
import stability_archive as archive

ALGORITHMS = ("original_quasilinear", "modified_quasilinear", "direct")
# The names of the input families as the tables print them
FAMILY_NAMES = {
    "gaussian": "Gaussian",
    "uniform": "uniform",
    "rademacher": "Rademacher",
    "sparse_basis": "sparse, one nonzero",
    "sparse_four": "sparse, four nonzero",
    "sparse_eighth": "sparse, N/8 nonzero",
    "correlated_plus": "y = x + 2^-40 noise",
    "correlated_minus": "y = -x + 2^-40 noise",
    "repeated": "y = x",
    "scalar_cancellation": "scalar cancellation",
    "dyadic_cancellation": "dyadic cancellation",
    "long_sum_cancellation": "long-sum cancellation",
    "alternating_magnitude": "alternating magnitudes",
    "scalar_only": "scalar only",
    "imaginary_only": "imaginary only",
    "repeated_blocks": "repeated blocks",
    "recursive_blocks": "recursively signed blocks",
    "zero_divisor": "zero divisor",
    "near_zero_divisor_20": "zero divisor, perturbed by 2^-20",
    "near_zero_divisor_40": "zero divisor, perturbed by 2^-40",
    "near_zero_divisor_52": "zero divisor, perturbed by 2^-52",
    "isotropic": "isotropic",
    "near_isotropic": "isotropic, perturbed by 2^-40",
}


def fmt(value: Any) -> str:
    """Render a statistic, or say that it is undefined for the group."""
    return "undefined" if value is None else f"{value:.3g}"


def median(values: list[float]) -> float:
    import numpy as np

    return float(np.median(values))


def med(rows: list[dict[str, Any]], algorithm: str, key: str) -> float:
    return median([r["algorithms"][algorithm][key] for r in rows])


def share(rows: list[dict[str, Any]], key: str) -> str:
    return f"{sum(r[key] for r in rows) / len(rows):.0%}"


def render(document: dict[str, Any]) -> str:
    """Return the accuracy tables, without section markers."""
    import numpy as np

    if not document.get("completed"):
        raise ValueError("accuracy study did not finish; refusing a partial table")
    lines = layout.paragraph(
        f"The tables summarize {layout.count(len(document['samples']), 'cases')} of the",
        f"{document['profile']} profile, each an operand pair that was multiplied in three",
        "ways: S is the quasilinear product with sequential accumulation, B is the quasilinear",
        "product with balanced accumulation, and D is direct multiplication. docs/stability.md",
        "defines the error measure `eta`, the scalar error, and the families of inputs.")
    for domain in ("real", "complex"):
        dense = [r for r in document["samples"] if r["domain"] == domain and r["family"] in ("gaussian", "uniform")]
        if not dense:
            continue
        title = f"{domain.capitalize()} coefficients"
        lines += [*layout.paragraph(
            f"**{title}, dense inputs.** The three computations on the pooled Gaussian and",
            "uniform families, where \"B better / tied\" gives the share of cases in which B",
            "has a smaller `E_abs` than S and the share in which the two are equal."),
            "| N | Cases | Median eta, S / B / D | 99th percentile of eta, S / B / D "
            "| Largest eta, S / B / D | Median scalar error, S / B / D | B better / tied |",
            "|---:|---:|:---|:---|:---|:---|:---|"]
        for n in sorted({r["dimension"] for r in dense}):
            rows = [r for r in dense if r["dimension"] == n]
            values = []
            for key, operation in (("normalized", np.median), ("normalized", lambda a: np.percentile(a, 99)),
                                   ("normalized", max), ("scalar", np.median)):
                values.append(" / ".join(fmt(operation([r["algorithms"][a][key] for r in rows])) for a in ALGORITHMS))
            lines.append(f"| {n} | {len(rows)} | " + " | ".join(values) + f" | {share(rows, 'improved')} / {share(rows, 'tied')} |")
        lines += ["", *layout.paragraph(
            f"**{title}, growth with the dimension.** The median `eta` of B on dense inputs,",
            "divided by two reference rates of growth, and the relative error of B."),
            "| N | Median eta | eta / (sqrt(N) log2 N) | eta / N | Median relative error "
            "| Largest relative error |",
            "|---:|---:|---:|---:|---:|---:|"]
        for n in sorted({r["dimension"] for r in dense}):
            rows = [r for r in dense if r["dimension"] == n]
            eta = med(rows, "modified_quasilinear", "normalized")
            lines.append(f"| {n} | {fmt(eta)} | {fmt(eta / (math.sqrt(n) * math.log2(n)))} | {fmt(eta / n)} | "
                         f"{fmt(med(rows, 'modified_quasilinear', 'relative'))} | "
                         f"{fmt(max(r['algorithms']['modified_quasilinear']['relative'] for r in rows))} |")
        lines.append("")
        size = min(512, max(r["dimension"] for r in dense))
        selected = [r for r in document["samples"] if r["domain"] == domain and r["dimension"] == size]
        lines += [f"**{title}, every family at dimension {size}.**", "",
                  "| Family | Cases | Median eta, S / B / D | Largest relative error of B "
                  "| B better / tied |",
                  "|:---|---:|:---|---:|:---|"]
        for family in dict.fromkeys(r["family"] for r in selected):
            rows = [r for r in selected if r["family"] == family]
            relative = [r["algorithms"]["modified_quasilinear"]["relative"] for r in rows
                        if r["algorithms"]["modified_quasilinear"]["relative"] is not None]
            values = " / ".join(fmt(med(rows, a, "normalized")) for a in ALGORITHMS)
            lines.append(f"| {FAMILY_NAMES.get(family, family)} | {len(rows)} | {values} | "
                         f"{fmt(max(relative) if relative else None)} | "
                         f"{share(rows, 'improved')} / {share(rows, 'tied')} |")
        lines.append("")
    lines += layout.paragraph(
        "`accuracy-summary.csv` in the study directory gives, for every family at every",
        "dimension, the count, the median, the mean, the 95th and 99th percentiles, and the",
        "largest value of `eta`, the relative and scalar errors, and the shares of improved and",
        "tied cases with Wilson 95% intervals. In a group of fewer than 100 cases the 99th",
        "percentile is close to the largest value and is uncertain.")
    return "\n".join(lines[:-1]) + "\n"


def summary_csv(document: dict[str, Any]) -> str:
    summaries = document["summaries"]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(summaries[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summaries)
    return output.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="stability.py JSON results")
    parser.add_argument("--tables", type=Path, required=True, help="Markdown tables to write")
    parser.add_argument("--csv", type=Path, required=True, help="CSV summary to write")
    parser.add_argument("--document", type=Path, help="docs/stability.md, to update its accuracy section")
    args = parser.parse_args()
    document = json.loads(args.results.read_text())
    tables = render(document)
    args.tables.write_text(tables)
    args.csv.write_text(summary_csv(document))
    if args.document:
        text = args.document.read_text()
        args.document.write_text(archive.replace_section(text, archive.ACCURACY_SECTION, tables))


if __name__ == "__main__":
    main()
