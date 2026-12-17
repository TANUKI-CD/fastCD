"""Shared pieces of the Markdown reports that the benchmark scripts write.

Every report has the same parts in the same order: an opening paragraph that
says what was measured and why, a table of the facts of the run, the
definitions that its tables need, the tables, the checks made outside the
timers, and the contents of the JSON file beside it. This module formats the
parts that the reports have in common, so that they use the same names for
algorithms, fields, kernels, and sources and the same form for an interval.
It uses only the standard library.
"""

from __future__ import annotations

import re
import textwrap
from typing import Any

WIDTH = 80
ALGORITHM_NAMES = {
    "direct": "direct",
    "cariow_cariowa": "Cariow-Cariowa",
    "quasilinear": "quasilinear",
    # A specialized kernel, which the reports keep apart from the algorithms
    "octonion_rank44": "octonion kernel of rank 44",
}
# The values a runner stores where it timed no packed finite-field backend
UNNAMED_BACKENDS = (None, "complex_quasilinear", "field_mul", "finite_shared_dispatch",
                    "not reported")


def wrap(text: str, indent: str = "") -> list[str]:
    """Wrap text at WIDTH columns without breaking a line inside a code span."""
    # A placeholder stands for the spaces of a code span while the text is wrapped
    joined = re.sub(r"`[^`]*`", lambda span: span.group().replace(" ", "\0"),
                    " ".join(text.split()))
    lines = textwrap.wrap(joined, WIDTH, subsequent_indent=indent, break_long_words=False,
                          break_on_hyphens=False)
    return [line.replace("\0", " ") for line in lines]


def paragraph(*parts: str) -> list[str]:
    """Wrap one paragraph at WIDTH columns and end it with a blank line."""
    return [*wrap(" ".join(parts)), ""]


def item(label: str, text: str) -> list[str]:
    """Wrap one list item that opens with a bold label."""
    return wrap(f"- **{label}:** {text}", "  ")


def facts(rows: list[tuple[str, str | None]]) -> list[str]:
    """Render the facts of a run as a table of two columns, skipping absent ones."""
    return ["| | |", "|:---|:---|",
            *(f"| {name} | {value} |" for name, value in rows if value is not None), ""]


def capitalized(text: str) -> str:
    """Capitalize the first letter of a table heading and keep the rest."""
    return text[:1].upper() + text[1:]


def algorithm(name: str) -> str:
    """Return the name of an algorithm as prose and table headings print it."""
    return ALGORITHM_NAMES.get(name, name)


def field(characteristic: int, degree: int) -> str:
    """Name the coefficient field of a run: C, F(p), or F(p^d)."""
    if not characteristic:
        return "C"
    return f"F({characteristic})" if degree == 1 else f"F({characteristic}^{degree})"


def interval(mean: float, ci: list[float | None], digits: int = 3) -> str:
    """Render a value followed by its interval in brackets, if it has one."""
    low, high = ci
    if low is None or high is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def ratio(value: dict[str, Any], digits: int = 3) -> str:
    """Render a paired ratio as its geometric mean and 95% interval."""
    return interval(value["geometric_mean"], value["ci95"], digits)


def processor(name: str, machine: str | None, cpu: int | None) -> str:
    """Name the processor of a run and the logical CPU it was pinned to."""
    architecture = f" ({machine})" if machine else ""
    pinned = "not pinned" if cpu is None else f"logical CPU {cpu}"
    return f"{name}{architecture}, {pinned}"


def kernels(metadata: dict[str, Any]) -> str | None:
    """Name the multiplication kernels that a runner reports, if it does.

    The value is the instruction set and the lane count of the kernels in use,
    or a statement that the build has only the scalar code. A runner built
    before the library could report its kernels gives None.
    """
    name = metadata.get("simd")
    if name is None:
        return None
    if name == "scalar":
        return "none, the build has only the scalar code"
    return f"{name}, {metadata['simd_lanes']} lanes"


def source(git: dict[str, Any] | None) -> str:
    """Describe the measured source by its commit and the state of the tree."""
    if not git or not git.get("commit"):
        return "not a git checkout"
    changed = ", with uncommitted changes" if git.get("dirty") else ""
    return f"commit `{git['commit'][:12]}`{changed}"


def count(number: int, noun: str) -> str:
    """Render a count with thousands separators and its noun."""
    return f"{number:,} {noun}"


def backends(runs: list[dict[str, Any]], key: str, row: str) -> list[str]:
    """Render the section that names the packed backend of each finite-field cell.

    *key* names the field of a run that holds the backend, and *row* says
    which rows of the report the table describes. Runs over C, runs of single
    field multiplications, and results of runners that did not ask the library
    for the backend have no row, and without rows there is no section.
    """
    rows = list(dict.fromkeys(
        (field(run["char"], run["deg"]), run["dimension"], run[key])
        for run in runs if run.get(key) not in UNNAMED_BACKENDS
    ))
    if not rows:
        return []
    return [
        "## Finite-field backends", "",
        *paragraph(
            "From dimension 16 on, fastCD's quasilinear product over a finite field runs in a",
            "packed *backend*, a kernel that holds several field elements in one SIMD register,",
            "and the library selects the backend from the field, the dimension, and the",
            f"instruction sets of the processor. The table names the backend behind {row} by",
            "its enumerator in `src/finite/finite_backend.h`, where `generic` is the portable",
            "code that serves the cells without a packed backend."),
        "| Field | N | Backend |", "|:---|---:|:---|",
        *(f"| {name} | {dimension} | `{backend}` |" for name, dimension, backend in rows), "",
    ]


def recorded(*contents: str) -> list[str]:
    """Render the closing section on the JSON file beside a report."""
    return ["## Recorded data", "",
            *paragraph("The JSON file beside this report holds", ", ".join(contents[:-1]) + ",",
                       "and", contents[-1] + ".")]
