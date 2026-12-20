#!/usr/bin/env python3
"""Draw the charts of the README from the archived results.

The script reads the reports of one benchmark archive and of one stability
study and writes five PNG files to --output:

  speed-algorithms.png    the three algorithms over R, single products
  speed-kyosu.png         fastCD against Kyosu, one product per call
  speed-hypercomplex.png  pyfastcd against hypercomplex, from Python
  error-algorithms.png    the median error of the quasilinear and direct
                          products over R on dense inputs
  error-libraries.png     the median error of fastCD, Kyosu, and hypercomplex
                          on the operands of their comparison

The charts are sized to be read at a third of the width of a page, with large
text and heavy lines. The first two have a linear time axis, on which the growth of a quadratic
product against a quasilinear one shows as it is, and the third has a
logarithmic one, because its two curves differ by five orders of magnitude.
The script measures nothing and takes every number from the reports.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

# The colors of the fastCD logo, with two muted tones for the other curves
BACKGROUND = "#111827"
ORANGE = "#FE6F14"
WHITE = "#FFFFFF"
SLATE = "#94A3B8"
GRID = "#334155"
FONTS = ("Lato", "Inter", "Adwaita Sans", "DejaVu Sans")


def table(path: Path, section: str) -> list[list[str]]:
    """Return the body rows of the first table under one heading of a report."""
    rows: list[list[str]] = []
    inside = False
    for line in path.read_text().splitlines():
        if line.startswith(("## ", "**")):
            if inside and rows:
                break
            inside = line.lstrip("#* ").startswith(section)
        elif inside and re.match(r"\| *\d+ *\|", line):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    if not rows:
        raise SystemExit(f"{path} has no table under {section!r}")
    return rows


def number(cell: str) -> float | None:
    """Read the leading number of a cell, or None from an empty one."""
    return float(cell.split()[0]) if cell else None


def style() -> None:
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next(name for name in FONTS if name in available)
    plt.rcParams.update({
        "font.family": family, "font.size": 21, "text.color": WHITE,
        "axes.labelcolor": WHITE, "axes.edgecolor": WHITE, "axes.facecolor": BACKGROUND,
        "figure.facecolor": BACKGROUND, "savefig.facecolor": BACKGROUND,
        "xtick.color": WHITE, "ytick.color": WHITE, "axes.linewidth": 1.6,
        "xtick.labelsize": 15.5, "ytick.labelsize": 19,
        "grid.color": GRID, "grid.linewidth": 1.0, "axes.axisbelow": True,
        "legend.facecolor": BACKGROUND, "legend.edgecolor": SLATE, "legend.framealpha": 1.0,
        "mathtext.fontset": "dejavusans",
    })


def chart(dimensions: list[int], ylabel: str, logarithmic: bool = False):
    """Start a chart whose dimensions are evenly spaced along the x axis."""
    figure, axes = plt.subplots(figsize=(7.4, 5.6), dpi=200)
    axes.set_xticks(range(len(dimensions)), [str(n) for n in dimensions])
    axes.set_xlabel("Dimension N", labelpad=8)
    axes.set_ylabel(ylabel, labelpad=10)
    axes.grid(True)
    if logarithmic:
        axes.set_yscale("log")
    return figure, axes


def curve(axes, values: list[float | None], label: str, color: str, marker: str,
          front: bool = False) -> None:
    points = [(x, y) for x, y in enumerate(values) if y is not None]
    axes.plot([x for x, _ in points], [y for _, y in points], label=label, color=color,
              marker=marker, linewidth=5.5 if front else 4, markersize=13 if front else 10,
              zorder=4 if front else 3, solid_capstyle="round")


def finish(figure, axes, path: Path, legend: str = "upper left") -> None:
    axes.legend(loc=legend, fontsize=19, borderpad=0.6, handlelength=1.9)
    figure.tight_layout(pad=1.0)
    figure.savefig(path)
    plt.close(figure)
    print(f"wrote {path}")


def note(axes, text: str, at: tuple[float, float],
         to: tuple[float, float] | None = None) -> None:
    """Write a remark in the color of fastCD, with an arrow to a point if one is given."""
    if to is None:
        axes.text(*at, text, color=ORANGE, fontsize=23, ha="center", va="center",
                  linespacing=1.3)
        return
    axes.annotate(text, xy=to, xytext=at, color=ORANGE, fontsize=23, ha="center",
                  va="center", linespacing=1.3,
                  arrowprops={"arrowstyle": "-|>", "color": ORANGE, "linewidth": 2.6,
                              "shrinkA": 6, "shrinkB": 12})


def ends(axes, curves: list[tuple[list[float | None], str]], unit: str) -> None:
    """Label the last point of each curve with its value, to the right of the point."""
    last = max(x for values, _ in curves for x, y in enumerate(values) if y is not None)
    axes.set_xlim(-0.5, last + 2.1)
    for values, color in curves:
        x = max(i for i, y in enumerate(values) if y is not None)
        value = values[x]
        text = f"{value:,.0f}" if value >= 100 else f"{value:.1f}"
        axes.text(x + 0.25, value, f"{text} {unit}", color=color, fontsize=19, va="center")


def microseconds(axes) -> None:
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))


def speed_algorithms(archive: Path, output: Path) -> None:
    rows = table(archive / "real.md", "Single products")
    dimensions = [int(row[0]) for row in rows]
    direct, cariow, quasilinear = ([number(row[i]) / 1e3 for row in rows] for i in (1, 2, 3))
    figure, axes = chart(dimensions, "Time per single product (µs)")
    curve(axes, cariow, "Cariow-Cariowa", SLATE, "s")
    curve(axes, direct, "Direct", WHITE, "o")
    curve(axes, quasilinear, "Quasilinear", ORANGE, "D", front=True)
    microseconds(axes)
    axes.set_ylim(bottom=-0.03 * max(cariow))
    ends(axes, [(cariow, SLATE), (direct, WHITE), (quasilinear, ORANGE)], "µs")
    last = len(dimensions) - 1
    note(axes, f"{direct[-1] / quasilinear[-1]:.0f}× faster\nthan direct", (last - 4.4, 0.42 * max(cariow)))
    finish(figure, axes, output / "speed-algorithms.png")


def speed_kyosu(archive: Path, output: Path) -> None:
    rows = table(archive / "compare.md", "One product per call")
    dimensions = [int(row[0]) for row in rows]
    kyosu, fastcd = ([number(row[i]) for row in rows] for i in (1, 2))
    kyosu = [value / 1e3 if value is not None else None for value in kyosu]
    fastcd = [value / 1e3 if value is not None else None for value in fastcd]
    figure, axes = chart(dimensions, "Time per product (µs)")
    curve(axes, kyosu, "Kyosu", WHITE, "o")
    curve(axes, fastcd, "fastCD", ORANGE, "D", front=True)
    microseconds(axes)
    axes.set_ylim(bottom=-0.03 * max(v for v in kyosu if v is not None))
    ends(axes, [(kyosu, WHITE), (fastcd, ORANGE)], "µs")
    last = max(i for i, value in enumerate(kyosu) if value is not None)
    note(axes, f"{kyosu[last] / fastcd[last]:.0f}× faster\nthan Kyosu", (last - 4.4, 0.42 * kyosu[last]))
    finish(figure, axes, output / "speed-kyosu.png")


def speed_hypercomplex(archive: Path, output: Path) -> None:
    rows = table(archive / "compare.md", "From Python")
    dimensions = [int(row[0]) for row in rows]
    hypercomplex, pyfastcd = ([number(row[i]) for row in rows] for i in (1, 2))
    ratios = [number(row[4]) for row in rows]
    hypercomplex = [value / 1e3 if value is not None else None for value in hypercomplex]
    pyfastcd = [value / 1e3 for value in pyfastcd]
    figure, axes = chart(dimensions, "Time per product (µs, log scale)", logarithmic=True)
    curve(axes, hypercomplex, "hypercomplex", WHITE, "o")
    curve(axes, pyfastcd, "pyfastcd", ORANGE, "D", front=True)
    last = max(i for i, value in enumerate(hypercomplex) if value is not None)
    # The ratio of the report, rounded to two significant digits
    digits = len(f"{ratios[last]:.0f}") - 2
    ratio = round(ratios[last], -digits)
    axes.set_ylim(min(pyfastcd) / 4, max(v for v in hypercomplex if v is not None) * 4)
    note(axes, f"{ratio:,.0f}×\nfaster", (last - 1.7, pyfastcd[last] * 90),
         (last, pyfastcd[last]))
    finish(figure, axes, output / "speed-hypercomplex.png")


def error_algorithms(study: Path, output: Path) -> None:
    rows = table(study / "accuracy-tables.md", "Real coefficients, dense inputs")
    dimensions = [int(row[0]) for row in rows]
    medians = [[float(value) for value in row[2].split("/")] for row in rows]
    figure, axes = chart(dimensions, r"Median error $\eta$")
    curve(axes, [m[2] for m in medians], "Direct", WHITE, "o")
    curve(axes, [m[1] for m in medians], "Quasilinear", ORANGE, "D", front=True)
    axes.set_ylim(0, 3.5)
    worst = max(m[1] / m[2] for m in medians)
    note(axes, f"up to about {worst:.1f}×\nthat of direct", (len(dimensions) - 3.2, 0.62))
    finish(figure, axes, output / "error-algorithms.png")


def error_libraries(archive: Path, output: Path) -> None:
    rows = table(archive / "compare.md", "Rounding error")
    dimensions = [int(row[0]) for row in rows]

    def medians(column: int) -> list[float | None]:
        return [float(row[column].split("/")[0]) if row[column] else None for row in rows]

    # The columns are Kyosu, Kyosu on eve::wide, fastCD, its batch, and hypercomplex
    kyosu, fastcd, hypercomplex = medians(1), medians(3), medians(5)
    figure, axes = chart(dimensions, r"Median error $\eta$")
    curve(axes, hypercomplex, "hypercomplex", SLATE, "s")
    curve(axes, kyosu, "Kyosu", WHITE, "o")
    curve(axes, fastcd, "fastCD", ORANGE, "D", front=True)
    axes.set_ylim(0, 3.5)
    worst = max(f / other for f, k, h in zip(fastcd, kyosu, hypercomplex, strict=True)
                for other in (k, h) if other is not None)
    note(axes, f"within {worst:.1f}×\nof both", (len(dimensions) - 2.9, 0.62))
    finish(figure, axes, output / "error-libraries.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, required=True,
                        help="benchmark archive with real.md and compare.md")
    parser.add_argument("--study", type=Path, required=True,
                        help="stability study with accuracy-tables.md")
    parser.add_argument("--output", type=Path, required=True, help="directory for the charts")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    speed_algorithms(args.archive, args.output)
    speed_kyosu(args.archive, args.output)
    speed_hypercomplex(args.archive, args.output)
    error_algorithms(args.study, args.output)
    error_libraries(args.archive, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
