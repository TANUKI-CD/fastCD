# Stability study of 2026-12-19

fastCD adds the long sums of the quasilinear product by balanced accumulation,
in blocks of eight terms whose totals are combined pairwise, instead of adding
them in sequence. This study measures what that order does to the error of a
product and what it costs in time, by comparing two builds of the library that
differ in it. [docs/stability.md](../../docs/stability.md) defines the error
measures and interprets the results.

## The two builds

- **Baseline:** commit `982b9daed40e61e59fd939dae61a0e358a35191a`, which adds
  the long sums in sequence.
- **Measured:** commit `8a80c7421777030718e215d93893d505871fcc7a`, which adds
  them by balanced accumulation.

Both commits contain the same direct multiplication, and the study checks that
the two builds return identical direct products on every stored operand pair.
Direct multiplication therefore serves twice: its error is the one that the
quasilinear errors are compared with, and the ratio of its times in the two
builds shows the noise between them.

## What the study measures

- **Accuracy:** the error of the quasilinear product of both builds and of the
  direct product, against the exact product, on every case
  (`accuracy-tables.md`, `accuracy-summary.csv`).
- **Ties:** an exact comparison of the cases in which the errors of the two
  builds round to the same binary64 value (`ties.json`).
- **Agreement:** a check that the scalar code, the SIMD kernels, single
  products, and batches return identical bits on every stored operand pair
  (`agreement.json`).
- **Earlier release:** a check that each named algorithm of the measured build
  returns the bits of an earlier release, on every stored operand pair and on
  further Gaussian pairs (`release.json`).
- **Cariow-Cariowa:** the errors and the times of Cariow-Cariowa products in the
  two builds, whose correction sums also differ in their order
  (`cc-accuracy-summary.json`, `cc-speed-tables.md`).
- **Cost:** the times of the quasilinear product in the two builds
  (`speed-tables.md`).
- **Block size:** the times of the quasilinear product of the measured commit
  with blocks of 4, 8, and 16 terms (`block-size-tables.md`).
- **Charts:** the median relative error and the speed of each algorithm of the
  measured build (`PLOTS.md`).

The accuracy measurements use the default builds, whose SIMD kernels return the
bits of the scalar code, as the agreement check confirms. The timings that
compare two builds use builds without the SIMD kernels of multiplication
(`FASTCD_DISABLE_SIMD=1`), because the two commits can differ in those kernels
as well as in the order of their sums, and because the kernels of the
quasilinear product exist only for blocks of 8.

## Host and software

| | |
|:---|:---|
| Processor | Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz |
| Operating system | Linux-7.2.11-arch1-1-x86_64-with-glibc2.44 |
| Compiler | cc (GCC) 16.2.1 20260810 (`/usr/bin/cc`) |
| Library flags | `-O3 -DNDEBUG -fno-fast-math -ffp-contract=off -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Wstrict-prototypes -Werror` |
| Multiplication kernels | avx512, 8 lanes |
| Python | 3.14.8 |
| NumPy, gmpy2, and MPFR | 2.5.4, 2.3.2, and 4.2.2 |
| Matplotlib | 3.11.2 |
| Logical CPU of the timings | 2 |
| Logical CPU of the accuracy measurements | 10 |

## How it was produced

`benchmarks/stability_study.py` checked out both commits as clean worktrees,
built them, and ran the steps below with the scripts of the measured commit.

```sh
python3 benchmarks/stability_study.py --baseline-commit 982b9da --commit 8a80c74 --release-commit v1.5.1 --output /hdd/math/fastCD/benchmark-results/stability-20261219 --work-dir /hdd/math/fastCD/build/campaign-8a80c74/stability-work --cpu 2 --accuracy-cpu 10 --jobs 16
```

| Step | What it does | Duration |
|:---|:---|---:|
| build-baseline-simd | Build the baseline library. | 16 s |
| build-baseline-scalar | Build the baseline library without the SIMD kernels. | 12 s |
| build-balanced-simd | Build the measured library. | 17 s |
| build-balanced-scalar | Build the measured library without the SIMD kernels. | 14 s |
| build-block-4 | Build the measured library with blocks of 4 terms, without the SIMD kernels. | 14 s |
| build-block-16 | Build the measured library with blocks of 16 terms, without the SIMD kernels. | 13 s |
| build-release-simd | Build the library of the earlier release. | 18 s |
| accuracy | Measure the error of every case against the exact product. | 5 min 02 s |
| accuracy-tables | Write the accuracy tables and their CSV summary. | 1 s |
| ties | Compare exactly the cases whose recorded errors are equal. | 34 s |
| agreement | Compare scalar, SIMD, single, and batched products bit for bit. | 5 s |
| release | Compare the products of the measured build and of the earlier release bit for bit. | 17 s |
| cc-accuracy | Compare the Cariow-Cariowa errors of the two builds. | 1 min 15 s |
| speed | Time the quasilinear product of the two builds. | 58 s |
| speed-tables | Write the timing table and its CSV summary. | 0 s |
| cc-speed | Time the Cariow-Cariowa products of the two builds. | 1 min 16 s |
| block-size | Time the quasilinear product with blocks of 4, 8, and 16 terms. | 11 s |
| plots | Time the algorithms of the measured build and draw the six charts. | 2 min 25 s |

## Published files

These files are part of the repository and of the source distributions.

| File | Contents |
|:---|:---|
| `README.md` | This description, generated from the results. |
| `SHA256SUMS` | The SHA-256 of every file of the study, the raw files included. |
| `study.json` | The two commits, the command, the host and software, the source hashes of the measured commit, and every step with its duration. |
| `builds.json` | The configure and build commands, the build records, the kernels that each library selects, and the SHA-256 of every library and runner. |
| `key-figures.json` | The figures that docs/stability.md quotes, computed from the results. |
| `accuracy-tables.md` | The accuracy tables that docs/stability.md shows. |
| `accuracy-summary.csv` | The error statistics of every domain, dimension, family, and algorithm. |
| `ties.json` | The exact comparison of the cases whose errors round to the same binary64 value in both builds. |
| `agreement.json` | The bitwise comparison of scalar, SIMD, single, and batched products, with the kernels that ran. |
| `release.json` | The bitwise comparison of the products of the measured build with those of an earlier release, on the stored operand pairs and on further Gaussian pairs. |
| `cc-accuracy-summary.json` | The Cariow-Cariowa errors of the two builds: the counts of improved, worsened, and tied cases, and statistics by dimension and family. |
| `speed-tables.md` | The times of the quasilinear product in the two builds. |
| `speed-summary.csv` | The medians and paired ratios behind that table. |
| `cc-speed-tables.md` | The times of the Cariow-Cariowa products in the two builds. |
| `cc-speed-summary.csv` | The medians and paired ratios of the Cariow-Cariowa, quasilinear, and direct times. |
| `block-size-tables.md` | The times of the quasilinear product with blocks of 4, 8, and 16 terms. |
| `block-size-summary.csv` | The medians and paired ratios behind that table. |
| `PLOTS.md` | The description of the six charts and the command that drew them. |
| `plot-data.json` | Every plotted value, with its cases, its count, and its bootstrap interval. |
| `plot-data.csv` | Every plotted value as a table. |
| `relative-error-*`, `speed-*` | The six charts that PLOTS.md describes, each as SVG, PDF, and PNG. |

## Raw files

The files under `raw/` stay on the machine that ran the study. Git and the
source distributions leave them out, and `SHA256SUMS` lists them, so a copy can
be checked.

| Path | Contents |
|:---|:---|
| `raw/accuracy.json` | Every case of the accuracy measurements: the operand hashes, the seeds, and the error measures of each product. |
| `raw/accuracy-corpus.npz` | The stored operands of the accuracy measurements. |
| `raw/cc-accuracy.json` | Every compared Cariow-Cariowa case. |
| `raw/speed.json` | Every timing observation of the quasilinear product in the two builds. |
| `raw/speed-corpora/` | The operands of those timings. |
| `raw/cc-speed.json` | Every timing observation of the Cariow-Cariowa comparison. |
| `raw/cc-speed-corpora/` | The operands of the Cariow-Cariowa timings. |
| `raw/block-size.json` | Every timing observation of the block sizes. |
| `raw/block-size-corpora/` | The operands of the block-size timings. |
| `raw/plot-timings.json` | Every timing observation behind the speed charts. |
| `raw/plot-corpora/` | The operands of the chart timings. |
| `raw/logs/` | The log of the study and the output of every step and build. |

## Checking the study

From the repository root:

```sh
python3 tools/check_stability_archives.py
```

The checker compares every published file with `SHA256SUMS`, compares the tables
in docs/stability.md with the tables in the newest study, and, where the git
history is available, compares the source files of the measured commit with the
hashes in `study.json`. With `--full` it also requires the raw files, checks
their hashes, and regenerates the tables of this study from the raw results.
