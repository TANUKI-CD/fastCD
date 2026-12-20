# Speed of the fused sums of products

A fused sum computes `x_0 y_0 + ... + x_(count-1) y_(count-1)` in one call,
without storing the products one by one. This report times the fused sums
against the two other ways to get the same result, a batch of products followed
by a sum and a matrix product of the coordinates, to show what the fused sums
gain on the machine specified in this report at each dimension and sample size.
`docs/benchmark.md` describes the method in full and interprets the archived
run.

## The run

| | |
|:---|:---|
| Processor | Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz, logical CPU 2 |
| Kernel of the fused sums | avx512 |
| Multiplication kernels | avx512, 8 lanes |
| Matrix product | `cblas_dgemm` of Intel MKL 2026.2.1 |
| Source | commit `8a80c7421777` |
| Corpus | 1,024 elements per cell, seed 20260906 |
| Blocks | 60 per cell |

## What is compared

A *sample* is a run of `count` real-coefficient elements `x_p` and as many
`y_p`, and every task computes the sum of the products `x_p y_p` of each sample
of the corpus:

- **Products:** one batch call for the products of the sample, then a sum over
  them.
- **Fused, elements:** `fastcd_mul_sum_f64`, which reads the elements as they
  are stored, the `N` coordinates of an element together, and runs the algorithm
  that the library selects.
- **Fused, planes:** `fastcd_mul_sum_planes_with_algorithm_f64`, which reads
  *planes*, arrays that hold one coordinate of every element of the sample
  together, timed once with the direct and once with the quasilinear algorithm.
- **Matrix product:** the matrix of the sums of `x_p[i] y_p[j]` over the sample,
  computed by one `dgemm` call, and then its contraction with the basis signs.

## Reading the tables

A cell is one dimension and one sample size, and a block takes one observation
of every task at its own stack offset. A time is the mean over the blocks in ns
per element, the time of a sample divided by its count, so that cells with
different sample sizes compare directly.

Each ratio divides the time of its first task by the time of its second within
each block and gives the geometric mean with its 95% Student-t interval, so a
value above 1 means that the second task was the faster. Where a ratio names the
fused sum of planes without an algorithm, it is the one that the library selects
at that dimension.

## Times

Times are in ns per element.

| N | Count | Products | Fused, elements | Fused, planes, direct | Fused, planes, quasilinear | Matrix product |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1024 | 3.71 | 2.43 | 0.43 | 0.51 | 1.48 |
| 4 | 1024 | 5.21 | 2.32 | 1.30 | 1.37 | 2.08 |
| 8 | 1024 | 10.19 | 4.69 | 2.81 | 3.77 | 3.06 |
| 16 | 1024 | 23.94 | 13.32 | 11.12 | 13.07 | 8.03 |
| 32 | 1024 | 76.55 | 37.27 | 477.62 | 30.73 | 38.84 |
| 64 | 1024 | 195.05 | 102.25 | 3714.27 | 92.09 | 141.12 |
| 128 | 1024 | 532.04 | 264.10 |  | 257.99 | 667.67 |
| 256 | 1024 | 1368.10 | 632.60 |  | 657.03 | 2040.02 |
| 512 | 1024 | 3169.60 | 1637.32 |  | 1751.13 | 7542.38 |
| 1024 | 1024 | 8485.29 | 4549.01 |  | 5237.77 | 30335.78 |

## Ratios

| N | Count | Products / fused, elements | Products / fused, planes | Matrix product / fused, elements | Matrix product / fused, planes | Direct / quasilinear, planes |
|---:|---:|:---|:---|:---|:---|:---|
| 2 | 1024 | 1.52 [1.47, 1.57] | 8.68 [8.30, 9.07] | 0.61 [0.59, 0.62] | 3.47 [3.33, 3.61] | 0.85 [0.81, 0.88] |
| 4 | 1024 | 2.24 [2.19, 2.29] | 4.01 [3.86, 4.16] | 0.89 [0.86, 0.92] | 1.60 [1.55, 1.65] | 0.95 [0.93, 0.97] |
| 8 | 1024 | 2.17 [2.11, 2.23] | 3.63 [3.50, 3.77] | 0.65 [0.63, 0.67] | 1.09 [1.05, 1.13] | 0.74 [0.72, 0.77] |
| 16 | 1024 | 1.80 [1.75, 1.84] | 1.83 [1.77, 1.89] | 0.60 [0.58, 0.62] | 0.61 [0.60, 0.63] | 0.85 [0.83, 0.87] |
| 32 | 1024 | 2.05 [2.00, 2.11] | 2.50 [2.40, 2.59] | 1.04 [1.00, 1.08] | 1.27 [1.23, 1.30] | 15.59 [15.05, 16.15] |
| 64 | 1024 | 1.92 [1.87, 1.96] | 2.13 [2.07, 2.19] | 1.38 [1.34, 1.43] | 1.54 [1.50, 1.57] | 40.21 [39.22, 41.22] |
| 128 | 1024 | 2.01 [1.97, 2.06] | 2.06 [2.01, 2.11] | 2.53 [2.47, 2.59] | 2.59 [2.54, 2.63] |  |
| 256 | 1024 | 2.16 [2.11, 2.21] | 2.09 [2.02, 2.15] | 3.21 [3.11, 3.31] | 3.10 [3.04, 3.17] |  |
| 512 | 1024 | 1.94 [1.90, 1.98] | 1.81 [1.76, 1.86] | 4.61 [4.47, 4.75] | 4.30 [4.20, 4.41] |  |
| 1024 | 1024 | 1.86 [1.81, 1.90] | 1.61 [1.57, 1.66] | 6.65 [6.47, 6.82] | 5.77 [5.64, 5.90] |  |

## Verification

Outside the timers, the runner evaluated 10 of the 10 samples in `long double`
and compared every task with them, and on every sample it checked that the tasks
agree with one another. The two layouts of the fused sums returned identical
bits wherever they ran the same algorithm.

## Recorded data

The JSON file beside this report holds every observation, the settings of the
run, the name and the path of the BLAS library, the hashes of the corpora, the
runner, and every source file, and the build record.
