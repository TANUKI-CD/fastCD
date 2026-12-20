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
| Corpus | 8,192 elements per cell, seed 20260906 |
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
| 2 | 64 | 4.67 | 2.91 | 1.20 | 1.52 | 3.72 |
| 2 | 1024 | 3.80 | 2.43 | 0.61 | 0.75 | 1.50 |
| 2 | 4096 | 3.80 | 2.22 | 0.56 | 0.71 | 1.39 |
| 4 | 64 | 5.63 | 3.08 | 2.05 | 2.10 | 4.54 |
| 4 | 1024 | 5.14 | 2.41 | 1.33 | 1.39 | 2.07 |
| 4 | 4096 | 5.10 | 2.31 | 1.26 | 1.30 | 1.88 |
| 8 | 64 | 11.63 | 6.44 | 5.46 | 6.17 | 7.04 |
| 8 | 1024 | 10.76 | 5.32 | 3.41 | 4.60 | 3.27 |
| 8 | 4096 | 11.06 | 5.44 | 3.11 | 4.32 | 3.31 |
| 16 | 64 | 27.16 | 21.44 | 18.37 | 18.34 | 19.73 |
| 16 | 1024 | 25.54 | 17.77 | 14.11 | 16.21 | 14.17 |
| 16 | 4096 | 27.54 | 18.15 | 14.88 | 17.21 | 14.08 |
| 32 | 64 | 74.85 | 51.42 | 470.78 | 42.10 | 65.39 |
| 32 | 1024 | 73.81 | 45.24 | 453.09 | 41.80 | 48.83 |
| 32 | 4096 | 86.33 | 47.82 | 501.47 | 45.24 | 51.63 |
| 64 | 64 | 177.14 | 121.05 | 3543.95 | 99.29 | 213.61 |
| 64 | 1024 | 202.61 | 110.90 | 3606.55 | 109.83 | 160.00 |
| 64 | 4096 | 208.25 | 106.69 | 3545.73 | 104.78 | 153.93 |
| 128 | 64 | 503.92 | 322.10 |  | 272.44 | 964.43 |
| 128 | 1024 | 538.00 | 268.38 |  | 350.49 | 680.65 |
| 128 | 4096 | 590.81 | 286.45 |  | 307.87 | 780.52 |
| 256 | 64 | 1385.37 | 771.33 |  | 782.07 | 3168.64 |
| 256 | 1024 | 1420.15 | 671.28 |  | 1085.55 | 2134.84 |
| 256 | 4096 | 1779.21 | 738.02 |  | 1099.32 | 2297.34 |
| 512 | 64 | 3372.50 | 2161.17 |  | 2062.08 | 12962.39 |
| 512 | 1024 | 3708.33 | 1847.41 |  | 2717.88 | 8400.94 |
| 512 | 4096 | 4126.40 | 1861.88 |  | 2810.90 | 8172.89 |
| 1024 | 64 | 8322.72 | 6080.67 |  | 5407.42 | 50090.76 |
| 1024 | 1024 | 8535.00 | 5167.37 |  | 6671.56 | 30320.98 |
| 1024 | 4096 | 9315.80 | 5280.24 |  | 6880.66 | 30579.94 |

## Ratios

| N | Count | Products / fused, elements | Products / fused, planes | Matrix product / fused, elements | Matrix product / fused, planes | Direct / quasilinear, planes |
|---:|---:|:---|:---|:---|:---|:---|
| 2 | 64 | 1.60 [1.55, 1.65] | 3.88 [3.75, 4.02] | 1.28 [1.25, 1.31] | 3.11 [3.03, 3.18] | 0.79 [0.77, 0.82] |
| 2 | 1024 | 1.56 [1.52, 1.59] | 6.23 [6.04, 6.43] | 0.62 [0.60, 0.63] | 2.46 [2.40, 2.53] | 0.81 [0.80, 0.83] |
| 2 | 4096 | 1.69 [1.64, 1.75] | 6.71 [6.46, 6.97] | 0.63 [0.61, 0.64] | 2.48 [2.41, 2.55] | 0.79 [0.77, 0.81] |
| 4 | 64 | 1.83 [1.79, 1.87] | 2.75 [2.67, 2.84] | 1.47 [1.43, 1.51] | 2.22 [2.14, 2.29] | 0.97 [0.95, 1.00] |
| 4 | 1024 | 2.13 [2.07, 2.20] | 3.87 [3.72, 4.03] | 0.86 [0.83, 0.89] | 1.56 [1.50, 1.62] | 0.95 [0.92, 0.98] |
| 4 | 4096 | 2.20 [2.14, 2.26] | 4.05 [3.92, 4.19] | 0.81 [0.78, 0.84] | 1.49 [1.44, 1.54] | 0.97 [0.94, 0.99] |
| 8 | 64 | 1.80 [1.74, 1.86] | 2.12 [2.06, 2.18] | 1.09 [1.04, 1.14] | 1.28 [1.24, 1.32] | 0.89 [0.87, 0.90] |
| 8 | 1024 | 2.02 [1.98, 2.06] | 3.15 [3.07, 3.23] | 0.61 [0.60, 0.63] | 0.96 [0.94, 0.98] | 0.74 [0.73, 0.76] |
| 8 | 4096 | 2.03 [1.99, 2.07] | 3.56 [3.47, 3.65] | 0.61 [0.59, 0.62] | 1.07 [1.04, 1.09] | 0.72 [0.70, 0.74] |
| 16 | 64 | 1.26 [1.24, 1.29] | 1.48 [1.44, 1.51] | 0.92 [0.90, 0.94] | 1.07 [1.05, 1.09] | 1.00 [0.98, 1.02] |
| 16 | 1024 | 1.43 [1.40, 1.46] | 1.58 [1.53, 1.62] | 0.80 [0.78, 0.81] | 0.88 [0.86, 0.89] | 0.87 [0.86, 0.89] |
| 16 | 4096 | 1.52 [1.48, 1.55] | 1.60 [1.56, 1.64] | 0.78 [0.76, 0.80] | 0.82 [0.80, 0.84] | 0.86 [0.84, 0.89] |
| 32 | 64 | 1.45 [1.42, 1.48] | 1.77 [1.72, 1.83] | 1.27 [1.23, 1.30] | 1.55 [1.51, 1.59] | 11.13 [10.86, 11.41] |
| 32 | 1024 | 1.63 [1.60, 1.67] | 1.76 [1.71, 1.81] | 1.08 [1.06, 1.11] | 1.17 [1.14, 1.19] | 10.79 [10.55, 11.03] |
| 32 | 4096 | 1.80 [1.76, 1.85] | 1.91 [1.84, 1.98] | 1.08 [1.05, 1.11] | 1.14 [1.11, 1.18] | 11.03 [10.65, 11.42] |
| 64 | 64 | 1.47 [1.43, 1.50] | 1.78 [1.74, 1.83] | 1.77 [1.72, 1.81] | 2.15 [2.11, 2.20] | 35.60 [34.86, 36.37] |
| 64 | 1024 | 1.83 [1.78, 1.88] | 1.84 [1.79, 1.89] | 1.45 [1.40, 1.49] | 1.45 [1.42, 1.49] | 32.73 [31.99, 33.48] |
| 64 | 4096 | 1.96 [1.92, 2.00] | 1.99 [1.95, 2.02] | 1.45 [1.42, 1.48] | 1.47 [1.44, 1.49] | 33.65 [32.97, 34.35] |
| 128 | 64 | 1.56 [1.52, 1.61] | 1.85 [1.78, 1.93] | 2.98 [2.89, 3.08] | 3.54 [3.41, 3.67] |  |
| 128 | 1024 | 2.01 [1.95, 2.06] | 1.53 [1.48, 1.58] | 2.53 [2.44, 2.62] | 1.93 [1.87, 2.00] |  |
| 128 | 4096 | 2.06 [2.00, 2.13] | 1.92 [1.86, 1.99] | 2.72 [2.63, 2.82] | 2.54 [2.45, 2.62] |  |
| 256 | 64 | 1.80 [1.75, 1.84] | 1.77 [1.72, 1.81] | 4.10 [4.00, 4.22] | 4.04 [3.94, 4.13] |  |
| 256 | 1024 | 2.11 [2.08, 2.15] | 1.31 [1.28, 1.33] | 3.18 [3.11, 3.25] | 1.96 [1.93, 2.00] |  |
| 256 | 4096 | 2.41 [2.35, 2.47] | 1.62 [1.57, 1.66] | 3.10 [3.01, 3.20] | 2.08 [2.04, 2.13] |  |
| 512 | 64 | 1.56 [1.52, 1.60] | 1.63 [1.58, 1.67] | 6.00 [5.80, 6.21] | 6.26 [6.10, 6.43] |  |
| 512 | 1024 | 2.00 [1.96, 2.05] | 1.36 [1.32, 1.40] | 4.54 [4.43, 4.66] | 3.08 [3.01, 3.14] |  |
| 512 | 4096 | 2.22 [2.16, 2.27] | 1.47 [1.43, 1.51] | 4.38 [4.26, 4.51] | 2.90 [2.83, 2.98] |  |
| 1024 | 64 | 1.36 [1.33, 1.40] | 1.53 [1.48, 1.58] | 8.26 [8.09, 8.42] | 9.27 [9.09, 9.45] |  |
| 1024 | 1024 | 1.65 [1.61, 1.69] | 1.28 [1.25, 1.30] | 5.86 [5.72, 6.01] | 4.53 [4.46, 4.61] |  |
| 1024 | 4096 | 1.77 [1.73, 1.80] | 1.35 [1.33, 1.38] | 5.80 [5.65, 5.96] | 4.44 [4.35, 4.54] |  |

## Verification

Outside the timers, the runner evaluated 30 of the 1,380 samples in
`long double` and compared every task with them, and on every sample it checked
that the tasks agree with one another. The two layouts of the fused sums
returned identical bits wherever they ran the same algorithm.

## Recorded data

The JSON file beside this report holds every observation, the settings of the
run, the name and the path of the BLAS library, the hashes of the corpora, the
runner, and every source file, and the build record.
