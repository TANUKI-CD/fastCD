# Speed of the fused sums of products

A fused sum computes `x_0 y_0 + ... + x_(count-1) y_(count-1)` in one call,
without storing the products one by one. This report times the fused sums
against a batch of products followed by a sum, which gives the same result, to
show what the fused sums gain on the machine specified in this report at each
dimension and sample size. `docs/benchmark.md` describes the method in full and
interprets the archived run.

## The run

| | |
|:---|:---|
| Processor | Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz, logical CPU 2 |
| Kernel of the fused sums | portable |
| Multiplication kernels | avx512, 8 lanes |
| Matrix product | not timed |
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

| N | Count | Products | Fused, elements | Fused, planes, direct | Fused, planes, quasilinear |
|---:|---:|---:|---:|---:|---:|
| 2 | 64 | 4.74 | 4.49 | 1.66 | 2.60 |
| 2 | 1024 | 3.77 | 3.83 | 1.04 | 1.88 |
| 2 | 4096 | 3.86 | 3.87 | 0.99 | 1.83 |
| 4 | 64 | 5.73 | 9.72 | 3.98 | 4.77 |
| 4 | 1024 | 5.41 | 9.79 | 3.52 | 4.13 |
| 4 | 4096 | 5.58 | 9.92 | 3.63 | 4.17 |
| 8 | 64 | 11.54 | 27.17 | 16.27 | 17.76 |
| 8 | 1024 | 10.59 | 25.76 | 13.94 | 15.09 |
| 8 | 4096 | 12.13 | 26.94 | 14.49 | 15.49 |
| 16 | 64 | 28.86 | 91.24 | 113.39 | 61.34 |
| 16 | 1024 | 25.35 | 83.84 | 101.63 | 55.19 |
| 16 | 4096 | 28.55 | 82.14 | 108.02 | 58.83 |
| 32 | 64 | 73.93 | 234.47 | 604.27 | 180.11 |
| 32 | 1024 | 75.71 | 223.91 | 582.13 | 183.64 |
| 32 | 4096 | 82.41 | 217.18 | 584.46 | 179.22 |
| 64 | 64 | 208.37 | 556.22 | 4053.98 | 448.20 |
| 64 | 1024 | 201.08 | 528.20 | 3880.69 | 488.32 |
| 64 | 4096 | 218.54 | 530.89 | 3870.25 | 476.34 |
| 128 | 64 | 497.39 | 1349.77 |  | 1113.29 |
| 128 | 1024 | 572.44 | 1294.02 |  | 1507.93 |
| 128 | 4096 | 521.70 | 1248.62 |  | 1397.57 |
| 256 | 64 | 1533.33 | 3274.08 |  | 2791.90 |
| 256 | 1024 | 1437.19 | 3042.06 |  | 3380.19 |
| 256 | 4096 | 1749.36 | 3161.24 |  | 3326.25 |
| 512 | 64 | 3442.67 | 8461.62 |  | 6423.58 |
| 512 | 1024 | 3790.40 | 8349.76 |  | 7477.37 |
| 512 | 4096 | 4320.32 | 8560.20 |  | 7436.58 |
| 1024 | 64 | 8305.35 | 19772.59 |  | 15399.37 |
| 1024 | 1024 | 8790.13 | 18992.90 |  | 16795.39 |
| 1024 | 4096 | 9019.55 | 18857.40 |  | 16658.73 |

## Ratios

| N | Count | Products / fused, elements | Products / fused, planes | Direct / quasilinear, planes |
|---:|---:|:---|:---|:---|
| 2 | 64 | 1.05 [1.02, 1.07] | 2.85 [2.77, 2.93] | 0.64 [0.63, 0.65] |
| 2 | 1024 | 0.98 [0.95, 1.00] | 3.61 [3.51, 3.70] | 0.55 [0.54, 0.56] |
| 2 | 4096 | 0.99 [0.96, 1.02] | 3.86 [3.75, 3.97] | 0.54 [0.53, 0.55] |
| 4 | 64 | 0.59 [0.57, 0.60] | 1.43 [1.40, 1.47] | 0.84 [0.82, 0.85] |
| 4 | 1024 | 0.55 [0.54, 0.56] | 1.53 [1.49, 1.57] | 0.85 [0.84, 0.87] |
| 4 | 4096 | 0.56 [0.54, 0.57] | 1.53 [1.47, 1.58] | 0.87 [0.85, 0.89] |
| 8 | 64 | 0.42 [0.41, 0.43] | 0.70 [0.69, 0.72] | 0.92 [0.90, 0.93] |
| 8 | 1024 | 0.41 [0.40, 0.42] | 0.76 [0.74, 0.77] | 0.92 [0.91, 0.94] |
| 8 | 4096 | 0.45 [0.44, 0.46] | 0.84 [0.81, 0.86] | 0.93 [0.91, 0.95] |
| 16 | 64 | 0.31 [0.31, 0.32] | 0.47 [0.45, 0.48] | 1.84 [1.79, 1.89] |
| 16 | 1024 | 0.30 [0.30, 0.31] | 0.46 [0.45, 0.47] | 1.84 [1.81, 1.87] |
| 16 | 4096 | 0.35 [0.34, 0.35] | 0.48 [0.47, 0.49] | 1.84 [1.79, 1.88] |
| 32 | 64 | 0.31 [0.31, 0.32] | 0.41 [0.40, 0.42] | 3.33 [3.23, 3.44] |
| 32 | 1024 | 0.34 [0.33, 0.34] | 0.41 [0.40, 0.42] | 3.17 [3.12, 3.23] |
| 32 | 4096 | 0.38 [0.37, 0.39] | 0.46 [0.45, 0.47] | 3.26 [3.23, 3.30] |
| 64 | 64 | 0.37 [0.36, 0.38] | 0.46 [0.44, 0.48] | 9.04 [8.86, 9.23] |
| 64 | 1024 | 0.38 [0.37, 0.39] | 0.41 [0.40, 0.42] | 7.98 [7.84, 8.11] |
| 64 | 4096 | 0.41 [0.40, 0.42] | 0.46 [0.44, 0.47] | 8.14 [8.03, 8.26] |
| 128 | 64 | 0.37 [0.36, 0.38] | 0.44 [0.43, 0.46] |  |
| 128 | 1024 | 0.44 [0.43, 0.45] | 0.38 [0.37, 0.39] |  |
| 128 | 4096 | 0.42 [0.41, 0.42] | 0.37 [0.37, 0.38] |  |
| 256 | 64 | 0.46 [0.45, 0.48] | 0.54 [0.53, 0.56] |  |
| 256 | 1024 | 0.47 [0.46, 0.48] | 0.42 [0.42, 0.43] |  |
| 256 | 4096 | 0.55 [0.53, 0.57] | 0.52 [0.51, 0.54] |  |
| 512 | 64 | 0.40 [0.39, 0.42] | 0.53 [0.52, 0.54] |  |
| 512 | 1024 | 0.45 [0.44, 0.46] | 0.50 [0.49, 0.52] |  |
| 512 | 4096 | 0.50 [0.49, 0.52] | 0.58 [0.56, 0.59] |  |
| 1024 | 64 | 0.42 [0.41, 0.43] | 0.54 [0.52, 0.55] |  |
| 1024 | 1024 | 0.46 [0.45, 0.47] | 0.52 [0.51, 0.53] |  |
| 1024 | 4096 | 0.48 [0.46, 0.49] | 0.54 [0.53, 0.55] |  |

## Verification

Outside the timers, the runner evaluated 30 of the 1,380 samples in
`long double` and compared every task with them, and on every sample it checked
that the tasks agree with one another. The two layouts of the fused sums
returned identical bits wherever they ran the same algorithm.

## Recorded data

The JSON file beside this report holds every observation, the settings of the
run, the hashes of the corpora, the runner, and every source file, and the build
record.
