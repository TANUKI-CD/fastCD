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
| Kernel of the fused sums | avx2 |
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
| 2 | 64 | 4.57 | 3.06 | 1.24 | 1.33 |
| 2 | 1024 | 3.85 | 2.42 | 0.65 | 0.75 |
| 2 | 4096 | 3.86 | 2.37 | 0.60 | 0.71 |
| 4 | 64 | 5.95 | 4.11 | 2.74 | 2.92 |
| 4 | 1024 | 4.99 | 3.26 | 2.02 | 2.16 |
| 4 | 4096 | 5.07 | 3.28 | 2.05 | 2.16 |
| 8 | 64 | 11.85 | 10.31 | 10.00 | 10.96 |
| 8 | 1024 | 10.75 | 9.43 | 7.93 | 9.25 |
| 8 | 4096 | 11.53 | 9.34 | 8.11 | 9.67 |
| 16 | 64 | 28.11 | 34.79 | 33.73 | 31.34 |
| 16 | 1024 | 25.93 | 31.56 | 29.72 | 30.21 |
| 16 | 4096 | 26.99 | 31.62 | 30.91 | 31.58 |
| 32 | 64 | 75.01 | 90.78 | 455.54 | 75.47 |
| 32 | 1024 | 75.00 | 83.47 | 476.46 | 83.79 |
| 32 | 4096 | 82.54 | 83.46 | 483.35 | 87.30 |
| 64 | 64 | 201.70 | 239.92 | 3702.32 | 216.92 |
| 64 | 1024 | 200.87 | 219.41 | 3594.40 | 233.05 |
| 64 | 4096 | 210.34 | 210.94 | 3519.17 | 220.25 |
| 128 | 64 | 515.00 | 589.61 |  | 543.66 |
| 128 | 1024 | 560.61 | 551.83 |  | 902.05 |
| 128 | 4096 | 530.71 | 523.17 |  | 653.42 |
| 256 | 64 | 1519.99 | 1575.90 |  | 1459.67 |
| 256 | 1024 | 1478.35 | 1396.43 |  | 2102.10 |
| 256 | 4096 | 1854.17 | 1485.10 |  | 2132.25 |
| 512 | 64 | 3362.89 | 3797.20 |  | 3455.78 |
| 512 | 1024 | 3802.07 | 3527.53 |  | 4780.62 |
| 512 | 4096 | 4311.92 | 3562.67 |  | 4753.40 |
| 1024 | 64 | 8131.85 | 9302.51 |  | 8545.36 |
| 1024 | 1024 | 8708.28 | 8503.85 |  | 10666.45 |
| 1024 | 4096 | 8867.83 | 8460.06 |  | 10971.66 |

## Ratios

| N | Count | Products / fused, elements | Products / fused, planes | Direct / quasilinear, planes |
|---:|---:|:---|:---|:---|
| 2 | 64 | 1.49 [1.46, 1.51] | 3.68 [3.59, 3.77] | 0.93 [0.91, 0.95] |
| 2 | 1024 | 1.58 [1.54, 1.62] | 5.88 [5.70, 6.06] | 0.87 [0.85, 0.88] |
| 2 | 4096 | 1.63 [1.59, 1.66] | 6.37 [6.22, 6.53] | 0.85 [0.84, 0.86] |
| 4 | 64 | 1.44 [1.41, 1.47] | 2.16 [2.10, 2.22] | 0.94 [0.92, 0.95] |
| 4 | 1024 | 1.53 [1.49, 1.56] | 2.46 [2.40, 2.53] | 0.94 [0.92, 0.95] |
| 4 | 4096 | 1.54 [1.51, 1.57] | 2.46 [2.40, 2.52] | 0.95 [0.93, 0.96] |
| 8 | 64 | 1.14 [1.11, 1.17] | 1.17 [1.14, 1.21] | 0.91 [0.90, 0.93] |
| 8 | 1024 | 1.14 [1.11, 1.16] | 1.35 [1.32, 1.38] | 0.86 [0.85, 0.87] |
| 8 | 4096 | 1.23 [1.20, 1.25] | 1.42 [1.38, 1.45] | 0.84 [0.82, 0.86] |
| 16 | 64 | 0.80 [0.79, 0.82] | 0.89 [0.87, 0.91] | 1.08 [1.06, 1.09] |
| 16 | 1024 | 0.82 [0.80, 0.84] | 0.85 [0.84, 0.87] | 0.98 [0.97, 1.00] |
| 16 | 4096 | 0.85 [0.84, 0.87] | 0.85 [0.84, 0.87] | 0.98 [0.96, 0.99] |
| 32 | 64 | 0.82 [0.80, 0.84] | 0.99 [0.96, 1.01] | 6.03 [5.91, 6.15] |
| 32 | 1024 | 0.89 [0.87, 0.91] | 0.89 [0.86, 0.91] | 5.67 [5.57, 5.77] |
| 32 | 4096 | 0.99 [0.97, 1.00] | 0.94 [0.92, 0.96] | 5.53 [5.44, 5.62] |
| 64 | 64 | 0.84 [0.81, 0.86] | 0.93 [0.90, 0.95] | 17.07 [16.68, 17.47] |
| 64 | 1024 | 0.91 [0.89, 0.94] | 0.87 [0.84, 0.89] | 15.58 [15.14, 16.03] |
| 64 | 4096 | 0.99 [0.97, 1.01] | 0.95 [0.93, 0.97] | 15.99 [15.72, 16.26] |
| 128 | 64 | 0.86 [0.84, 0.89] | 0.94 [0.91, 0.96] |  |
| 128 | 1024 | 1.01 [0.99, 1.03] | 0.62 [0.60, 0.64] |  |
| 128 | 4096 | 1.01 [0.99, 1.03] | 0.81 [0.79, 0.83] |  |
| 256 | 64 | 0.96 [0.94, 0.98] | 1.04 [1.01, 1.06] |  |
| 256 | 1024 | 1.06 [1.04, 1.08] | 0.70 [0.69, 0.72] |  |
| 256 | 4096 | 1.24 [1.22, 1.27] | 0.87 [0.85, 0.89] |  |
| 512 | 64 | 0.88 [0.87, 0.90] | 0.97 [0.95, 0.99] |  |
| 512 | 1024 | 1.07 [1.04, 1.10] | 0.79 [0.77, 0.81] |  |
| 512 | 4096 | 1.21 [1.19, 1.23] | 0.90 [0.89, 0.92] |  |
| 1024 | 64 | 0.87 [0.85, 0.89] | 0.95 [0.93, 0.97] |  |
| 1024 | 1024 | 1.02 [1.00, 1.05] | 0.81 [0.80, 0.83] |  |
| 1024 | 4096 | 1.05 [1.02, 1.07] | 0.81 [0.79, 0.82] |  |

## Verification

Outside the timers, the runner evaluated 30 of the 1,380 samples in
`long double` and compared every task with them, and on every sample it checked
that the tasks agree with one another. The two layouts of the fused sums
returned identical bits wherever they ran the same algorithm.

## Recorded data

The JSON file beside this report holds every observation, the settings of the
run, the hashes of the corpora, the runner, and every source file, and the build
record.
