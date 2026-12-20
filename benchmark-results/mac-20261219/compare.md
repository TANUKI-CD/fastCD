# Comparison with Kyosu and hypercomplex

Kyosu, a C++ library, and hypercomplex, a Python package, also multiply
Cayley-Dickson elements over R, and both evaluate the doubling formula, whose
cost grows with the square of the dimension. This report measures the real
product of fastCD against theirs on the machine specified in this report, in
time and in rounding error, to show at which dimensions each library is the
faster and that the speed of fastCD does not come at the cost of accuracy.

## The run

| | |
|:---|:---|
| Processor | Apple M1 (Virtual) (arm64), not pinned |
| Compiler of the runners | Apple clang version 21.0.0 (clang-2100.5.3.3), `-O3 -march=native -DNDEBUG` |
| fastCD | 1.6.0, commit `892927661163`, kernels neon |
| Kyosu and EVE | commit `c3eac14e51ad` and commit `be1e8b693bfc` |
| hypercomplex | 0.3.4 |
| Python and NumPy | 3.12.16 and 2.5.5 |
| Corpus | 16,384 doubles per operand array, and at least 32 pairs, of coordinates uniform in [-1, 1] |
| Blocks | 24 per dimension |

## Reading the tables

The libraries differ in how a caller multiplies many pairs, so the report
compares like with like in two modes. In the first, each product is one call:
Kyosu's operator on two elements, and one validated call of `fastcd_mul_f64`. In
the second, many products run at once: Kyosu multiplies two `eve::wide` values,
which hold one element in each of 2 SIMD lanes and which the caller packs before
the timer starts, and fastCD makes one validated batch call for the whole
corpus. hypercomplex has only the first mode.

A block takes one observation of every task, and the order of the tasks rotates
from block to block. A time is the mean over the blocks in ns per product,
followed in brackets by its two-sided 95% Student-t interval. A ratio divides
the time of the other library by the time of fastCD within each block and gives
the geometric mean with the same kind of interval, so a value above 1 means that
fastCD was the faster.

Kyosu fixes the dimension of an element when a program is compiled, and its
runners were built with the flags in the table above, which let the compiler use
every instruction set of the processor, fused multiply-add included. The fastCD
library is the default build, which selects its kernels when a product runs and
never contracts a multiplication and an addition. A blank cell marks a task that
did not run at that dimension.

## One product per call

| N | Kyosu | fastCD | Kyosu / fastCD |
|---:|:---|:---|:---|
| 2 | 0.45 [0.45, 0.45] | 4.92 [4.85, 4.99] | 0.09 [0.09, 0.09] |
| 4 | 1.49 [1.48, 1.50] | 5.29 [5.24, 5.34] | 0.28 [0.28, 0.29] |
| 8 | 5.65 [5.62, 5.68] | 8.30 [8.25, 8.35] | 0.68 [0.68, 0.69] |
| 16 | 38.13 [37.95, 38.31] | 25.69 [25.57, 25.80] | 1.48 [1.48, 1.49] |
| 32 | 168.07 [167.27, 168.87] | 67.56 [67.29, 67.83] | 2.49 [2.47, 2.50] |
| 64 | 700.29 [695.54, 705.03] | 162.55 [161.63, 163.47] | 4.31 [4.27, 4.34] |
| 128 | 2901.86 [2890.45, 2913.27] | 374.67 [372.07, 377.27] | 7.75 [7.69, 7.80] |
| 256 | 11992.70 [11934.86, 12050.54] | 862.68 [858.29, 867.08] | 13.90 [13.81, 14.00] |
| 512 |  | 1994.79 [1987.39, 2002.18] |  |
| 1024 |  | 4583.30 [4565.80, 4600.80] |  |

## Many products at once

| N | Kyosu, `eve::wide` | fastCD, batch | Kyosu, `eve::wide` / fastCD, batch |
|---:|:---|:---|:---|
| 2 | 0.36 [0.33, 0.38] | 0.40 [0.39, 0.40] | 0.89 [0.83, 0.95] |
| 4 | 0.81 [0.78, 0.83] | 1.28 [1.28, 1.29] | 0.63 [0.61, 0.64] |
| 8 | 3.02 [3.00, 3.03] | 4.59 [4.58, 4.61] | 0.66 [0.65, 0.66] |
| 16 | 20.18 [20.05, 20.32] | 15.16 [15.09, 15.23] | 1.33 [1.32, 1.34] |
| 32 | 98.70 [98.22, 99.18] | 56.59 [56.34, 56.84] | 1.74 [1.73, 1.76] |
| 64 | 427.84 [425.86, 429.82] | 146.66 [146.08, 147.25] | 2.92 [2.90, 2.93] |
| 128 | 1798.09 [1787.98, 1808.20] | 369.11 [367.00, 371.22] | 4.87 [4.83, 4.91] |
| 256 |  | 859.41 [854.90, 863.91] |  |
| 512 |  | 1991.10 [1982.08, 2000.12] |  |
| 1024 |  | 4586.64 [4564.34, 4608.95] |  |

## From Python

These times include the cost of the Python call. The elements of both packages
were built before the timer started, and the batch of pyfastcd is one call on
two arrays of elements.

| N | hypercomplex | pyfastcd | pyfastcd, batch | hypercomplex / pyfastcd |
|---:|:---|:---|:---|:---|
| 2 | 1645.16 [1633.82, 1656.50] | 39.15 [38.99, 39.31] | 16.82 [16.74, 16.89] | 42.02 [41.70, 42.33] |
| 4 | 12311.77 [12228.82, 12394.72] | 41.01 [40.63, 41.39] | 17.70 [17.59, 17.82] | 300.25 [297.12, 303.42] |
| 8 | 70413.07 [69839.24, 70986.90] | 44.44 [44.20, 44.69] | 21.24 [21.04, 21.43] | 1584.14 [1569.31, 1599.12] |
| 16 | 338926.11 [336680.75, 341171.46] | 60.81 [60.45, 61.18] | 32.87 [32.67, 33.08] | 5573.05 [5512.69, 5634.08] |
| 32 | 1506404.73 [1500135.42, 1512674.04] | 102.16 [101.56, 102.76] | 74.67 [74.34, 75.00] | 14746.03 [14657.11, 14835.50] |
| 64 | 6470536.31 [6437810.37, 6503262.25] | 216.94 [215.61, 218.28] | 165.37 [164.02, 166.72] | 29826.74 [29666.22, 29988.13] |
| 128 | 26887959.12 [26814057.92, 26961860.32] | 434.12 [432.44, 435.81] | 391.24 [388.96, 393.52] | 61937.42 [61683.82, 62192.07] |
| 256 | 109526628.52 [109152955.69, 109900301.35] | 967.42 [962.29, 972.54] | 886.37 [879.71, 893.03] | 113220.67 [112474.17, 113972.12] |
| 512 |  | 2172.55 [2164.81, 2180.30] | 2061.22 [2054.29, 2068.15] |  |
| 1024 |  | 4977.05 [4958.13, 4995.98] | 4631.38 [4609.32, 4653.44] |  |

## Rounding error

The error of a computed product `z_hat` of `x` and `y` is
`eta = ||z_hat - z||_2 / (u ||x||_2 ||y||_2)`, where `z` is the exact product,
computed in rational arithmetic, the norms are Euclidean, and `u = 2^-53`. Each
cell gives the median and the largest `eta` over the leading pairs of the
corpus, 64 of them through dimension 128 and 16 above, or fewer where a task
multiplied fewer.

| N | Kyosu | Kyosu, `eve::wide` | fastCD | fastCD, batch | hypercomplex | pyfastcd | pyfastcd, batch |
|---:|:---|:---|:---|:---|:---|:---|:---|
| 2 | 0.41 / 1.10 | 0.41 / 1.10 | 0.57 / 2.01 | 0.52 / 1.35 | 0.52 / 1.35 | 0.57 / 2.01 | 0.52 / 1.35 |
| 4 | 0.63 / 1.20 | 0.63 / 1.20 | 0.73 / 1.58 | 0.73 / 1.67 | 0.72 / 1.47 | 0.73 / 1.58 | 0.73 / 1.67 |
| 8 | 0.78 / 1.44 | 0.78 / 1.44 | 1.08 / 2.16 | 0.94 / 1.69 | 0.81 / 1.44 | 1.08 / 2.16 | 0.94 / 1.69 |
| 16 | 0.93 / 1.41 | 0.93 / 1.41 | 1.42 / 2.78 | 1.42 / 2.78 | 0.96 / 1.57 | 1.42 / 2.78 | 1.42 / 2.78 |
| 32 | 1.05 / 1.46 | 1.05 / 1.46 | 1.77 / 2.68 | 1.77 / 2.68 | 1.12 / 1.58 | 1.77 / 2.68 | 1.77 / 2.68 |
| 64 | 1.14 / 1.42 | 1.14 / 1.42 | 2.05 / 2.68 | 2.05 / 2.68 | 1.16 / 1.35 | 2.05 / 2.68 | 2.05 / 2.68 |
| 128 | 1.22 / 1.43 | 1.22 / 1.43 | 2.28 / 2.87 | 2.28 / 2.87 | 1.26 / 1.47 | 2.28 / 2.87 | 2.28 / 2.87 |
| 256 | 1.32 / 1.46 |  | 2.38 / 2.63 | 2.38 / 2.63 | 1.36 / 1.43 | 2.38 / 2.63 | 2.38 / 2.63 |
| 512 |  |  | 2.59 / 2.88 | 2.59 / 2.88 |  | 2.59 / 2.88 | 2.59 / 2.88 |
| 1024 |  |  | 2.76 / 2.86 | 2.76 / 2.86 |  | 2.76 / 2.86 | 2.76 / 2.86 |

## Limits of the run

Kyosu's single products were measured through dimension 256, its products on
`eve::wide` through 128, and hypercomplex through 256, because the cost of
compiling Kyosu and the time of a hypercomplex product grow quickly with the
dimension.

## Recorded data

The JSON file beside this report holds every observation, the error statistics
of each task, the command, the duration, and the peak memory of each
compilation, the versions of the libraries, and the settings of the run.
