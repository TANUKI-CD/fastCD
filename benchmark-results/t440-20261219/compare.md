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
| Processor | Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz (x86_64), logical CPU 7 |
| Compiler of the runners | c++ (GCC) 16.2.1 20260810, `-O3 -march=native -DNDEBUG` |
| fastCD | 1.6.0, commit `8a80c7421777`, kernels avx512 |
| Kyosu and EVE | commit `c3eac14e51ad` and commit `be1e8b693bfc` |
| hypercomplex | 0.3.4 |
| Python and NumPy | 3.14.8 and 2.5.5 |
| Corpus | 16,384 doubles per operand array, and at least 32 pairs, of coordinates uniform in [-1, 1] |
| Blocks | 24 per dimension |

## Reading the tables

The libraries differ in how a caller multiplies many pairs, so the report
compares like with like in two modes. In the first, each product is one call:
Kyosu's operator on two elements, and one validated call of `fastcd_mul_f64`. In
the second, many products run at once: Kyosu multiplies two `eve::wide` values,
which hold one element in each of 4 SIMD lanes and which the caller packs before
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
| 2 | 1.22 [1.17, 1.28] | 12.41 [11.75, 13.08] | 0.10 [0.09, 0.10] |
| 4 | 2.52 [2.48, 2.56] | 14.30 [14.12, 14.48] | 0.18 [0.17, 0.18] |
| 8 | 8.40 [7.92, 8.87] | 24.87 [23.22, 26.53] | 0.34 [0.32, 0.36] |
| 16 | 74.19 [71.08, 77.30] | 43.14 [40.88, 45.39] | 1.72 [1.62, 1.83] |
| 32 | 360.68 [348.83, 372.54] | 171.51 [166.11, 176.91] | 2.10 [2.05, 2.15] |
| 64 | 1551.31 [1509.61, 1593.00] | 332.26 [326.01, 338.51] | 4.66 [4.50, 4.83] |
| 128 | 6233.14 [5778.90, 6687.37] | 524.70 [486.27, 563.14] | 11.91 [11.17, 12.70] |
| 256 | 25880.92 [24675.53, 27086.32] | 1253.65 [1170.00, 1337.30] | 20.78 [19.60, 22.04] |
| 512 | 106991.11 [103038.79, 110943.43] | 2859.66 [2686.06, 3033.26] | 37.65 [35.81, 39.58] |
| 1024 | 409178.35 [396035.18, 422321.52] | 6621.44 [6241.06, 7001.83] | 62.14 [58.83, 65.64] |

## Many products at once

| N | Kyosu, `eve::wide` | fastCD, batch | Kyosu, `eve::wide` / fastCD, batch |
|---:|:---|:---|:---|
| 2 | 0.49 [0.45, 0.52] | 0.64 [0.59, 0.69] | 0.76 [0.72, 0.80] |
| 4 | 1.51 [1.46, 1.57] | 1.91 [1.84, 1.98] | 0.79 [0.75, 0.84] |
| 8 | 4.05 [3.88, 4.23] | 6.93 [6.42, 7.43] | 0.59 [0.54, 0.64] |
| 16 | 23.41 [22.77, 24.04] | 16.36 [15.55, 17.18] | 1.44 [1.37, 1.51] |
| 32 | 111.02 [106.36, 115.68] | 57.70 [54.31, 61.09] | 1.93 [1.87, 1.99] |
| 64 | 507.08 [493.55, 520.61] | 153.23 [146.94, 159.52] | 3.32 [3.18, 3.46] |
| 128 | 2175.90 [2096.75, 2255.05] | 395.16 [366.71, 423.62] | 5.56 [5.25, 5.88] |
| 256 | 9564.26 [9054.02, 10074.50] | 1225.91 [1140.83, 1310.99] | 7.85 [7.36, 8.36] |
| 512 |  | 2989.00 [2762.41, 3215.60] |  |
| 1024 |  | 6587.00 [6213.31, 6960.70] |  |

## From Python

These times include the cost of the Python call. The elements of both packages
were built before the timer started, and the batch of pyfastcd is one call on
two arrays of elements.

| N | hypercomplex | pyfastcd | pyfastcd, batch | hypercomplex / pyfastcd |
|---:|:---|:---|:---|:---|
| 2 | 5049.28 [4987.14, 5111.42] | 108.76 [107.28, 110.23] | 56.94 [53.94, 59.94] | 46.43 [45.68, 47.20] |
| 4 | 39971.62 [37346.92, 42596.31] | 113.98 [112.21, 115.74] | 62.23 [58.47, 65.99] | 347.93 [331.58, 365.09] |
| 8 | 225071.67 [210173.67, 239969.68] | 144.72 [137.49, 151.95] | 72.07 [66.24, 77.91] | 1549.39 [1447.65, 1658.28] |
| 16 | 1049327.79 [1028098.02, 1070557.56] | 192.63 [172.54, 212.73] | 86.61 [79.55, 93.67] | 5576.77 [5134.42, 6057.24] |
| 32 | 4617792.43 [4536895.74, 4698689.11] | 299.53 [285.41, 313.66] | 123.60 [114.66, 132.53] | 15491.69 [14902.66, 16104.00] |
| 64 | 20192479.48 [19770255.59, 20614703.37] | 542.54 [523.39, 561.68] | 221.91 [211.20, 232.63] | 37298.75 [35930.16, 38719.47] |
| 128 | 82046901.58 [79992459.26, 84101343.91] | 861.08 [812.75, 909.42] | 466.86 [436.23, 497.50] | 95874.52 [92222.88, 99670.75] |
| 256 | 332011413.25 [325842638.73, 338180187.77] | 1586.12 [1471.11, 1701.14] | 1168.54 [1096.49, 1240.60] | 211863.09 [199332.11, 225181.82] |
| 512 | 1353520357.85 [1329546227.62, 1377494488.07] | 3021.95 [2805.84, 3238.06] | 2826.12 [2635.86, 3016.39] | 453293.89 [428352.87, 479687.12] |
| 1024 | 5452311881.66 [5401964573.07, 5502659190.25] | 6976.93 [6541.11, 7412.75] | 6381.01 [6100.97, 6661.04] | 789192.40 [743360.60, 837849.96] |

## Rounding error

The error of a computed product `z_hat` of `x` and `y` is
`eta = ||z_hat - z||_2 / (u ||x||_2 ||y||_2)`, where `z` is the exact product,
computed in rational arithmetic, the norms are Euclidean, and `u = 2^-53`. Each
cell gives the median and the largest `eta` over the leading pairs of the
corpus, 64 of them through dimension 128 and 16 above, or fewer where a task
multiplied fewer.

| N | Kyosu | Kyosu, `eve::wide` | fastCD | fastCD, batch | hypercomplex | pyfastcd | pyfastcd, batch |
|---:|:---|:---|:---|:---|:---|:---|:---|
| 2 | 0.41 / 1.10 | 0.41 / 1.10 | 0.52 / 1.35 | 0.52 / 1.35 | 0.52 / 1.35 | 0.52 / 1.35 | 0.52 / 1.35 |
| 4 | 0.63 / 1.20 | 0.63 / 1.20 | 0.73 / 1.67 | 0.73 / 1.58 | 0.72 / 1.47 | 0.73 / 1.67 | 0.73 / 1.58 |
| 8 | 0.78 / 1.44 | 0.78 / 1.44 | 0.94 / 1.69 | 0.94 / 1.69 | 0.81 / 1.44 | 0.94 / 1.69 | 0.94 / 1.69 |
| 16 | 0.93 / 1.41 | 0.93 / 1.41 | 1.26 / 2.38 | 1.99 / 3.34 | 0.96 / 1.57 | 1.26 / 2.38 | 1.99 / 3.34 |
| 32 | 1.05 / 1.46 | 1.05 / 1.46 | 1.77 / 2.68 | 1.77 / 2.68 | 1.13 / 1.58 | 1.77 / 2.68 | 1.77 / 2.68 |
| 64 | 1.14 / 1.42 | 1.14 / 1.42 | 2.05 / 2.68 | 2.05 / 2.68 | 1.19 / 1.35 | 2.05 / 2.68 | 2.05 / 2.68 |
| 128 | 1.22 / 1.43 | 1.22 / 1.43 | 2.28 / 2.87 | 2.28 / 2.87 | 1.37 / 1.47 | 2.28 / 2.87 | 2.28 / 2.87 |
| 256 | 1.32 / 1.46 | 1.32 / 1.46 | 2.38 / 2.63 | 2.38 / 2.63 | 1.28 / 1.28 | 2.38 / 2.63 | 2.38 / 2.63 |
| 512 | 1.39 / 1.47 |  | 2.59 / 2.88 | 2.59 / 2.88 | 1.37 / 1.37 | 2.59 / 2.88 | 2.59 / 2.88 |
| 1024 | 1.47 / 1.57 |  | 2.76 / 2.86 | 2.76 / 2.86 | 1.55 / 1.55 | 2.76 / 2.86 | 2.76 / 2.86 |

## Limits of the run

Kyosu's single products were measured through dimension 1024, its products on
`eve::wide` through 256, and hypercomplex through 1024, because the cost of
compiling Kyosu and the time of a hypercomplex product grow quickly with the
dimension.

## Recorded data

The JSON file beside this report holds every observation, the error statistics
of each task, the command, the duration, and the peak memory of each
compilation, the versions of the libraries, and the settings of the run.
