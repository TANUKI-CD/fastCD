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
| Processor | Cortex-X925 (aarch64), logical CPU 5 |
| Compiler of the runners | c++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0, `-O3 -march=native -DNDEBUG` |
| fastCD | 1.6.0, commit `8a80c7421777`, kernels neon |
| Kyosu and EVE | commit `c3eac14e51ad` and commit `be1e8b693bfc` |
| hypercomplex | 0.3.4 |
| Python and NumPy | 3.12.3 and 2.5.5 |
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
| 2 | 0.48 [0.48, 0.48] | 4.63 [4.62, 4.63] | 0.10 [0.10, 0.10] |
| 4 | 1.90 [1.82, 1.98] | 5.24 [5.24, 5.25] | 0.36 [0.35, 0.38] |
| 8 | 16.84 [16.75, 16.94] | 11.41 [11.41, 11.41] | 1.48 [1.47, 1.48] |
| 16 | 90.52 [90.33, 90.71] | 34.29 [34.26, 34.32] | 2.64 [2.63, 2.64] |
| 32 | 434.25 [433.35, 435.14] | 83.72 [83.52, 83.91] | 5.19 [5.17, 5.20] |
| 64 | 1845.62 [1840.09, 1851.15] | 190.55 [190.40, 190.71] | 9.69 [9.65, 9.72] |
| 128 | 7582.67 [7573.32, 7592.01] | 436.76 [436.45, 437.07] | 17.36 [17.34, 17.39] |
| 256 | 31318.99 [30560.93, 32077.05] | 1025.93 [1025.12, 1026.73] | 30.49 [29.83, 31.16] |
| 512 | 125924.15 [125473.53, 126374.76] | 2359.21 [2357.99, 2360.44] | 53.37 [53.18, 53.57] |
| 1024 |  |  |  |

## Many products at once

| N | Kyosu, `eve::wide` | fastCD, batch | Kyosu, `eve::wide` / fastCD, batch |
|---:|:---|:---|:---|
| 2 | 0.29 [0.29, 0.29] | 0.48 [0.48, 0.48] | 0.60 [0.60, 0.60] |
| 4 | 8.66 [8.56, 8.75] | 1.52 [1.52, 1.52] | 5.71 [5.65, 5.77] |
| 8 | 46.71 [46.48, 46.95] | 4.77 [4.76, 4.77] | 9.80 [9.75, 9.85] |
| 16 | 213.04 [211.85, 214.22] | 20.87 [20.87, 20.88] | 10.21 [10.15, 10.26] |
| 32 | 963.42 [954.29, 972.55] | 72.88 [72.84, 72.92] | 13.22 [13.09, 13.34] |
| 64 | 3996.62 [3979.31, 4013.93] | 179.61 [179.39, 179.83] | 22.25 [22.14, 22.36] |
| 128 | 16050.06 [15971.27, 16128.86] | 440.68 [439.85, 441.51] | 36.42 [36.22, 36.62] |
| 256 | 64954.46 [64713.84, 65195.07] | 1022.45 [1021.99, 1022.91] | 63.53 [63.30, 63.75] |
| 512 |  | 2358.73 [2357.27, 2360.19] |  |
| 1024 |  |  |  |

## From Python

These times include the cost of the Python call. The elements of both packages
were built before the timer started, and the batch of pyfastcd is one call on
two arrays of elements.

| N | hypercomplex | pyfastcd | pyfastcd, batch | hypercomplex / pyfastcd |
|---:|:---|:---|:---|:---|
| 2 | 2722.62 [2721.47, 2723.77] | 61.94 [61.89, 61.99] | 24.19 [24.16, 24.22] | 43.96 [43.92, 44.00] |
| 4 | 20284.30 [20272.87, 20295.73] | 62.54 [62.48, 62.61] | 26.17 [26.14, 26.19] | 324.32 [324.00, 324.65] |
| 8 | 115003.83 [113565.35, 116442.32] | 68.07 [67.82, 68.32] | 29.72 [29.65, 29.79] | 1688.83 [1671.17, 1706.69] |
| 16 | 550616.84 [544786.32, 556447.36] | 93.57 [93.47, 93.68] | 45.53 [45.48, 45.58] | 5882.63 [5825.25, 5940.57] |
| 32 | 2440985.10 [2432994.21, 2448975.99] | 151.35 [151.24, 151.47] | 98.70 [98.58, 98.82] | 16127.30 [16071.60, 16183.20] |
| 64 | 10377769.23 [10353443.94, 10402094.52] | 284.21 [283.99, 284.43] | 207.45 [206.85, 208.06] | 36514.19 [36425.28, 36603.32] |
| 128 | 43228609.03 [43084482.24, 43372735.83] | 551.78 [551.48, 552.07] | 470.53 [470.18, 470.88] | 78342.14 [78075.98, 78609.20] |
| 256 | 176782532.72 [176281244.91, 177283820.52] | 1201.59 [1200.99, 1202.19] | 1058.67 [1058.26, 1059.08] | 147120.52 [146695.15, 147547.12] |
| 512 | 714853886.88 [713601043.21, 716106730.55] | 2585.62 [2584.76, 2586.48] | 2437.41 [2435.70, 2439.12] | 276470.40 [275969.88, 276971.83] |
| 1024 | 2886050156.19 [2883904454.72, 2888195857.65] | 5683.84 [5681.79, 5685.89] | 5515.74 [5514.65, 5516.83] | 507763.57 [507375.93, 508151.51] |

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
| 4 | 0.63 / 1.20 | 0.63 / 1.20 | 0.73 / 1.67 | 0.73 / 1.67 | 0.72 / 1.47 | 0.73 / 1.67 | 0.73 / 1.67 |
| 8 | 0.78 / 1.44 | 0.78 / 1.44 | 0.94 / 1.69 | 0.94 / 1.69 | 0.81 / 1.44 | 0.94 / 1.69 | 0.94 / 1.69 |
| 16 | 0.93 / 1.41 | 0.93 / 1.41 | 1.26 / 2.38 | 1.99 / 3.34 | 0.96 / 1.57 | 1.26 / 2.38 | 1.99 / 3.34 |
| 32 | 1.05 / 1.46 | 1.05 / 1.46 | 1.77 / 2.68 | 1.77 / 2.68 | 1.12 / 1.58 | 1.77 / 2.68 | 1.77 / 2.68 |
| 64 | 1.14 / 1.42 | 1.14 / 1.42 | 2.05 / 2.68 | 2.05 / 2.68 | 1.16 / 1.35 | 2.05 / 2.68 | 2.05 / 2.68 |
| 128 | 1.22 / 1.43 | 1.22 / 1.43 | 2.28 / 2.87 | 2.28 / 2.87 | 1.26 / 1.47 | 2.28 / 2.87 | 2.28 / 2.87 |
| 256 | 1.32 / 1.46 | 1.32 / 1.46 | 2.38 / 2.63 | 2.38 / 2.63 | 1.28 / 1.28 | 2.38 / 2.63 | 2.38 / 2.63 |
| 512 | 1.39 / 1.47 |  | 2.59 / 2.88 | 2.59 / 2.88 | 1.37 / 1.37 | 2.59 / 2.88 | 2.59 / 2.88 |
| 1024 |  |  |  |  | 1.50 / 1.50 | 2.66 / 2.78 | 2.66 / 2.78 |

## Limits of the run

Kyosu's single products were measured through dimension 1024, its products on
`eve::wide` through 256, and hypercomplex through 1024, because the cost of
compiling Kyosu and the time of a hypercomplex product grow quickly with the
dimension. At dimension 1024 the compiler built no runner within that limit.

## Recorded data

The JSON file beside this report holds every observation, the error statistics
of each task, the command, the duration, and the peak memory of each
compilation, the versions of the libraries, and the settings of the run.
