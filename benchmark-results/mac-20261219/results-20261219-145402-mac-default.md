# Multiplication over real coefficients

fastCD multiplies real-coefficient elements with three algorithms, direct,
Cariow-Cariowa, and quasilinear, and selects one of them automatically from the
dimension. This report times all three at each dimension, in batches and in
single products, to show which is the fastest on the machine specified in this
report and whether it is the one that the library selects. `docs/benchmark.md`
describes the method in full and interprets the archived run.

## The run

| | |
|:---|:---|
| Processor | Apple M1 (Virtual) (arm64), not pinned |
| Compiler | apple clang 21.0.0 (clang-2100.5.3.3) |
| Multiplication kernels | neon, 2 lanes |
| Source | commit `892927661163` |
| Corpus | 10,000 operand pairs per dimension, seed 20260906 |
| Blocks | 24 per dimension |
| Outcome | complete, every product verified |

## Reading the tables

Each algorithm is timed in two modes over the same corpus of operand pairs. In
batch mode an observation makes one validated batch call for the whole corpus,
which puts one product in each SIMD lane at the dimensions where the library has
a batch kernel, and in single mode it makes one validated call for each pair.

A block takes one observation of every algorithm in every mode, each in a new
process, and the order of these tasks rotates from block to block. A time is the
mean over the blocks, in ns per product, followed in brackets by its two-sided
95% Student-t interval. A ratio is the geometric mean of the ratios formed
within each block, with the same kind of interval.

The last two columns of the tables of times compare the measurement with the
library. "Fastest" names the algorithm with the lowest mean, or a tie when the
interval of the ratio between the two lowest means contains 1, and "selected"
names the algorithm that the library selects automatically in that mode.

## Batch products

Times are in ns per product.

| N | Direct | Cariow-Cariowa | Quasilinear | Fastest | Selected |
|---:|:---|:---|:---|:---|:---|
| 2 | 0.41 [0.40, 0.41] | 0.65 [0.64, 0.65] | 0.42 [0.42, 0.42] | direct | direct |
| 4 | 1.29 [1.28, 1.29] | 1.82 [1.81, 1.83] | 1.31 [1.30, 1.31] | direct | direct |
| 8 | 4.59 [4.55, 4.62] | 5.25 [5.22, 5.29] | 4.59 [4.57, 4.62] | tie (direct, quasilinear) | direct |
| 16 | 19.42 [19.30, 19.54] | 16.19 [16.08, 16.31] | 15.18 [15.09, 15.27] | quasilinear | quasilinear |
| 32 | 74.67 [74.17, 75.16] | 56.90 [56.56, 57.24] | 55.83 [55.47, 56.18] | quasilinear | quasilinear |
| 64 | 296.37 [294.42, 298.31] | 287.64 [285.92, 289.36] | 146.05 [145.04, 147.07] | quasilinear | quasilinear |
| 128 | 1170.51 [1164.29, 1176.73] | 1960.34 [1950.64, 1970.05] | 368.26 [365.96, 370.56] | quasilinear | quasilinear |
| 256 | 4640.88 [4624.56, 4657.21] | 7056.17 [7026.50, 7085.83] | 858.21 [853.38, 863.04] | quasilinear | quasilinear |
| 512 | 18427.01 [18388.76, 18465.27] | 26776.66 [26730.10, 26823.22] | 1996.19 [1983.39, 2008.99] | quasilinear | quasilinear |
| 1024 | 73968.20 [73854.58, 74081.82] | 183612.48 [183404.45, 183820.51] | 4593.43 [4576.00, 4610.87] | quasilinear | quasilinear |

## Single products

Times are in ns per product.

| N | Direct | Cariow-Cariowa | Quasilinear | Fastest | Selected |
|---:|:---|:---|:---|:---|:---|
| 2 | 4.86 [4.84, 4.89] | 4.39 [4.35, 4.44] | 4.58 [4.55, 4.61] | Cariow-Cariowa | Cariow-Cariowa |
| 4 | 5.47 [5.43, 5.50] | 5.78 [5.74, 5.82] | 5.12 [5.10, 5.15] | quasilinear | quasilinear |
| 8 | 8.51 [8.46, 8.56] | 9.07 [9.02, 9.12] | 8.29 [8.23, 8.34] | quasilinear | quasilinear |
| 16 | 30.15 [29.95, 30.35] | 28.78 [28.63, 28.94] | 25.61 [25.46, 25.76] | quasilinear | quasilinear |
| 32 | 124.15 [122.98, 125.32] | 104.91 [104.31, 105.51] | 67.60 [67.17, 68.02] | quasilinear | quasilinear |
| 64 | 505.57 [502.54, 508.61] | 421.10 [418.08, 424.12] | 163.25 [162.15, 164.35] | quasilinear | quasilinear |
| 128 | 2037.81 [2023.78, 2051.84] | 3104.42 [3088.51, 3120.33] | 370.97 [369.10, 372.83] | quasilinear | quasilinear |
| 256 | 8159.03 [8125.03, 8193.03] | 11720.24 [11695.45, 11745.04] | 865.06 [860.42, 869.70] | quasilinear | quasilinear |
| 512 | 32941.00 [32891.29, 32990.71] | 45921.83 [45836.34, 46007.33] | 1986.40 [1972.29, 2000.51] | quasilinear | quasilinear |
| 1024 | 132058.96 [131935.38, 132182.54] | 183705.56 [183606.68, 183804.43] | 4588.02 [4570.84, 4605.21] | quasilinear | quasilinear |

## Quasilinear against the other two algorithms

Each cell divides the time of the named algorithm by the time of the quasilinear
algorithm, so a value above 1 means that quasilinear was the faster, and the
count after it gives the blocks in which the named algorithm was the faster.

**Batch mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 0.971 [0.954, 0.988], 17 of 24 | 1.545 [1.531, 1.559], 0 of 24 |
| 4 | 0.986 [0.979, 0.994], 19 of 24 | 1.394 [1.381, 1.406], 0 of 24 |
| 8 | 0.998 [0.990, 1.007], 14 of 24 | 1.144 [1.136, 1.151], 0 of 24 |
| 16 | 1.279 [1.269, 1.290], 0 of 24 | 1.067 [1.058, 1.075], 0 of 24 |
| 32 | 1.337 [1.324, 1.351], 0 of 24 | 1.019 [1.011, 1.028], 3 of 24 |
| 64 | 2.029 [2.014, 2.045], 0 of 24 | 1.969 [1.950, 1.989], 0 of 24 |
| 128 | 3.179 [3.151, 3.206], 0 of 24 | 5.323 [5.284, 5.364], 0 of 24 |
| 256 | 5.408 [5.374, 5.442], 0 of 24 | 8.222 [8.168, 8.277], 0 of 24 |
| 512 | 9.232 [9.170, 9.295], 0 of 24 | 13.415 [13.330, 13.501], 0 of 24 |
| 1024 | 16.104 [16.041, 16.166], 0 of 24 | 39.974 [39.808, 40.142], 0 of 24 |

**Single mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 1.062 [1.055, 1.068], 0 of 24 | 0.959 [0.947, 0.970], 22 of 24 |
| 4 | 1.067 [1.057, 1.077], 0 of 24 | 1.128 [1.118, 1.137], 0 of 24 |
| 8 | 1.027 [1.016, 1.038], 4 of 24 | 1.095 [1.084, 1.106], 0 of 24 |
| 16 | 1.177 [1.169, 1.186], 0 of 24 | 1.124 [1.116, 1.132], 0 of 24 |
| 32 | 1.836 [1.818, 1.855], 0 of 24 | 1.552 [1.538, 1.566], 0 of 24 |
| 64 | 3.097 [3.068, 3.126], 0 of 24 | 2.580 [2.556, 2.604], 0 of 24 |
| 128 | 5.493 [5.451, 5.536], 0 of 24 | 8.368 [8.315, 8.422], 0 of 24 |
| 256 | 9.432 [9.370, 9.494], 0 of 24 | 13.549 [13.475, 13.624], 0 of 24 |
| 512 | 16.585 [16.462, 16.710], 0 of 24 | 23.121 [22.963, 23.280], 0 of 24 |
| 1024 | 28.784 [28.680, 28.890], 0 of 24 | 40.042 [39.883, 40.201], 0 of 24 |

## Single products against batches

Each cell divides the time of a single product by the time of a batched product
of the same algorithm, so a value above 1 means that batching was the faster.

| N | Direct | Cariow-Cariowa | Quasilinear |
|---:|:---|:---|:---|
| 2 | 11.950 [11.787, 12.115] | 6.779 [6.687, 6.872] | 10.927 [10.822, 11.033] |
| 4 | 4.247 [4.211, 4.284] | 3.177 [3.142, 3.212] | 3.926 [3.895, 3.957] |
| 8 | 1.855 [1.835, 1.876] | 1.727 [1.713, 1.741] | 1.804 [1.787, 1.821] |
| 16 | 1.553 [1.538, 1.568] | 1.778 [1.762, 1.794] | 1.687 [1.675, 1.699] |
| 32 | 1.663 [1.641, 1.684] | 1.844 [1.831, 1.857] | 1.211 [1.199, 1.223] |
| 64 | 1.706 [1.691, 1.721] | 1.464 [1.448, 1.480] | 1.118 [1.110, 1.126] |
| 128 | 1.741 [1.723, 1.759] | 1.584 [1.572, 1.596] | 1.007 [0.999, 1.016] |
| 256 | 1.758 [1.748, 1.768] | 1.661 [1.655, 1.667] | 1.008 [0.999, 1.017] |
| 512 | 1.788 [1.782, 1.793] | 1.715 [1.711, 1.719] | 0.995 [0.985, 1.005] |
| 1024 | 1.785 [1.782, 1.789] | 1.001 [0.999, 1.002] | 0.999 [0.995, 1.003] |

## Specialized kernels

Besides its three algorithms, the library has kernels that are fixed circuits
for one algebra. A caller selects such a kernel by name, and the library never
selects one automatically. `octonion_rank44` multiplies octonions with 44
multiplications and 60 additions, where direct multiplication uses 64 and 56.
The table gives the time of each kernel in ns per product and divides it by the
time of the algorithm that the library selects at that dimension in that mode,
so a ratio below 1 means that the kernel was the faster, and the count after it
gives the blocks in which the kernel was the faster.

| Kernel | N | Mode | Time | Kernel / selected | Selected |
|:---|---:|:---|:---|:---|:---|
| `octonion_rank44` | 8 | batch | 4.20 [4.18, 4.23] | 0.917 [0.908, 0.926], 24 of 24 | direct |
| `octonion_rank44` | 8 | single | 7.99 [7.95, 8.03] | 0.964 [0.956, 0.973], 24 of 24 | quasilinear |

## Verification

In the first block of each task, outside the timers, the runner compared all
10,000 products of each corpus with the recursive reference implementation of
`tests/reference_cd.h`, which shares no code with the library, and required
every coordinate to agree within `128 * DBL_EPSILON * N * ||x|| * ||y||`. Every
product passed, and the largest difference in a coordinate was 5.48e-16 times
the product of the operand norms.

## Recorded data

The JSON file beside this report holds every observation, the settings of the
run, the hashes of the corpora, the runner, and every source file, and the build
record with the compiler options.
