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
| Processor | Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz (x86_64), logical CPU 2 |
| Compiler | gcc 16.2.1 20260810 |
| Multiplication kernels | avx2, 4 lanes |
| Source | commit `8a80c7421777` |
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
| 2 | 0.87 [0.79, 0.94] | 1.23 [1.18, 1.27] | 0.86 [0.83, 0.89] | tie (quasilinear, direct) | quasilinear |
| 4 | 3.07 [2.98, 3.17] | 4.19 [4.07, 4.32] | 3.10 [3.01, 3.19] | tie (direct, quasilinear) | quasilinear |
| 8 | 9.32 [9.07, 9.57] | 10.08 [9.78, 10.38] | 9.27 [8.98, 9.56] | tie (quasilinear, direct) | direct |
| 16 | 40.91 [38.82, 42.99] | 29.60 [28.41, 30.78] | 28.38 [27.26, 29.51] | tie (quasilinear, Cariow-Cariowa) | Cariow-Cariowa |
| 32 | 181.86 [171.11, 192.61] | 143.49 [136.90, 150.07] | 107.11 [103.38, 110.84] | quasilinear | quasilinear |
| 64 | 626.41 [599.25, 653.57] | 567.49 [552.42, 582.55] | 265.74 [251.73, 279.76] | quasilinear | quasilinear |
| 128 | 2657.19 [2453.97, 2860.42] | 2730.39 [2660.33, 2800.44] | 710.84 [689.50, 732.17] | quasilinear | quasilinear |
| 256 | 10039.13 [9592.68, 10485.57] | 10226.87 [9939.88, 10513.85] | 1924.25 [1860.57, 1987.94] | quasilinear | quasilinear |
| 512 | 39587.57 [38493.71, 40681.43] | 72434.89 [70469.01, 74400.76] | 4643.41 [4437.53, 4849.29] | quasilinear | quasilinear |
| 1024 | 151061.08 [145859.86, 156262.29] | 432756.13 [428855.80, 436656.47] | 10444.17 [9759.14, 11129.19] | quasilinear | quasilinear |

## Single products

Times are in ns per product.

| N | Direct | Cariow-Cariowa | Quasilinear | Fastest | Selected |
|---:|:---|:---|:---|:---|:---|
| 2 | 10.54 [10.33, 10.75] | 13.93 [13.60, 14.26] | 11.85 [11.55, 12.15] | direct | direct |
| 4 | 12.47 [12.25, 12.69] | 17.12 [16.83, 17.42] | 14.16 [13.90, 14.43] | direct | direct |
| 8 | 24.23 [23.07, 25.39] | 37.29 [36.33, 38.25] | 35.40 [33.85, 36.95] | direct | direct |
| 16 | 48.16 [45.48, 50.85] | 114.12 [112.43, 115.80] | 99.95 [98.44, 101.46] | direct | direct |
| 32 | 204.92 [194.12, 215.72] | 464.07 [448.68, 479.45] | 182.04 [174.31, 189.78] | quasilinear | quasilinear |
| 64 | 754.32 [721.35, 787.28] | 1928.43 [1868.26, 1988.60] | 348.86 [319.84, 377.88] | quasilinear | quasilinear |
| 128 | 2953.72 [2831.74, 3075.71] | 7835.57 [7600.66, 8070.48] | 796.04 [761.56, 830.52] | quasilinear | quasilinear |
| 256 | 12073.18 [11419.41, 12726.94] | 29438.88 [28504.96, 30372.81] | 1955.24 [1876.69, 2033.78] | quasilinear | quasilinear |
| 512 | 46954.14 [45873.58, 48034.69] | 114222.43 [111827.10, 116617.76] | 4551.54 [4403.29, 4699.78] | quasilinear | quasilinear |
| 1024 | 186072.27 [182156.57, 189987.97] | 441954.62 [436723.48, 447185.76] | 10062.03 [9581.14, 10542.93] | quasilinear | quasilinear |

## Quasilinear against the other two algorithms

Each cell divides the time of the named algorithm by the time of the quasilinear
algorithm, so a value above 1 means that quasilinear was the faster, and the
count after it gives the blocks in which the named algorithm was the faster.

**Batch mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 0.998 [0.933, 1.068], 15 of 24 | 1.428 [1.383, 1.473], 0 of 24 |
| 4 | 0.991 [0.950, 1.034], 13 of 24 | 1.352 [1.297, 1.408], 0 of 24 |
| 8 | 1.006 [0.970, 1.043], 12 of 24 | 1.087 [1.060, 1.115], 2 of 24 |
| 16 | 1.438 [1.357, 1.522], 0 of 24 | 1.043 [0.996, 1.092], 6 of 24 |
| 32 | 1.690 [1.614, 1.769], 0 of 24 | 1.336 [1.283, 1.392], 0 of 24 |
| 64 | 2.362 [2.261, 2.468], 0 of 24 | 2.146 [2.039, 2.259], 0 of 24 |
| 128 | 3.701 [3.509, 3.903], 0 of 24 | 3.843 [3.679, 4.015], 0 of 24 |
| 256 | 5.207 [4.969, 5.456], 0 of 24 | 5.319 [5.139, 5.506], 0 of 24 |
| 512 | 8.551 [8.232, 8.881], 0 of 24 | 15.647 [14.952, 16.374], 0 of 24 |
| 1024 | 14.555 [13.869, 15.274], 0 of 24 | 41.813 [39.482, 44.282], 0 of 24 |

**Single mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 0.890 [0.876, 0.904], 24 of 24 | 1.176 [1.151, 1.201], 0 of 24 |
| 4 | 0.881 [0.864, 0.897], 24 of 24 | 1.209 [1.179, 1.240], 0 of 24 |
| 8 | 0.683 [0.645, 0.725], 24 of 24 | 1.056 [1.015, 1.099], 4 of 24 |
| 16 | 0.479 [0.455, 0.504], 24 of 24 | 1.142 [1.115, 1.169], 0 of 24 |
| 32 | 1.123 [1.089, 1.158], 1 of 24 | 2.554 [2.451, 2.662], 0 of 24 |
| 64 | 2.180 [2.071, 2.295], 0 of 24 | 5.585 [5.295, 5.892], 0 of 24 |
| 128 | 3.713 [3.538, 3.897], 0 of 24 | 9.870 [9.466, 10.292], 0 of 24 |
| 256 | 6.160 [5.809, 6.533], 0 of 24 | 15.081 [14.558, 15.624], 0 of 24 |
| 512 | 10.330 [9.928, 10.748], 0 of 24 | 25.134 [24.207, 26.097], 0 of 24 |
| 1024 | 18.564 [17.750, 19.415], 0 of 24 | 44.127 [42.262, 46.075], 0 of 24 |

## Single products against batches

Each cell divides the time of a single product by the time of a batched product
of the same algorithm, so a value above 1 means that batching was the faster.

| N | Direct | Cariow-Cariowa | Quasilinear |
|---:|:---|:---|:---|
| 2 | 12.323 [11.542, 13.157] | 11.386 [11.083, 11.696] | 13.822 [13.407, 14.250] |
| 4 | 4.064 [3.917, 4.217] | 4.092 [3.950, 4.239] | 4.574 [4.417, 4.736] |
| 8 | 2.590 [2.472, 2.713] | 3.702 [3.560, 3.849] | 3.811 [3.648, 3.982] |
| 16 | 1.176 [1.085, 1.275] | 3.868 [3.725, 4.017] | 3.533 [3.391, 3.682] |
| 32 | 1.128 [1.067, 1.192] | 3.244 [3.109, 3.384] | 1.697 [1.637, 1.760] |
| 64 | 1.204 [1.158, 1.252] | 3.396 [3.282, 3.513] | 1.305 [1.240, 1.373] |
| 128 | 1.121 [1.058, 1.187] | 2.868 [2.768, 2.973] | 1.117 [1.067, 1.169] |
| 256 | 1.201 [1.129, 1.276] | 2.877 [2.778, 2.980] | 1.015 [0.966, 1.067] |
| 512 | 1.187 [1.142, 1.233] | 1.578 [1.527, 1.631] | 0.982 [0.949, 1.017] |
| 1024 | 1.234 [1.197, 1.272] | 1.021 [1.006, 1.036] | 0.968 [0.917, 1.021] |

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
| `octonion_rank44` | 8 | batch | 8.42 [8.20, 8.63] | 0.903 [0.885, 0.922], 23 of 24 | direct |
| `octonion_rank44` | 8 | single | 26.01 [25.03, 26.99] | 1.076 [1.017, 1.139], 5 of 24 | direct |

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
