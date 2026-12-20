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
| Processor | Cortex-X925 (aarch64), logical CPU 5 |
| Compiler | gcc 13.3.0 |
| Multiplication kernels | neon, 2 lanes |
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
| 2 | 0.48 [0.48, 0.48] | 0.79 [0.79, 0.79] | 0.52 [0.52, 0.52] | direct | direct |
| 4 | 1.51 [1.51, 1.52] | 2.14 [2.14, 2.14] | 1.54 [1.53, 1.54] | direct | direct |
| 8 | 4.81 [4.81, 4.82] | 5.57 [5.57, 5.58] | 4.82 [4.82, 4.82] | direct | direct |
| 16 | 23.34 [23.33, 23.36] | 21.19 [21.18, 21.20] | 23.96 [23.87, 24.04] | Cariow-Cariowa | Cariow-Cariowa |
| 32 | 91.03 [90.93, 91.12] | 80.15 [79.96, 80.35] | 76.13 [76.00, 76.26] | quasilinear | quasilinear |
| 64 | 353.62 [353.44, 353.81] | 354.30 [353.85, 354.74] | 193.58 [193.08, 194.08] | quasilinear | quasilinear |
| 128 | 1413.61 [1411.75, 1415.47] | 4069.40 [4063.71, 4075.09] | 476.81 [476.14, 477.48] | quasilinear | quasilinear |
| 256 | 5867.78 [5863.68, 5871.89] | 15369.32 [15351.93, 15386.72] | 1117.89 [1114.38, 1121.40] | quasilinear | quasilinear |
| 512 | 22645.42 [22633.60, 22657.23] | 51785.02 [51750.69, 51819.35] | 2843.94 [2834.72, 2853.17] | quasilinear | quasilinear |
| 1024 | 89436.95 [89403.89, 89470.02] | 371689.95 [370809.37, 372570.54] | 6433.70 [6420.05, 6447.34] | quasilinear | quasilinear |

## Single products

Times are in ns per product.

| N | Direct | Cariow-Cariowa | Quasilinear | Fastest | Selected |
|---:|:---|:---|:---|:---|:---|
| 2 | 4.68 [4.65, 4.71] | 4.63 [4.62, 4.63] | 4.63 [4.63, 4.63] | tie (Cariow-Cariowa, quasilinear) | direct |
| 4 | 5.26 [5.25, 5.26] | 5.87 [5.87, 5.87] | 6.17 [6.17, 6.18] | direct | direct |
| 8 | 11.74 [11.73, 11.74] | 12.35 [12.35, 12.35] | 11.74 [11.74, 11.74] | tie (direct, quasilinear) | direct |
| 16 | 34.89 [34.86, 34.91] | 37.23 [37.21, 37.25] | 41.13 [40.89, 41.36] | direct | direct |
| 32 | 154.74 [153.36, 156.11] | 181.71 [181.20, 182.21] | 85.53 [85.46, 85.61] | quasilinear | quasilinear |
| 64 | 597.51 [597.04, 597.98] | 591.34 [590.27, 592.42] | 195.46 [195.30, 195.62] | quasilinear | quasilinear |
| 128 | 2409.34 [2393.39, 2425.30] | 6286.62 [6190.86, 6382.38] | 448.80 [448.28, 449.32] | quasilinear | quasilinear |
| 256 | 9669.56 [9664.33, 9674.79] | 23636.04 [23590.66, 23681.42] | 1113.06 [1106.70, 1119.42] | quasilinear | quasilinear |
| 512 | 39183.27 [38726.46, 39640.08] | 92223.63 [92071.24, 92376.02] | 2852.07 [2839.45, 2864.70] | quasilinear | quasilinear |
| 1024 | 155872.39 [155825.18, 155919.59] | 370285.94 [369888.49, 370683.39] | 6432.90 [6417.05, 6448.75] | quasilinear | quasilinear |

## Quasilinear against the other two algorithms

Each cell divides the time of the named algorithm by the time of the quasilinear
algorithm, so a value above 1 means that quasilinear was the faster, and the
count after it gives the blocks in which the named algorithm was the faster.

**Batch mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 0.930 [0.924, 0.936], 24 of 24 | 1.517 [1.507, 1.528], 0 of 24 |
| 4 | 0.985 [0.984, 0.987], 24 of 24 | 1.394 [1.391, 1.397], 0 of 24 |
| 8 | 0.999 [0.999, 1.000], 17 of 24 | 1.157 [1.156, 1.158], 0 of 24 |
| 16 | 0.974 [0.971, 0.978], 24 of 24 | 0.885 [0.881, 0.888], 24 of 24 |
| 32 | 1.196 [1.193, 1.198], 0 of 24 | 1.053 [1.050, 1.056], 0 of 24 |
| 64 | 1.827 [1.822, 1.832], 0 of 24 | 1.830 [1.825, 1.836], 0 of 24 |
| 128 | 2.965 [2.959, 2.970], 0 of 24 | 8.535 [8.517, 8.553], 0 of 24 |
| 256 | 5.249 [5.234, 5.264], 0 of 24 | 13.749 [13.704, 13.794], 0 of 24 |
| 512 | 7.963 [7.936, 7.990], 0 of 24 | 18.209 [18.149, 18.270], 0 of 24 |
| 1024 | 13.901 [13.869, 13.934], 0 of 24 | 57.772 [57.584, 57.962], 0 of 24 |

**Single mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 1.010 [1.004, 1.016], 0 of 24 | 1.000 [0.999, 1.000], 17 of 24 |
| 4 | 0.851 [0.851, 0.852], 24 of 24 | 0.950 [0.950, 0.951], 24 of 24 |
| 8 | 1.000 [0.999, 1.000], 14 of 24 | 1.052 [1.052, 1.052], 0 of 24 |
| 16 | 0.848 [0.843, 0.853], 24 of 24 | 0.905 [0.900, 0.911], 24 of 24 |
| 32 | 1.809 [1.793, 1.825], 0 of 24 | 2.124 [2.118, 2.131], 0 of 24 |
| 64 | 3.057 [3.054, 3.060], 0 of 24 | 3.025 [3.020, 3.031], 0 of 24 |
| 128 | 5.368 [5.333, 5.403], 0 of 24 | 14.000 [13.800, 14.203], 0 of 24 |
| 256 | 8.688 [8.640, 8.736], 0 of 24 | 21.237 [21.105, 21.369], 0 of 24 |
| 512 | 13.734 [13.568, 13.903], 0 of 24 | 32.337 [32.169, 32.506], 0 of 24 |
| 1024 | 24.231 [24.173, 24.289], 0 of 24 | 57.562 [57.377, 57.747], 0 of 24 |

## Single products against batches

Each cell divides the time of a single product by the time of a batched product
of the same algorithm, so a value above 1 means that batching was the faster.

| N | Direct | Cariow-Cariowa | Quasilinear |
|---:|:---|:---|:---|
| 2 | 9.678 [9.612, 9.745] | 5.871 [5.860, 5.883] | 8.911 [8.853, 8.970] |
| 4 | 3.473 [3.468, 3.478] | 2.741 [2.737, 2.744] | 4.020 [4.014, 4.026] |
| 8 | 2.439 [2.437, 2.440] | 2.216 [2.213, 2.218] | 2.437 [2.436, 2.438] |
| 16 | 1.495 [1.493, 1.496] | 1.757 [1.756, 1.758] | 1.717 [1.706, 1.728] |
| 32 | 1.700 [1.685, 1.714] | 2.267 [2.259, 2.275] | 1.124 [1.122, 1.126] |
| 64 | 1.690 [1.688, 1.691] | 1.669 [1.665, 1.673] | 1.010 [1.007, 1.013] |
| 128 | 1.704 [1.693, 1.716] | 1.544 [1.523, 1.565] | 0.941 [0.939, 0.943] |
| 256 | 1.648 [1.646, 1.650] | 1.538 [1.535, 1.541] | 0.996 [0.989, 1.002] |
| 512 | 1.730 [1.710, 1.749] | 1.781 [1.778, 1.784] | 1.003 [0.998, 1.007] |
| 1024 | 1.743 [1.742, 1.744] | 0.996 [0.994, 0.999] | 1.000 [0.997, 1.003] |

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
| `octonion_rank44` | 8 | batch | 4.48 [4.47, 4.48] | 0.930 [0.929, 0.931], 24 of 24 | direct |
| `octonion_rank44` | 8 | single | 11.13 [11.13, 11.13] | 0.948 [0.948, 0.949], 24 of 24 | direct |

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
