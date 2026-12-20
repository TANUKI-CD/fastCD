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
| Multiplication kernels | avx512, 8 lanes |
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
| 2 | 0.59 [0.57, 0.61] | 0.76 [0.73, 0.79] | 0.62 [0.59, 0.65] | direct | quasilinear |
| 4 | 2.14 [2.05, 2.23] | 2.49 [2.40, 2.57] | 2.14 [2.07, 2.21] | tie (quasilinear, direct) | quasilinear |
| 8 | 8.44 [8.19, 8.69] | 8.19 [8.00, 8.37] | 8.32 [8.12, 8.52] | tie (Cariow-Cariowa, quasilinear) | direct |
| 16 | 26.72 [25.77, 27.67] | 21.95 [21.14, 22.75] | 21.73 [20.91, 22.55] | tie (quasilinear, Cariow-Cariowa) | Cariow-Cariowa |
| 32 | 96.35 [93.03, 99.67] | 88.72 [84.81, 92.63] | 68.40 [66.57, 70.23] | quasilinear | quasilinear |
| 64 | 348.89 [337.19, 360.59] | 382.63 [369.65, 395.61] | 185.86 [179.86, 191.87] | quasilinear | quasilinear |
| 128 | 1281.62 [1240.69, 1322.55] | 1634.00 [1567.34, 1700.65] | 510.05 [496.20, 523.89] | quasilinear | quasilinear |
| 256 | 4951.55 [4728.43, 5174.67] | 9825.91 [9512.44, 10139.38] | 1525.65 [1479.28, 1572.01] | quasilinear | quasilinear |
| 512 | 17699.84 [17169.89, 18229.80] | 68780.96 [68167.67, 69394.25] | 3454.89 [3353.72, 3556.06] | quasilinear | quasilinear |
| 1024 | 69806.27 [67909.15, 71703.39] | 424931.24 [420764.23, 429098.24] | 7667.99 [7461.26, 7874.73] | quasilinear | quasilinear |

## Single products

Times are in ns per product.

| N | Direct | Cariow-Cariowa | Quasilinear | Fastest | Selected |
|---:|:---|:---|:---|:---|:---|
| 2 | 10.36 [10.26, 10.46] | 13.70 [13.45, 13.95] | 11.47 [11.30, 11.63] | direct | direct |
| 4 | 12.49 [12.28, 12.69] | 17.23 [16.83, 17.63] | 14.12 [13.96, 14.27] | direct | direct |
| 8 | 23.46 [22.81, 24.11] | 35.82 [35.24, 36.40] | 33.52 [33.12, 33.92] | direct | direct |
| 16 | 44.04 [42.64, 45.43] | 114.71 [113.56, 115.87] | 97.97 [96.88, 99.05] | direct | direct |
| 32 | 207.93 [200.02, 215.84] | 445.77 [435.79, 455.75] | 170.69 [167.44, 173.94] | quasilinear | quasilinear |
| 64 | 801.39 [768.54, 834.25] | 1951.11 [1927.61, 1974.62] | 344.90 [335.05, 354.75] | quasilinear | quasilinear |
| 128 | 3096.41 [3008.12, 3184.71] | 7759.46 [7642.51, 7876.40] | 585.97 [562.02, 609.93] | quasilinear | quasilinear |
| 256 | 12260.72 [11918.27, 12603.18] | 28286.48 [28029.95, 28543.01] | 1536.35 [1476.66, 1596.03] | quasilinear | quasilinear |
| 512 | 49507.29 [48289.79, 50724.79] | 110368.68 [109402.51, 111334.85] | 3547.62 [3427.63, 3667.62] | quasilinear | quasilinear |
| 1024 | 200426.51 [196327.30, 204525.71] | 431100.81 [425755.78, 436445.84] | 7687.07 [7462.62, 7911.52] | quasilinear | quasilinear |

## Quasilinear against the other two algorithms

Each cell divides the time of the named algorithm by the time of the quasilinear
algorithm, so a value above 1 means that quasilinear was the faster, and the
count after it gives the blocks in which the named algorithm was the faster.

**Batch mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 0.950 [0.902, 1.000], 14 of 24 | 1.228 [1.167, 1.293], 2 of 24 |
| 4 | 0.999 [0.957, 1.042], 12 of 24 | 1.162 [1.103, 1.224], 3 of 24 |
| 8 | 1.014 [0.982, 1.046], 10 of 24 | 0.984 [0.959, 1.010], 15 of 24 |
| 16 | 1.230 [1.171, 1.292], 1 of 24 | 1.010 [0.957, 1.066], 12 of 24 |
| 32 | 1.407 [1.341, 1.476], 0 of 24 | 1.293 [1.224, 1.366], 0 of 24 |
| 64 | 1.877 [1.819, 1.936], 0 of 24 | 2.058 [1.981, 2.138], 0 of 24 |
| 128 | 2.511 [2.402, 2.624], 0 of 24 | 3.196 [3.058, 3.340], 0 of 24 |
| 256 | 3.236 [3.074, 3.407], 0 of 24 | 6.441 [6.150, 6.745], 0 of 24 |
| 512 | 5.123 [4.926, 5.327], 0 of 24 | 19.948 [19.416, 20.494], 0 of 24 |
| 1024 | 9.103 [8.835, 9.380], 0 of 24 | 55.507 [54.038, 57.016], 0 of 24 |

**Single mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 0.904 [0.888, 0.920], 24 of 24 | 1.195 [1.170, 1.220], 0 of 24 |
| 4 | 0.884 [0.870, 0.898], 24 of 24 | 1.219 [1.189, 1.251], 0 of 24 |
| 8 | 0.699 [0.675, 0.724], 24 of 24 | 1.068 [1.051, 1.085], 1 of 24 |
| 16 | 0.449 [0.436, 0.461], 24 of 24 | 1.171 [1.155, 1.187], 0 of 24 |
| 32 | 1.215 [1.172, 1.259], 0 of 24 | 2.611 [2.548, 2.675], 0 of 24 |
| 64 | 2.319 [2.209, 2.434], 0 of 24 | 5.667 [5.520, 5.817], 0 of 24 |
| 128 | 5.297 [5.056, 5.549], 0 of 24 | 13.293 [12.695, 13.918], 0 of 24 |
| 256 | 7.995 [7.592, 8.420], 0 of 24 | 18.479 [17.830, 19.151], 0 of 24 |
| 512 | 13.977 [13.437, 14.538], 0 of 24 | 31.200 [30.099, 32.342], 0 of 24 |
| 1024 | 26.102 [25.400, 26.823], 0 of 24 | 56.181 [54.538, 57.874], 0 of 24 |

## Single products against batches

Each cell divides the time of a single product by the time of a batched product
of the same algorithm, so a value above 1 means that batching was the faster.

| N | Direct | Cariow-Cariowa | Quasilinear |
|---:|:---|:---|:---|
| 2 | 17.728 [17.136, 18.340] | 18.118 [17.499, 18.759] | 18.627 [17.893, 19.391] |
| 4 | 5.855 [5.594, 6.130] | 6.940 [6.655, 7.237] | 6.615 [6.384, 6.854] |
| 8 | 2.782 [2.688, 2.878] | 4.379 [4.263, 4.498] | 4.036 [3.945, 4.128] |
| 16 | 1.649 [1.584, 1.717] | 5.243 [5.059, 5.435] | 4.523 [4.361, 4.691] |
| 32 | 2.157 [2.064, 2.253] | 5.042 [4.823, 5.271] | 2.498 [2.431, 2.567] |
| 64 | 2.294 [2.194, 2.400] | 5.112 [4.954, 5.276] | 1.857 [1.787, 1.929] |
| 128 | 2.417 [2.317, 2.522] | 4.766 [4.549, 4.992] | 1.146 [1.099, 1.195] |
| 256 | 2.484 [2.348, 2.629] | 2.885 [2.805, 2.968] | 1.006 [0.956, 1.058] |
| 512 | 2.799 [2.714, 2.888] | 1.605 [1.587, 1.622] | 1.026 [0.992, 1.062] |
| 1024 | 2.874 [2.794, 2.955] | 1.014 [0.999, 1.030] | 1.002 [0.968, 1.038] |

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
| `octonion_rank44` | 8 | batch | 8.08 [7.93, 8.23] | 0.959 [0.928, 0.990], 19 of 24 | direct |
| `octonion_rank44` | 8 | single | 20.41 [19.84, 20.98] | 0.870 [0.842, 0.899], 23 of 24 | direct |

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
