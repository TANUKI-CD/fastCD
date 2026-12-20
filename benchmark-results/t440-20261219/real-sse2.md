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
| Multiplication kernels | sse2, 2 lanes |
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
| 2 | 1.33 [1.30, 1.35] | 1.61 [1.59, 1.63] | 1.03 [1.01, 1.05] | quasilinear | quasilinear |
| 4 | 3.97 [3.90, 4.03] | 4.75 [4.69, 4.81] | 3.92 [3.82, 4.02] | tie (quasilinear, direct) | quasilinear |
| 8 | 12.37 [12.05, 12.69] | 14.47 [14.16, 14.78] | 17.97 [17.56, 18.39] | direct | direct |
| 16 | 56.42 [55.19, 57.64] | 52.00 [48.72, 55.28] | 49.48 [48.36, 50.60] | tie (quasilinear, Cariow-Cariowa) | Cariow-Cariowa |
| 32 | 270.99 [263.62, 278.37] | 238.49 [231.68, 245.30] | 161.49 [155.63, 167.35] | quasilinear | quasilinear |
| 64 | 1177.89 [1154.15, 1201.63] | 1031.68 [1009.32, 1054.05] | 416.89 [407.54, 426.23] | quasilinear | quasilinear |
| 128 | 4740.01 [4645.20, 4834.82] | 5428.87 [5202.71, 5655.03] | 1237.68 [1205.50, 1269.86] | quasilinear | quasilinear |
| 256 | 18486.66 [17934.12, 19039.19] | 18688.09 [18109.86, 19266.33] | 2867.05 [2810.29, 2923.81] | quasilinear | quasilinear |
| 512 | 73156.36 [71573.25, 74739.47] | 71787.89 [69476.26, 74099.52] | 6508.63 [6400.37, 6616.89] | quasilinear | quasilinear |
| 1024 | 288710.30 [285260.36, 292160.23] | 432764.42 [420986.51, 444542.33] | 14403.24 [14208.35, 14598.14] | quasilinear | quasilinear |

## Single products

Times are in ns per product.

| N | Direct | Cariow-Cariowa | Quasilinear | Fastest | Selected |
|---:|:---|:---|:---|:---|:---|
| 2 | 10.47 [10.33, 10.61] | 13.74 [13.49, 13.99] | 11.42 [11.28, 11.56] | direct | direct |
| 4 | 12.82 [12.58, 13.05] | 17.90 [16.94, 18.86] | 14.47 [14.32, 14.61] | direct | direct |
| 8 | 25.31 [24.62, 26.00] | 36.54 [35.86, 37.23] | 34.33 [33.63, 35.02] | direct | direct |
| 16 | 72.79 [71.65, 73.93] | 121.96 [109.86, 134.05] | 99.98 [97.42, 102.54] | direct | direct |
| 32 | 302.49 [288.86, 316.13] | 459.86 [449.35, 470.37] | 212.64 [205.25, 220.03] | quasilinear | quasilinear |
| 64 | 1117.40 [1086.40, 1148.40] | 1931.02 [1881.28, 1980.75] | 461.35 [452.88, 469.81] | quasilinear | quasilinear |
| 128 | 4472.81 [4407.75, 4537.86] | 8282.06 [8009.55, 8554.58] | 1157.41 [1136.53, 1178.29] | quasilinear | quasilinear |
| 256 | 17597.22 [17276.06, 17918.39] | 28917.84 [28410.51, 29425.18] | 2922.17 [2859.37, 2984.96] | quasilinear | quasilinear |
| 512 | 70580.59 [69443.05, 71718.12] | 111323.52 [108731.45, 113915.59] | 6508.14 [6377.66, 6638.63] | quasilinear | quasilinear |
| 1024 | 281391.03 [278090.32, 284691.73] | 436968.96 [432423.42, 441514.51] | 14811.15 [14301.30, 15321.00] | quasilinear | quasilinear |

## Quasilinear against the other two algorithms

Each cell divides the time of the named algorithm by the time of the quasilinear
algorithm, so a value above 1 means that quasilinear was the faster, and the
count after it gives the blocks in which the named algorithm was the faster.

**Batch mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 1.285 [1.262, 1.308], 0 of 24 | 1.561 [1.544, 1.578], 0 of 24 |
| 4 | 1.014 [0.987, 1.041], 10 of 24 | 1.213 [1.184, 1.243], 0 of 24 |
| 8 | 0.688 [0.669, 0.708], 24 of 24 | 0.805 [0.791, 0.820], 24 of 24 |
| 16 | 1.140 [1.118, 1.164], 0 of 24 | 1.044 [0.999, 1.091], 7 of 24 |
| 32 | 1.680 [1.613, 1.750], 0 of 24 | 1.478 [1.428, 1.531], 0 of 24 |
| 64 | 2.826 [2.737, 2.919], 0 of 24 | 2.475 [2.410, 2.542], 0 of 24 |
| 128 | 3.833 [3.692, 3.978], 0 of 24 | 4.375 [4.206, 4.549], 0 of 24 |
| 256 | 6.440 [6.226, 6.661], 0 of 24 | 6.509 [6.307, 6.717], 0 of 24 |
| 512 | 11.234 [10.943, 11.533], 0 of 24 | 11.009 [10.630, 11.402], 0 of 24 |
| 1024 | 20.047 [19.702, 20.398], 0 of 24 | 30.009 [29.282, 30.755], 0 of 24 |

**Single mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 0.917 [0.901, 0.933], 24 of 24 | 1.203 [1.177, 1.229], 0 of 24 |
| 4 | 0.885 [0.868, 0.904], 23 of 24 | 1.230 [1.174, 1.289], 0 of 24 |
| 8 | 0.737 [0.715, 0.759], 24 of 24 | 1.065 [1.049, 1.081], 2 of 24 |
| 16 | 0.729 [0.714, 0.744], 24 of 24 | 1.202 [1.121, 1.288], 0 of 24 |
| 32 | 1.420 [1.359, 1.484], 0 of 24 | 2.166 [2.105, 2.229], 0 of 24 |
| 64 | 2.420 [2.345, 2.496], 0 of 24 | 4.182 [4.070, 4.296], 0 of 24 |
| 128 | 3.866 [3.779, 3.954], 0 of 24 | 7.142 [6.893, 7.401], 0 of 24 |
| 256 | 6.024 [5.869, 6.183], 0 of 24 | 9.900 [9.673, 10.133], 0 of 24 |
| 512 | 10.849 [10.528, 11.180], 0 of 24 | 17.100 [16.532, 17.687], 0 of 24 |
| 1024 | 19.044 [18.411, 19.700], 0 of 24 | 29.576 [28.556, 30.633], 0 of 24 |

## Single products against batches

Each cell divides the time of a single product by the time of a batched product
of the same algorithm, so a value above 1 means that batching was the faster.

| N | Direct | Cariow-Cariowa | Quasilinear |
|---:|:---|:---|:---|
| 2 | 7.902 [7.755, 8.053] | 8.532 [8.394, 8.672] | 11.074 [10.928, 11.222] |
| 4 | 3.229 [3.150, 3.309] | 3.749 [3.586, 3.919] | 3.696 [3.592, 3.803] |
| 8 | 2.045 [1.982, 2.111] | 2.526 [2.469, 2.585] | 1.911 [1.864, 1.959] |
| 16 | 1.291 [1.266, 1.316] | 2.325 [2.159, 2.503] | 2.020 [1.976, 2.064] |
| 32 | 1.113 [1.068, 1.161] | 1.930 [1.868, 1.994] | 1.317 [1.288, 1.347] |
| 64 | 0.948 [0.919, 0.977] | 1.871 [1.823, 1.920] | 1.107 [1.077, 1.138] |
| 128 | 0.944 [0.921, 0.968] | 1.528 [1.469, 1.589] | 0.936 [0.906, 0.967] |
| 256 | 0.953 [0.922, 0.986] | 1.550 [1.494, 1.608] | 1.019 [0.996, 1.042] |
| 512 | 0.965 [0.938, 0.994] | 1.553 [1.495, 1.613] | 1.000 [0.984, 1.015] |
| 1024 | 0.975 [0.959, 0.990] | 1.011 [0.984, 1.039] | 1.026 [0.991, 1.062] |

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
| `octonion_rank44` | 8 | batch | 11.18 [10.50, 11.87] | 0.898 [0.864, 0.935], 23 of 24 | direct |
| `octonion_rank44` | 8 | single | 27.13 [26.32, 27.93] | 1.071 [1.042, 1.102], 5 of 24 | direct |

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
