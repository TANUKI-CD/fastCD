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
| Multiplication kernels | none, the build has only the scalar code |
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
| 2 | 1.35 [1.33, 1.38] | 1.55 [1.51, 1.59] | 1.03 [1.01, 1.05] | quasilinear | direct |
| 4 | 3.89 [3.82, 3.96] | 4.70 [4.62, 4.77] | 3.56 [3.50, 3.63] | quasilinear | direct |
| 8 | 12.49 [12.21, 12.77] | 14.18 [13.79, 14.57] | 18.29 [17.31, 19.27] | direct | direct |
| 16 | 65.42 [63.81, 67.02] | 92.20 [90.62, 93.77] | 84.83 [83.56, 86.10] | direct | direct |
| 32 | 266.42 [260.45, 272.40] | 426.22 [405.10, 447.35] | 280.66 [277.37, 283.95] | direct | quasilinear |
| 64 | 1094.88 [1077.94, 1111.81] | 1917.79 [1883.54, 1952.03] | 704.01 [688.58, 719.44] | quasilinear | quasilinear |
| 128 | 4406.31 [4323.96, 4488.66] | 8015.70 [7770.28, 8261.12] | 1765.57 [1685.36, 1845.77] | quasilinear | quasilinear |
| 256 | 18134.90 [17744.36, 18525.43] | 28558.59 [27997.70, 29119.48] | 4314.84 [4246.68, 4383.00] | quasilinear | quasilinear |
| 512 | 73089.33 [70746.00, 75432.66] | 112188.75 [110149.34, 114228.15] | 9762.37 [9592.53, 9932.20] | quasilinear | quasilinear |
| 1024 | 280238.39 [277859.43, 282617.36] | 437719.64 [426852.45, 448586.82] | 20576.15 [20303.60, 20848.70] | quasilinear | quasilinear |

## Single products

Times are in ns per product.

| N | Direct | Cariow-Cariowa | Quasilinear | Fastest | Selected |
|---:|:---|:---|:---|:---|:---|
| 2 | 11.99 [11.50, 12.49] | 14.46 [14.21, 14.72] | 11.51 [11.30, 11.71] | quasilinear | direct |
| 4 | 14.05 [13.90, 14.20] | 18.10 [17.86, 18.34] | 14.47 [14.27, 14.66] | direct | direct |
| 8 | 25.46 [24.22, 26.69] | 39.64 [37.73, 41.54] | 34.22 [33.64, 34.81] | direct | direct |
| 16 | 80.61 [79.63, 81.59] | 115.72 [114.38, 117.05] | 93.21 [91.89, 94.53] | direct | direct |
| 32 | 297.05 [291.71, 302.40] | 457.33 [446.82, 467.85] | 303.54 [289.10, 317.98] | tie (direct, quasilinear) | quasilinear |
| 64 | 1143.07 [1121.64, 1164.50] | 1975.13 [1943.73, 2006.53] | 722.72 [711.29, 734.15] | quasilinear | quasilinear |
| 128 | 4492.86 [4401.46, 4584.26] | 8276.45 [7921.97, 8630.92] | 1750.22 [1722.39, 1778.05] | quasilinear | quasilinear |
| 256 | 17749.20 [17476.80, 18021.61] | 28717.54 [28095.44, 29339.64] | 4416.73 [4309.58, 4523.88] | quasilinear | quasilinear |
| 512 | 71563.75 [70597.26, 72530.24] | 113123.42 [109760.24, 116486.60] | 9813.30 [9634.97, 9991.64] | quasilinear | quasilinear |
| 1024 | 282047.02 [278224.11, 285869.94] | 436154.27 [430383.51, 441925.03] | 20932.37 [20563.89, 21300.84] | quasilinear | quasilinear |

## Quasilinear against the other two algorithms

Each cell divides the time of the named algorithm by the time of the quasilinear
algorithm, so a value above 1 means that quasilinear was the faster, and the
count after it gives the blocks in which the named algorithm was the faster.

**Batch mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 1.310 [1.279, 1.343], 0 of 24 | 1.500 [1.466, 1.535], 0 of 24 |
| 4 | 1.091 [1.068, 1.115], 1 of 24 | 1.318 [1.286, 1.351], 0 of 24 |
| 8 | 0.686 [0.662, 0.711], 24 of 24 | 0.779 [0.753, 0.805], 24 of 24 |
| 16 | 0.770 [0.750, 0.791], 24 of 24 | 1.087 [1.058, 1.116], 2 of 24 |
| 32 | 0.948 [0.932, 0.965], 21 of 24 | 1.511 [1.445, 1.579], 0 of 24 |
| 64 | 1.556 [1.526, 1.587], 0 of 24 | 2.725 [2.652, 2.800], 0 of 24 |
| 128 | 2.505 [2.423, 2.589], 0 of 24 | 4.550 [4.366, 4.743], 0 of 24 |
| 256 | 4.201 [4.091, 4.314], 0 of 24 | 6.617 [6.447, 6.791], 0 of 24 |
| 512 | 7.475 [7.224, 7.734], 0 of 24 | 11.491 [11.202, 11.788], 0 of 24 |
| 1024 | 13.623 [13.417, 13.833], 0 of 24 | 21.251 [20.666, 21.854], 0 of 24 |

**Single mode**

| N | Direct / quasilinear | Cariow-Cariowa / quasilinear |
|---:|:---|:---|
| 2 | 1.039 [1.005, 1.075], 8 of 24 | 1.257 [1.236, 1.279], 0 of 24 |
| 4 | 0.971 [0.959, 0.984], 19 of 24 | 1.251 [1.235, 1.267], 0 of 24 |
| 8 | 0.740 [0.710, 0.772], 23 of 24 | 1.153 [1.115, 1.193], 0 of 24 |
| 16 | 0.865 [0.848, 0.882], 23 of 24 | 1.242 [1.221, 1.263], 0 of 24 |
| 32 | 0.982 [0.945, 1.021], 12 of 24 | 1.512 [1.443, 1.584], 1 of 24 |
| 64 | 1.581 [1.549, 1.614], 0 of 24 | 2.733 [2.683, 2.784], 0 of 24 |
| 128 | 2.566 [2.516, 2.617], 0 of 24 | 4.710 [4.523, 4.905], 0 of 24 |
| 256 | 4.022 [3.907, 4.142], 0 of 24 | 6.504 [6.300, 6.715], 0 of 24 |
| 512 | 7.295 [7.168, 7.425], 0 of 24 | 11.513 [11.180, 11.857], 0 of 24 |
| 1024 | 13.479 [13.221, 13.741], 0 of 24 | 20.844 [20.419, 21.277], 0 of 24 |

## Single products against batches

Each cell divides the time of a single product by the time of a batched product
of the same algorithm, so a value above 1 means that batching was the faster.

| N | Direct | Cariow-Cariowa | Quasilinear |
|---:|:---|:---|:---|
| 2 | 8.829 [8.579, 9.087] | 9.331 [9.120, 9.548] | 11.132 [10.953, 11.314] |
| 4 | 3.613 [3.545, 3.683] | 3.853 [3.775, 3.933] | 4.060 [3.991, 4.131] |
| 8 | 2.030 [1.940, 2.124] | 2.786 [2.684, 2.891] | 1.881 [1.807, 1.958] |
| 16 | 1.234 [1.200, 1.269] | 1.256 [1.235, 1.277] | 1.099 [1.085, 1.113] |
| 32 | 1.115 [1.092, 1.139] | 1.078 [1.029, 1.129] | 1.077 [1.038, 1.117] |
| 64 | 1.044 [1.025, 1.063] | 1.030 [1.012, 1.048] | 1.027 [1.005, 1.050] |
| 128 | 1.019 [0.999, 1.041] | 1.030 [0.985, 1.077] | 0.995 [0.963, 1.029] |
| 256 | 0.979 [0.959, 1.000] | 1.005 [0.979, 1.033] | 1.023 [0.998, 1.048] |
| 512 | 0.981 [0.950, 1.013] | 1.007 [0.977, 1.038] | 1.005 [0.982, 1.029] |
| 1024 | 1.006 [0.991, 1.022] | 0.997 [0.971, 1.025] | 1.017 [0.999, 1.035] |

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
| `octonion_rank44` | 8 | batch | 11.09 [10.83, 11.34] | 0.888 [0.873, 0.903], 24 of 24 | direct |
| `octonion_rank44` | 8 | single | 28.43 [27.85, 29.01] | 1.121 [1.071, 1.174], 3 of 24 | direct |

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
