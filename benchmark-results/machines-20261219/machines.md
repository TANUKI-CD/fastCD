# fastCD multiplication on several machines

This report puts the results of several machines side by side, each machine
having measured itself with the real protocol, the SIMD protocol, or both. It
shows whether the algorithm that the library selects automatically is the
fastest on every machine, what the SIMD kernels gain on each, and whether the
machines computed the same products bit for bit. The report of each machine,
next to its JSON file, gives the settings of its run and the interval of every
time.

## The machines

| Machine | Processor | Compiler | Multiplication kernels | Source |
|:---|:---|:---|:---|:---|
| x86 | Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz (x86_64) | gcc 16.2.1 20260810 | avx512, 8 lanes | commit `8a80c7421777` |
| arm | Cortex-X925 (aarch64) | gcc 13.3.0 | neon, 2 lanes | commit `8a80c7421777` |
| mac | Apple M1 (Virtual) (arm64) | apple clang 21.0.0 (clang-2100.5.3.3) | neon, 2 lanes | commit `892927661163` |

The results were not all built from the same source files. By the source hashes
in the build records, the results fall into these groups of equal sources: x86
(real), x86 (simd), arm (real), arm (simd); mac (real), mac (simd).

## The automatic selection

The tables of this section come from the real protocol, which times the direct,
Cariow-Cariowa, and quasilinear algorithms at each dimension. For each mode, the
first table names the algorithm with the lowest mean time on each machine, or a
tie when the interval of the ratio between the two lowest means contains 1,
beside the algorithm that the library selects. The second gives what that
selection costs where another algorithm had the lowest mean: the time of the
selected algorithm divided by the lowest, as the geometric mean of the ratios
within each block with its 95% interval. The third gives the time of the
selected algorithm in ns per product.

### Batch mode

**Fastest algorithm**

| N | x86 | arm | mac | Selected |
|---:|:---|:---|:---|:---|
| 2 | direct | direct | direct | quasilinear / direct |
| 4 | tie (quasilinear, direct) | direct | direct | quasilinear / direct |
| 8 | tie (Cariow-Cariowa, quasilinear) | direct | tie (direct, quasilinear) | direct |
| 16 | tie (quasilinear, Cariow-Cariowa) | Cariow-Cariowa | quasilinear | Cariow-Cariowa / quasilinear |
| 32 | quasilinear | quasilinear | quasilinear | quasilinear |
| 64 | quasilinear | quasilinear | quasilinear | quasilinear |
| 128 | quasilinear | quasilinear | quasilinear | quasilinear |
| 256 | quasilinear | quasilinear | quasilinear | quasilinear |
| 512 | quasilinear | quasilinear | quasilinear | quasilinear |
| 1024 | quasilinear | quasilinear | quasilinear | quasilinear |

**Selected algorithm over the fastest**

| N | x86 | arm | mac |
|---:|:---|:---|:---|
| 2 | 1.053 [1.000, 1.109] | fastest | fastest |
| 4 | fastest | fastest | fastest |
| 8 | 1.030 [1.007, 1.053] | fastest | fastest |
| 16 | 1.010 [0.957, 1.066] | fastest | fastest |
| 32 | fastest | fastest | fastest |
| 64 | fastest | fastest | fastest |
| 128 | fastest | fastest | fastest |
| 256 | fastest | fastest | fastest |
| 512 | fastest | fastest | fastest |
| 1024 | fastest | fastest | fastest |

**Time of the selected algorithm, ns per product**

| N | x86 | arm | mac |
|---:|---:|---:|---:|
| 2 | 0.62 | 0.48 | 0.41 |
| 4 | 2.14 | 1.51 | 1.29 |
| 8 | 8.44 | 4.81 | 4.59 |
| 16 | 21.95 | 21.19 | 15.18 |
| 32 | 68.40 | 76.13 | 55.83 |
| 64 | 185.86 | 193.58 | 146.05 |
| 128 | 510.05 | 476.81 | 368.26 |
| 256 | 1525.65 | 1117.89 | 858.21 |
| 512 | 3454.89 | 2843.94 | 1996.19 |
| 1024 | 7667.99 | 6433.70 | 4593.43 |

### Single mode

**Fastest algorithm**

| N | x86 | arm | mac | Selected |
|---:|:---|:---|:---|:---|
| 2 | direct | tie (Cariow-Cariowa, quasilinear) | Cariow-Cariowa | direct / Cariow-Cariowa |
| 4 | direct | direct | quasilinear | direct / quasilinear |
| 8 | direct | tie (direct, quasilinear) | quasilinear | direct / quasilinear |
| 16 | direct | direct | quasilinear | direct / quasilinear |
| 32 | quasilinear | quasilinear | quasilinear | quasilinear |
| 64 | quasilinear | quasilinear | quasilinear | quasilinear |
| 128 | quasilinear | quasilinear | quasilinear | quasilinear |
| 256 | quasilinear | quasilinear | quasilinear | quasilinear |
| 512 | quasilinear | quasilinear | quasilinear | quasilinear |
| 1024 | quasilinear | quasilinear | quasilinear | quasilinear |

**Selected algorithm over the fastest**

| N | x86 | arm | mac |
|---:|:---|:---|:---|
| 2 | fastest | 1.011 [1.004, 1.017] | fastest |
| 4 | fastest | fastest | fastest |
| 8 | fastest | fastest | fastest |
| 16 | fastest | fastest | fastest |
| 32 | fastest | fastest | fastest |
| 64 | fastest | fastest | fastest |
| 128 | fastest | fastest | fastest |
| 256 | fastest | fastest | fastest |
| 512 | fastest | fastest | fastest |
| 1024 | fastest | fastest | fastest |

**Time of the selected algorithm, ns per product**

| N | x86 | arm | mac |
|---:|---:|---:|---:|
| 2 | 10.36 | 4.68 | 4.39 |
| 4 | 12.49 | 5.26 | 5.12 |
| 8 | 23.46 | 11.74 | 8.29 |
| 16 | 44.04 | 34.89 | 25.61 |
| 32 | 170.69 | 85.53 | 67.60 |
| 64 | 344.90 | 195.46 | 163.25 |
| 128 | 585.97 | 448.80 | 370.97 |
| 256 | 1536.35 | 1113.06 | 865.06 |
| 512 | 3547.62 | 2852.07 | 1986.40 |
| 1024 | 7687.07 | 6432.90 | 4588.02 |

## The SIMD kernels

The tables of this section come from the SIMD protocol. Each cell divides the
time of the scalar code on a machine by the time of the widest kernels that its
processor runs, as the geometric mean of the ratios within each block with its
95% interval, so a value above 1 means that the kernels were the faster. A
machine whose build has no kernels has no column.

### Single quasilinear products over R

| N | x86, 8 lanes | arm, 2 lanes | mac, 2 lanes |
|---:|:---|:---|:---|
| 16 | 1.02 [1.00, 1.04] | 1.00 [1.00, 1.00] | 1.01 [1.00, 1.03] |
| 32 | 1.74 [1.68, 1.80] | 1.33 [1.32, 1.33] | 1.28 [1.27, 1.29] |
| 64 | 2.11 [2.05, 2.19] | 1.52 [1.52, 1.52] | 1.35 [1.33, 1.37] |
| 128 | 2.95 [2.80, 3.11] | 1.58 [1.58, 1.59] | 1.46 [1.45, 1.48] |
| 256 | 3.06 [2.94, 3.20] | 1.58 [1.58, 1.59] | 1.51 [1.50, 1.52] |
| 512 | 3.10 [2.97, 3.23] | 1.59 [1.59, 1.59] | 1.51 [1.50, 1.53] |
| 1024 | 2.89 [2.71, 3.08] | 1.58 [1.58, 1.58] | 1.49 [1.48, 1.50] |
| 2048 | 3.04 [2.86, 3.22] | 1.51 [1.51, 1.51] | 1.45 [1.43, 1.46] |
| 4096 | 3.00 [2.86, 3.15] | 1.53 [1.53, 1.53] | 1.39 [1.38, 1.40] |

### Batches of quasilinear products over R

| N | x86, 8 lanes | arm, 2 lanes | mac, 2 lanes |
|---:|:---|:---|:---|
| 16 | 4.74 [4.42, 5.08] | 1.65 [1.64, 1.65] | 1.69 [1.67, 1.71] |
| 32 | 5.08 [4.90, 5.28] | 1.49 [1.49, 1.49] | 1.49 [1.47, 1.52] |
| 64 | 4.24 [3.99, 4.51] | 1.59 [1.59, 1.59] | 1.51 [1.50, 1.52] |
| 128 | 3.90 [3.73, 4.08] | 1.56 [1.56, 1.56] | 1.46 [1.45, 1.47] |
| 256 | 3.14 [3.02, 3.27] | 1.58 [1.58, 1.59] | 1.49 [1.48, 1.51] |
| 512 | 3.01 [2.83, 3.20] | 1.59 [1.59, 1.59] | 1.51 [1.49, 1.52] |
| 1024 | 3.03 [2.88, 3.18] | 1.58 [1.58, 1.58] | 1.49 [1.48, 1.50] |
| 2048 | 3.03 [2.88, 3.19] | 1.51 [1.50, 1.51] | 1.45 [1.43, 1.46] |
| 4096 | 3.16 [3.00, 3.33] | 1.52 [1.52, 1.52] | 1.39 [1.37, 1.41] |

### Batches of direct products over R

| N | x86, 8 lanes | arm, 2 lanes | mac, 2 lanes |
|---:|:---|:---|:---|
| 16 | 2.43 [2.29, 2.57] | 1.44 [1.44, 1.44] | 1.54 [1.53, 1.56] |
| 32 | 3.12 [2.95, 3.30] | 1.63 [1.63, 1.63] | 1.65 [1.64, 1.66] |
| 64 | 3.35 [3.14, 3.59] | 1.70 [1.70, 1.70] | 1.70 [1.68, 1.71] |
| 128 | 3.59 [3.40, 3.79] | 1.73 [1.73, 1.73] | 1.75 [1.74, 1.76] |
| 256 | 3.47 [3.34, 3.61] | 1.74 [1.73, 1.74] | 1.77 [1.75, 1.78] |
| 512 | 3.50 [3.27, 3.74] | 1.75 [1.74, 1.76] | 1.79 [1.78, 1.79] |
| 1024 | 3.74 [3.55, 3.94] | 1.75 [1.75, 1.75] | 1.78 [1.76, 1.80] |

### Batches of Cariow-Cariowa products over R

| N | x86, 8 lanes | arm, 2 lanes | mac, 2 lanes |
|---:|:---|:---|:---|
| 16 | 5.24 [4.97, 5.52] | 1.70 [1.70, 1.70] | 1.76 [1.74, 1.78] |
| 32 | 5.52 [5.25, 5.79] | 2.27 [2.26, 2.28] | 1.79 [1.77, 1.81] |
| 64 | 5.80 [5.55, 6.06] | 1.69 [1.68, 1.69] | 1.47 [1.45, 1.48] |
| 128 | 4.95 [4.74, 5.16] | 1.58 [1.57, 1.58] | 1.58 [1.56, 1.60] |
| 256 | 3.01 [2.91, 3.11] | 1.54 [1.50, 1.58] | 1.65 [1.64, 1.67] |
| 512 | 1.66 [1.57, 1.76] | 1.82 [1.81, 1.82] | 1.73 [1.71, 1.75] |
| 1024 | 1.03 [0.99, 1.07] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.01] |

### Batches with the automatic algorithm over R

| N | x86, 8 lanes | arm, 2 lanes | mac, 2 lanes |
|---:|:---|:---|:---|
| 16 | 5.13 [4.80, 5.48] | 1.70 [1.70, 1.70] | 1.66 [1.64, 1.68] |
| 32 | 4.93 [4.68, 5.20] | 1.49 [1.49, 1.49] | 1.46 [1.44, 1.48] |
| 64 | 4.22 [3.95, 4.51] | 1.59 [1.59, 1.59] | 1.50 [1.48, 1.52] |
| 128 | 3.89 [3.73, 4.06] | 1.56 [1.56, 1.56] | 1.47 [1.46, 1.49] |
| 256 | 3.10 [2.95, 3.24] | 1.58 [1.58, 1.59] | 1.49 [1.48, 1.50] |
| 512 | 3.05 [2.89, 3.22] | 1.59 [1.59, 1.59] | 1.49 [1.48, 1.50] |
| 1024 | 2.84 [2.70, 2.99] | 1.58 [1.58, 1.58] | 1.49 [1.48, 1.50] |
| 2048 | 3.06 [2.92, 3.21] | 1.51 [1.50, 1.51] | 1.44 [1.43, 1.46] |
| 4096 | 3.17 [3.03, 3.32] | 1.52 [1.52, 1.52] | 1.39 [1.38, 1.40] |

### Single quasilinear products over C

| N | x86, 8 lanes | arm, 2 lanes | mac, 2 lanes |
|---:|:---|:---|:---|
| 16 | 1.84 [1.73, 1.95] | 1.29 [1.29, 1.29] | 1.21 [1.20, 1.23] |
| 32 | 2.44 [2.29, 2.61] | 1.51 [1.51, 1.52] | 1.29 [1.28, 1.31] |
| 64 | 3.04 [2.87, 3.23] | 1.53 [1.52, 1.53] | 1.35 [1.33, 1.37] |
| 128 | 3.17 [3.02, 3.34] | 1.59 [1.59, 1.59] | 1.33 [1.32, 1.34] |
| 256 | 3.10 [2.98, 3.23] | 1.59 [1.59, 1.59] | 1.34 [1.33, 1.35] |
| 512 | 2.95 [2.79, 3.12] | 1.58 [1.58, 1.58] | 1.32 [1.31, 1.34] |
| 1024 | 3.15 [3.02, 3.28] | 1.53 [1.53, 1.54] | 1.34 [1.33, 1.35] |
| 2048 | 3.29 [3.14, 3.45] | 1.54 [1.54, 1.54] | 1.32 [1.31, 1.34] |
| 4096 | 2.96 [2.82, 3.10] | 1.64 [1.64, 1.64] | 1.38 [1.37, 1.39] |

### Batches of quasilinear products over C

| N | x86, 8 lanes | arm, 2 lanes | mac, 2 lanes |
|---:|:---|:---|:---|
| 16 | 5.28 [5.03, 5.55] | 1.69 [1.67, 1.71] | 1.52 [1.51, 1.54] |
| 32 | 4.85 [4.64, 5.08] | 1.79 [1.79, 1.80] | 1.46 [1.45, 1.48] |
| 64 | 4.09 [3.91, 4.28] | 1.66 [1.66, 1.67] | 1.40 [1.39, 1.41] |
| 128 | 3.23 [3.06, 3.41] | 1.60 [1.59, 1.60] | 1.32 [1.31, 1.33] |
| 256 | 3.09 [2.94, 3.24] | 1.59 [1.59, 1.59] | 1.34 [1.33, 1.35] |
| 512 | 3.01 [2.85, 3.18] | 1.58 [1.58, 1.58] | 1.32 [1.30, 1.33] |
| 1024 | 3.19 [3.04, 3.35] | 1.53 [1.53, 1.53] | 1.34 [1.33, 1.35] |
| 2048 | 3.42 [3.31, 3.53] | 1.54 [1.54, 1.54] | 1.34 [1.33, 1.36] |
| 4096 | 2.90 [2.74, 3.06] | 1.64 [1.64, 1.64] | 1.37 [1.36, 1.38] |

## Agreement of the results

Each machine reports a digest of its scalar results, and its own run already
checked that every lane count returns those bits.

| Machine | Results digest |
|:---|:---|
| x86 | `174dd9ded959fcc3c51ab26637677ed52048f80c4384c80422b9c1d0ef5a45b3` |
| arm | `174dd9ded959fcc3c51ab26637677ed52048f80c4384c80422b9c1d0ef5a45b3` |
| mac | `e7a5cf0e7c3d69e5ccdefbcc1817aab2fd405575b9bb044ac2785e3923aa88f5` |

The machines ran the same dimensions and corpus and report different digests, so
their products differ in at least one bit.

## Input files

| Machine | File | SHA-256 |
|:---|:---|:---|
| x86 | real.json | `df5b2675f81d8c5b7a330fb97f1c14f21f366467d261c7fa51cf81bf65dfd5c5` |
| x86 | simd.json | `10a2e3f8fe5459b083ec00913e84d64a644dade42577a84502c705f671bf90a2` |
| arm | results-20261219-211849-arm-gcc-default.json | `a988d75d676ede48cc7e4938020310005005dc67316d681a2639c73cc1dda9a9` |
| arm | simd.json | `c71b274cf97ffc1568f57df1d9c748b59c9286feb5fb918e8a93119aef63d2d8` |
| mac | results-20261219-145402-mac-default.json | `3fe618d98fc2e41192daabc45f2b593a171d61ae3732f678c0d375be0d2c7044` |
| mac | simd.json | `62e488054d70911ddb724c5ee7e27e334951d2035f598d60d8a5fefd61c132b4` |
