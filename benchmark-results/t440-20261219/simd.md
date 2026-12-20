# SIMD kernels of multiplication

fastCD has SIMD kernels of real and complex multiplication that carry several
independent computations in the lanes of each instruction, 2 with SSE2 or
AArch64 SIMD, 4 with AVX2, and 8 with AVX-512, and every lane count returns the
bits of the scalar code. This report measures what the kernels gain on the
machine specified in this report, timing each operation that they serve with the
scalar code and with every lane count that the processor runs, and it records a
digest of the results that other machines can be compared with.

## The run

| | |
|:---|:---|
| Processor | Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz (x86_64), logical CPU 2 |
| Compiler | gcc 16.2.1 20260810 |
| Kernels selected | avx512, 8 lanes |
| Lane counts timed | 1 (scalar), 2, 4, 8 |
| Source | commit `8a80c7421777` |
| Corpus | 256 real elements per dimension, which are also 128 complex ones |
| Blocks | 24 per dimension |

## Reading the tables

Each section below is one *operation*, a kind of call that the kernels serve: a
single product or a batch, over R or over C, with one algorithm. A single
product runs its own arithmetic in the lanes, while a batch puts one product in
each lane.

A block takes one observation of every operation at every lane count, at its own
stack offset. The scalar time is the mean over the blocks in ns per product.
Each speedup divides the scalar time by the time of a lane count within each
block and gives the geometric mean with its 95% Student-t interval, so a value
above 1 means that the kernels were the faster. At a dimension below the
smallest that a kernel serves, every lane count runs the scalar code and the
speedup is 1.

## Single quasilinear products over R

| N | Scalar, ns | 2 lanes | 4 lanes | 8 lanes |
|---:|---:|:---|:---|:---|
| 16 | 93.98 | 1.00 [0.98, 1.01] | 1.02 [1.00, 1.05] | 1.02 [1.00, 1.04] |
| 32 | 303.06 | 1.46 [1.44, 1.48] | 1.74 [1.68, 1.80] | 1.74 [1.68, 1.80] |
| 64 | 719.73 | 1.60 [1.59, 1.61] | 2.15 [2.09, 2.20] | 2.11 [2.05, 2.19] |
| 128 | 1710.11 | 1.58 [1.56, 1.60] | 2.31 [2.24, 2.37] | 2.95 [2.80, 3.11] |
| 256 | 3948.82 | 1.54 [1.53, 1.56] | 2.41 [2.36, 2.46] | 3.06 [2.94, 3.20] |
| 512 | 8902.29 | 1.53 [1.51, 1.55] | 2.27 [2.22, 2.32] | 3.10 [2.97, 3.23] |
| 1024 | 20465.18 | 1.50 [1.48, 1.53] | 2.10 [2.03, 2.18] | 2.89 [2.71, 3.08] |
| 2048 | 48196.83 | 1.46 [1.44, 1.48] | 2.03 [1.96, 2.09] | 3.04 [2.86, 3.22] |
| 4096 | 117810.10 | 1.54 [1.51, 1.57] | 2.15 [2.07, 2.23] | 3.00 [2.86, 3.15] |

## Batches of quasilinear products over R

| N | Scalar, ns | 2 lanes | 4 lanes | 8 lanes |
|---:|---:|:---|:---|:---|
| 16 | 84.00 | 1.70 [1.67, 1.73] | 3.20 [3.10, 3.30] | 4.74 [4.42, 5.08] |
| 32 | 285.39 | 1.90 [1.85, 1.94] | 3.21 [3.08, 3.35] | 5.08 [4.90, 5.28] |
| 64 | 697.55 | 1.72 [1.70, 1.74] | 3.06 [2.97, 3.15] | 4.24 [3.99, 4.51] |
| 128 | 1691.32 | 1.63 [1.61, 1.65] | 2.84 [2.77, 2.92] | 3.90 [3.73, 4.08] |
| 256 | 3944.18 | 1.57 [1.55, 1.58] | 2.45 [2.39, 2.50] | 3.14 [3.02, 3.27] |
| 512 | 8705.69 | 1.50 [1.48, 1.53] | 2.24 [2.19, 2.29] | 3.01 [2.83, 3.20] |
| 1024 | 20564.55 | 1.49 [1.46, 1.53] | 2.14 [2.07, 2.21] | 3.03 [2.88, 3.18] |
| 2048 | 48671.38 | 1.45 [1.42, 1.47] | 2.04 [1.98, 2.11] | 3.03 [2.88, 3.19] |
| 4096 | 117141.07 | 1.54 [1.51, 1.57] | 2.15 [2.09, 2.22] | 3.16 [3.00, 3.33] |

## Batches of direct products over R

| N | Scalar, ns | 2 lanes | 4 lanes | 8 lanes |
|---:|---:|:---|:---|:---|
| 16 | 56.80 | 1.00 [0.98, 1.02] | 1.44 [1.39, 1.49] | 2.43 [2.29, 2.57] |
| 32 | 261.49 | 1.00 [0.99, 1.01] | 1.66 [1.60, 1.72] | 3.12 [2.95, 3.30] |
| 64 | 1067.96 | 0.97 [0.95, 0.98] | 1.78 [1.73, 1.83] | 3.35 [3.14, 3.59] |
| 128 | 4391.33 | 0.97 [0.96, 0.99] | 1.80 [1.70, 1.90] | 3.59 [3.40, 3.79] |
| 256 | 17848.86 | 0.96 [0.94, 0.98] | 1.80 [1.75, 1.85] | 3.47 [3.34, 3.61] |
| 512 | 70834.17 | 0.98 [0.96, 0.99] | 1.83 [1.76, 1.90] | 3.50 [3.27, 3.74] |
| 1024 | 280930.84 | 0.98 [0.96, 1.00] | 1.84 [1.76, 1.92] | 3.74 [3.55, 3.94] |

## Batches of Cariow-Cariowa products over R

| N | Scalar, ns | 2 lanes | 4 lanes | 8 lanes |
|---:|---:|:---|:---|:---|
| 16 | 92.27 | 1.84 [1.81, 1.87] | 3.34 [3.26, 3.41] | 5.24 [4.97, 5.52] |
| 32 | 410.02 | 1.75 [1.71, 1.79] | 3.25 [3.17, 3.33] | 5.52 [5.25, 5.79] |
| 64 | 1882.82 | 1.91 [1.88, 1.94] | 3.57 [3.45, 3.70] | 5.80 [5.55, 6.06] |
| 128 | 8143.77 | 1.58 [1.54, 1.62] | 3.01 [2.91, 3.11] | 4.95 [4.74, 5.16] |
| 256 | 30288.94 | 1.62 [1.57, 1.66] | 3.07 [2.99, 3.16] | 3.01 [2.91, 3.11] |
| 512 | 117712.18 | 1.62 [1.54, 1.71] | 1.65 [1.56, 1.74] | 1.66 [1.57, 1.76] |
| 1024 | 446942.86 | 1.03 [0.99, 1.06] | 1.02 [0.98, 1.06] | 1.03 [0.99, 1.07] |

## Batches with the automatic algorithm over R

| N | Scalar, ns | 2 lanes | 4 lanes | 8 lanes |
|---:|---:|:---|:---|:---|
| 16 | 92.54 | 1.85 [1.80, 1.91] | 3.28 [3.14, 3.42] | 5.13 [4.80, 5.48] |
| 32 | 282.22 | 1.92 [1.90, 1.94] | 3.24 [3.14, 3.35] | 4.93 [4.68, 5.20] |
| 64 | 694.27 | 1.71 [1.69, 1.73] | 2.97 [2.88, 3.07] | 4.22 [3.95, 4.51] |
| 128 | 1676.28 | 1.62 [1.60, 1.63] | 2.85 [2.77, 2.94] | 3.89 [3.73, 4.06] |
| 256 | 3950.96 | 1.56 [1.54, 1.57] | 2.41 [2.34, 2.48] | 3.10 [2.95, 3.24] |
| 512 | 8839.21 | 1.52 [1.51, 1.54] | 2.25 [2.18, 2.32] | 3.05 [2.89, 3.22] |
| 1024 | 20295.11 | 1.49 [1.47, 1.50] | 2.08 [2.02, 2.13] | 2.84 [2.70, 2.99] |
| 2048 | 48604.45 | 1.46 [1.44, 1.47] | 2.07 [2.03, 2.12] | 3.06 [2.92, 3.21] |
| 4096 | 116055.92 | 1.52 [1.48, 1.57] | 2.16 [2.09, 2.23] | 3.17 [3.03, 3.32] |

## Single quasilinear products over C

| N | Scalar, ns | 2 lanes | 4 lanes | 8 lanes |
|---:|---:|:---|:---|:---|
| 16 | 328.63 | 1.38 [1.37, 1.40] | 1.69 [1.64, 1.76] | 1.84 [1.73, 1.95] |
| 32 | 757.08 | 1.53 [1.51, 1.54] | 2.06 [1.98, 2.14] | 2.44 [2.29, 2.61] |
| 64 | 1711.03 | 1.53 [1.50, 1.55] | 2.30 [2.17, 2.44] | 3.04 [2.87, 3.23] |
| 128 | 4008.67 | 1.52 [1.50, 1.54] | 2.40 [2.34, 2.46] | 3.17 [3.02, 3.34] |
| 256 | 9276.27 | 1.51 [1.50, 1.53] | 2.35 [2.30, 2.40] | 3.10 [2.98, 3.23] |
| 512 | 21145.44 | 1.46 [1.44, 1.49] | 2.22 [2.12, 2.32] | 2.95 [2.79, 3.12] |
| 1024 | 50383.12 | 1.47 [1.45, 1.49] | 2.26 [2.21, 2.31] | 3.15 [3.02, 3.28] |
| 2048 | 117141.31 | 1.46 [1.44, 1.48] | 2.29 [2.22, 2.35] | 3.29 [3.14, 3.45] |
| 4096 | 267343.60 | 1.59 [1.57, 1.61] | 2.39 [2.34, 2.45] | 2.96 [2.82, 3.10] |

## Batches of quasilinear products over C

| N | Scalar, ns | 2 lanes | 4 lanes | 8 lanes |
|---:|---:|:---|:---|:---|
| 16 | 297.99 | 1.95 [1.92, 1.98] | 3.42 [3.32, 3.52] | 5.28 [5.03, 5.55] |
| 32 | 732.49 | 1.81 [1.80, 1.83] | 3.25 [3.17, 3.33] | 4.85 [4.64, 5.08] |
| 64 | 1678.01 | 1.65 [1.64, 1.67] | 2.82 [2.74, 2.91] | 4.09 [3.91, 4.28] |
| 128 | 3970.56 | 1.52 [1.51, 1.53] | 2.45 [2.38, 2.52] | 3.23 [3.06, 3.41] |
| 256 | 9167.58 | 1.53 [1.51, 1.54] | 2.36 [2.29, 2.42] | 3.09 [2.94, 3.24] |
| 512 | 21036.36 | 1.47 [1.45, 1.48] | 2.28 [2.21, 2.34] | 3.01 [2.85, 3.18] |
| 1024 | 50000.65 | 1.48 [1.46, 1.50] | 2.32 [2.26, 2.39] | 3.19 [3.04, 3.35] |
| 2048 | 117496.22 | 1.46 [1.42, 1.51] | 2.32 [2.27, 2.38] | 3.42 [3.31, 3.53] |
| 4096 | 264657.69 | 1.56 [1.54, 1.59] | 2.34 [2.28, 2.41] | 2.90 [2.74, 3.06] |

## Results

Outside the timers, the runner compared the output of every lane count with the
output of the scalar code, for every operation at every dimension, and all of
them were identical bit for bit.

Results digest: `174dd9ded959fcc3c51ab26637677ed52048f80c4384c80422b9c1d0ef5a45b3`

The digest is a SHA-256 over the scalar results of every operation at every
dimension. It depends only on the operands and the arithmetic, so a run with the
same dimensions and corpus size on another machine reports the same digest
exactly when it computed the same products bit for bit.

## Recorded data

The JSON file beside this report holds every observation, the digest of each
operation at each dimension, the settings of the run, the hashes of the runner
and of every source file, and the build record.
