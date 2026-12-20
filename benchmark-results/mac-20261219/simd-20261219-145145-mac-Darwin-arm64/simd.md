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
| Processor | Apple M1 (Virtual) (arm64), not pinned |
| Compiler | Apple LLVM 21.0.0 (clang-2100.5.3.3) |
| Kernels selected | neon, 2 lanes |
| Lane counts timed | 1 (scalar), 2 |
| Source | commit `892927661163` |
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

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 25.50 | 1.01 [1.00, 1.03] |
| 32 | 86.32 | 1.28 [1.27, 1.29] |
| 64 | 221.50 | 1.35 [1.33, 1.37] |
| 128 | 540.74 | 1.46 [1.45, 1.48] |
| 256 | 1289.96 | 1.51 [1.50, 1.52] |
| 512 | 2999.54 | 1.51 [1.50, 1.53] |
| 1024 | 6811.69 | 1.49 [1.48, 1.50] |
| 2048 | 15152.61 | 1.45 [1.43, 1.46] |
| 4096 | 36418.54 | 1.39 [1.38, 1.40] |

## Batches of quasilinear products over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 25.28 | 1.69 [1.67, 1.71] |
| 32 | 84.12 | 1.49 [1.47, 1.52] |
| 64 | 219.67 | 1.51 [1.50, 1.52] |
| 128 | 537.45 | 1.46 [1.45, 1.47] |
| 256 | 1283.56 | 1.49 [1.48, 1.51] |
| 512 | 2985.31 | 1.51 [1.49, 1.52] |
| 1024 | 6811.82 | 1.49 [1.48, 1.50] |
| 2048 | 15169.07 | 1.45 [1.43, 1.46] |
| 4096 | 36366.21 | 1.39 [1.37, 1.41] |

## Batches of direct products over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 29.28 | 1.54 [1.53, 1.56] |
| 32 | 122.36 | 1.65 [1.64, 1.66] |
| 64 | 499.11 | 1.70 [1.68, 1.71] |
| 128 | 2021.29 | 1.75 [1.74, 1.76] |
| 256 | 8152.89 | 1.77 [1.75, 1.78] |
| 512 | 32619.63 | 1.79 [1.78, 1.79] |
| 1024 | 131143.39 | 1.78 [1.76, 1.80] |

## Batches of Cariow-Cariowa products over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 28.25 | 1.76 [1.74, 1.78] |
| 32 | 101.74 | 1.79 [1.77, 1.81] |
| 64 | 413.08 | 1.47 [1.45, 1.48] |
| 128 | 3065.43 | 1.58 [1.56, 1.60] |
| 256 | 11555.44 | 1.65 [1.64, 1.67] |
| 512 | 45955.24 | 1.73 [1.71, 1.75] |
| 1024 | 240164.71 | 1.00 [1.00, 1.01] |

## Batches with the automatic algorithm over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 25.03 | 1.66 [1.64, 1.68] |
| 32 | 83.56 | 1.46 [1.44, 1.48] |
| 64 | 219.26 | 1.50 [1.48, 1.52] |
| 128 | 536.35 | 1.47 [1.46, 1.49] |
| 256 | 1273.19 | 1.49 [1.48, 1.50] |
| 512 | 2968.37 | 1.49 [1.48, 1.50] |
| 1024 | 6825.86 | 1.49 [1.48, 1.50] |
| 2048 | 15124.45 | 1.44 [1.43, 1.46] |
| 4096 | 36315.23 | 1.39 [1.38, 1.40] |

## Single quasilinear products over C

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 88.74 | 1.21 [1.20, 1.23] |
| 32 | 224.02 | 1.29 [1.28, 1.31] |
| 64 | 524.76 | 1.35 [1.33, 1.37] |
| 128 | 1229.71 | 1.33 [1.32, 1.34] |
| 256 | 2843.08 | 1.34 [1.33, 1.35] |
| 512 | 6389.54 | 1.32 [1.31, 1.34] |
| 1024 | 14655.03 | 1.34 [1.33, 1.35] |
| 2048 | 34674.44 | 1.32 [1.31, 1.34] |
| 4096 | 87350.42 | 1.38 [1.37, 1.39] |

## Batches of quasilinear products over C

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 85.58 | 1.52 [1.51, 1.54] |
| 32 | 216.99 | 1.46 [1.45, 1.48] |
| 64 | 517.79 | 1.40 [1.39, 1.41] |
| 128 | 1213.66 | 1.32 [1.31, 1.33] |
| 256 | 2831.68 | 1.34 [1.33, 1.35] |
| 512 | 6353.35 | 1.32 [1.30, 1.33] |
| 1024 | 14625.04 | 1.34 [1.33, 1.35] |
| 2048 | 34940.10 | 1.34 [1.33, 1.36] |
| 4096 | 87445.15 | 1.37 [1.36, 1.38] |

## Results

Outside the timers, the runner compared the output of every lane count with the
output of the scalar code, for every operation at every dimension, and all of
them were identical bit for bit.

Results digest: `e7a5cf0e7c3d69e5ccdefbcc1817aab2fd405575b9bb044ac2785e3923aa88f5`

The digest is a SHA-256 over the scalar results of every operation at every
dimension. It depends only on the operands and the arithmetic, so a run with the
same dimensions and corpus size on another machine reports the same digest
exactly when it computed the same products bit for bit.

## Recorded data

The JSON file beside this report holds every observation, the digest of each
operation at each dimension, the settings of the run, the hashes of the runner
and of every source file, and the build record.
