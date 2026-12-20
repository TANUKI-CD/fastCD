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
| Processor | Cortex-X925 (aarch64), logical CPU 5 |
| Compiler | Ubuntu Clang 18.1.3 (1ubuntu1) |
| Kernels selected | neon, 2 lanes |
| Lane counts timed | 1 (scalar), 2 |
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

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 34.92 | 1.00 [1.00, 1.00] |
| 32 | 111.54 | 1.36 [1.35, 1.36] |
| 64 | 267.28 | 1.40 [1.40, 1.41] |
| 128 | 645.35 | 1.51 [1.51, 1.51] |
| 256 | 1537.25 | 1.53 [1.52, 1.54] |
| 512 | 3555.51 | 1.54 [1.54, 1.55] |
| 1024 | 8210.70 | 1.54 [1.54, 1.54] |
| 2048 | 19332.29 | 1.50 [1.50, 1.50] |
| 4096 | 44603.87 | 1.52 [1.52, 1.52] |

## Batches of quasilinear products over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 32.24 | 1.56 [1.56, 1.57] |
| 32 | 105.57 | 1.58 [1.58, 1.58] |
| 64 | 263.12 | 1.58 [1.57, 1.59] |
| 128 | 641.80 | 1.57 [1.57, 1.58] |
| 256 | 1527.66 | 1.52 [1.52, 1.53] |
| 512 | 3539.54 | 1.54 [1.53, 1.54] |
| 1024 | 8198.28 | 1.54 [1.54, 1.54] |
| 2048 | 19365.63 | 1.50 [1.50, 1.50] |
| 4096 | 44457.69 | 1.52 [1.52, 1.52] |

## Batches of direct products over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 31.75 | 1.43 [1.43, 1.43] |
| 32 | 140.32 | 1.65 [1.65, 1.65] |
| 64 | 567.58 | 1.67 [1.67, 1.68] |
| 128 | 2295.43 | 1.69 [1.69, 1.69] |
| 256 | 9240.57 | 1.70 [1.70, 1.70] |
| 512 | 37057.67 | 1.70 [1.70, 1.70] |
| 1024 | 148473.49 | 1.70 [1.70, 1.71] |

## Batches of Cariow-Cariowa products over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 34.00 | 1.79 [1.77, 1.80] |
| 32 | 125.43 | 1.94 [1.93, 1.94] |
| 64 | 490.59 | 1.78 [1.78, 1.78] |
| 128 | 3878.22 | 1.62 [1.58, 1.65] |
| 256 | 14495.07 | 1.64 [1.61, 1.67] |
| 512 | 57670.18 | 1.64 [1.64, 1.64] |
| 1024 | 228982.70 | 1.00 [1.00, 1.00] |

## Batches with the automatic algorithm over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 33.85 | 1.78 [1.78, 1.78] |
| 32 | 105.60 | 1.58 [1.58, 1.58] |
| 64 | 263.21 | 1.58 [1.57, 1.60] |
| 128 | 641.95 | 1.57 [1.57, 1.58] |
| 256 | 1527.56 | 1.52 [1.52, 1.53] |
| 512 | 3540.01 | 1.54 [1.53, 1.54] |
| 1024 | 8212.77 | 1.54 [1.54, 1.54] |
| 2048 | 19372.89 | 1.50 [1.50, 1.51] |
| 4096 | 44396.88 | 1.52 [1.52, 1.52] |

## Single quasilinear products over C

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 114.66 | 1.29 [1.28, 1.29] |
| 32 | 294.15 | 1.41 [1.40, 1.42] |
| 64 | 632.82 | 1.37 [1.37, 1.37] |
| 128 | 1580.35 | 1.48 [1.48, 1.48] |
| 256 | 3658.52 | 1.50 [1.49, 1.50] |
| 512 | 8323.61 | 1.51 [1.51, 1.51] |
| 1024 | 18850.93 | 1.47 [1.47, 1.48] |
| 2048 | 44451.41 | 1.50 [1.50, 1.50] |
| 4096 | 107997.11 | 1.62 [1.61, 1.62] |

## Batches of quasilinear products over C

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 107.90 | 1.62 [1.62, 1.63] |
| 32 | 291.78 | 1.71 [1.70, 1.72] |
| 64 | 626.24 | 1.48 [1.48, 1.49] |
| 128 | 1572.75 | 1.48 [1.47, 1.48] |
| 256 | 3642.15 | 1.49 [1.49, 1.49] |
| 512 | 8304.23 | 1.50 [1.50, 1.51] |
| 1024 | 18828.10 | 1.47 [1.47, 1.47] |
| 2048 | 44492.48 | 1.50 [1.50, 1.51] |
| 4096 | 108044.90 | 1.62 [1.62, 1.62] |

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
