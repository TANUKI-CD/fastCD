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
| Compiler | gcc 13.3.0 |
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
| 16 | 41.44 | 1.00 [1.00, 1.00] |
| 32 | 112.94 | 1.33 [1.32, 1.33] |
| 64 | 290.46 | 1.52 [1.52, 1.52] |
| 128 | 690.89 | 1.58 [1.58, 1.59] |
| 256 | 1628.27 | 1.58 [1.58, 1.59] |
| 512 | 3764.37 | 1.59 [1.59, 1.59] |
| 1024 | 8665.58 | 1.58 [1.58, 1.58] |
| 2048 | 19987.18 | 1.51 [1.51, 1.51] |
| 4096 | 45765.22 | 1.53 [1.53, 1.53] |

## Batches of quasilinear products over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 38.43 | 1.65 [1.64, 1.65] |
| 32 | 107.55 | 1.49 [1.49, 1.49] |
| 64 | 285.86 | 1.59 [1.59, 1.59] |
| 128 | 685.65 | 1.56 [1.56, 1.56] |
| 256 | 1622.72 | 1.58 [1.58, 1.59] |
| 512 | 3756.21 | 1.59 [1.59, 1.59] |
| 1024 | 8659.00 | 1.58 [1.58, 1.58] |
| 2048 | 19968.62 | 1.51 [1.50, 1.51] |
| 4096 | 45630.04 | 1.52 [1.52, 1.52] |

## Batches of direct products over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 33.53 | 1.44 [1.44, 1.44] |
| 32 | 145.56 | 1.63 [1.63, 1.63] |
| 64 | 590.20 | 1.70 [1.70, 1.70] |
| 128 | 2393.11 | 1.73 [1.73, 1.73] |
| 256 | 9648.47 | 1.74 [1.73, 1.74] |
| 512 | 38854.71 | 1.75 [1.74, 1.76] |
| 1024 | 155345.90 | 1.75 [1.75, 1.75] |

## Batches of Cariow-Cariowa products over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 35.39 | 1.70 [1.70, 1.70] |
| 32 | 178.67 | 2.27 [2.26, 2.28] |
| 64 | 581.32 | 1.69 [1.68, 1.69] |
| 128 | 6220.74 | 1.58 [1.57, 1.58] |
| 256 | 23453.83 | 1.54 [1.50, 1.58] |
| 512 | 92969.59 | 1.82 [1.81, 1.82] |
| 1024 | 373908.41 | 1.00 [1.00, 1.00] |

## Batches with the automatic algorithm over R

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 35.41 | 1.70 [1.70, 1.70] |
| 32 | 107.62 | 1.49 [1.49, 1.49] |
| 64 | 285.94 | 1.59 [1.59, 1.59] |
| 128 | 685.87 | 1.56 [1.56, 1.56] |
| 256 | 1621.97 | 1.58 [1.58, 1.59] |
| 512 | 3755.39 | 1.59 [1.59, 1.59] |
| 1024 | 8669.07 | 1.58 [1.58, 1.58] |
| 2048 | 19961.26 | 1.51 [1.50, 1.51] |
| 4096 | 45599.74 | 1.52 [1.52, 1.52] |

## Single quasilinear products over C

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 122.66 | 1.29 [1.29, 1.29] |
| 32 | 313.06 | 1.51 [1.51, 1.52] |
| 64 | 717.51 | 1.53 [1.52, 1.53] |
| 128 | 1724.26 | 1.59 [1.59, 1.59] |
| 256 | 3925.78 | 1.59 [1.59, 1.59] |
| 512 | 8859.23 | 1.58 [1.58, 1.58] |
| 1024 | 20051.92 | 1.53 [1.53, 1.54] |
| 2048 | 46898.56 | 1.54 [1.54, 1.54] |
| 4096 | 111927.40 | 1.64 [1.64, 1.64] |

## Batches of quasilinear products over C

| N | Scalar, ns | 2 lanes |
|---:|---:|:---|
| 16 | 114.49 | 1.69 [1.67, 1.71] |
| 32 | 309.78 | 1.79 [1.79, 1.80] |
| 64 | 711.89 | 1.66 [1.66, 1.67] |
| 128 | 1721.52 | 1.60 [1.59, 1.60] |
| 256 | 3922.67 | 1.59 [1.59, 1.59] |
| 512 | 8864.74 | 1.58 [1.58, 1.58] |
| 1024 | 20048.38 | 1.53 [1.53, 1.53] |
| 2048 | 46872.11 | 1.54 [1.54, 1.54] |
| 4096 | 111907.22 | 1.64 [1.64, 1.64] |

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
