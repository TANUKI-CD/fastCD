# fastCD multiplication benchmark

Host: Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz (x86_64); gcc 16.2.1 20260810; 24 blocks of 10000 pairs per dimension; each cell is the mean over blocks of ns per product with a two-sided 95% Student-t interval.

Batch mode times one validated batch call per corpus pass (two products per SIMD instruction where the build supports it); single mode times one validated single-product call per pair.  Python object overhead is excluded. Verification uses an independent float64 oracle, not an exact product. Fastest names the lowest verified mean, or a tie when the paired-ratio interval of the two lowest means contains one; default is the library's automatic selection for that mode.

Seed: 20260906; CPU: 2; status: ok. Commit: b6afd125d934356f05a7137e3935c4ff262a15e4 (clean tree). Build options, source and executable hashes, corpus hashes, and raw observations are in the accompanying JSON.

## Batch products (ns per product)

| N | direct | cariow_cariowa | quasilinear | fastest mean | default |
| ---: | --- | --- | --- | --- | --- |
| 2 | 1.37 [1.36, 1.39] | 1.65 [1.54, 1.76] | 1.04 [1.03, 1.06] | quasilinear | quasilinear |
| 4 | 4.11 [3.84, 4.38] | 4.75 [4.67, 4.83] | 3.79 [3.72, 3.87] | quasilinear | quasilinear |
| 8 | 12.85 [12.61, 13.09] | 14.68 [14.35, 15.02] | 18.72 [18.20, 19.23] | direct | direct |
| 16 | 60.93 [55.50, 66.35] | 51.84 [50.63, 53.05] | 56.01 [54.24, 57.78] | cariow_cariowa | cariow_cariowa |
| 32 | 273.73 [259.62, 287.84] | 239.20 [235.07, 243.33] | 191.31 [188.66, 193.96] | quasilinear | quasilinear |
| 64 | 1189.59 [1132.77, 1246.42] | 1044.73 [1017.11, 1072.35] | 499.58 [464.24, 534.91] | quasilinear | quasilinear |
| 128 | 4870.01 [4610.19, 5129.83] | 5361.43 [5149.64, 5573.22] | 1308.06 [1282.23, 1333.89] | quasilinear | quasilinear |
| 256 | 18829.24 [18466.76, 19191.72] | 19173.10 [18593.90, 19752.30] | 3138.12 [3059.23, 3217.01] | quasilinear | quasilinear |
| 512 | 75141.73 [73779.13, 76504.33] | 72946.80 [70947.02, 74946.59] | 7163.04 [7071.23, 7254.85] | quasilinear | quasilinear |
| 1024 | 286431.49 [283705.85, 289157.14] | 433630.64 [429694.07, 437567.22] | 16799.59 [16539.42, 17059.76] | quasilinear | quasilinear |

## Single products (ns per product)

| N | direct | cariow_cariowa | quasilinear | fastest mean | default |
| ---: | --- | --- | --- | --- | --- |
| 2 | 15.99 [15.80, 16.18] | 17.14 [16.93, 17.35] | 15.56 [15.45, 15.67] | quasilinear | quasilinear |
| 4 | 18.02 [17.75, 18.28] | 20.80 [20.13, 21.46] | 18.12 [17.86, 18.38] | tie (direct, quasilinear) | direct |
| 8 | 28.84 [28.19, 29.49] | 39.26 [38.30, 40.21] | 38.95 [36.24, 41.67] | direct | direct |
| 16 | 79.91 [78.17, 81.65] | 115.77 [109.85, 121.69] | 110.78 [108.95, 112.60] | direct | direct |
| 32 | 306.20 [301.84, 310.55] | 453.38 [445.21, 461.55] | 233.16 [229.06, 237.27] | quasilinear | quasilinear |
| 64 | 1199.18 [1174.44, 1223.91] | 1955.94 [1882.30, 2029.58] | 557.36 [541.43, 573.28] | quasilinear | quasilinear |
| 128 | 4650.07 [4578.90, 4721.24] | 8173.50 [7939.63, 8407.37] | 1358.54 [1330.52, 1386.56] | quasilinear | quasilinear |
| 256 | 18121.28 [17846.42, 18396.15] | 30317.37 [29605.98, 31028.76] | 3327.68 [3274.35, 3381.00] | quasilinear | quasilinear |
| 512 | 72126.12 [71216.51, 73035.73] | 111710.99 [110521.13, 112900.86] | 7579.08 [7509.46, 7648.71] | quasilinear | quasilinear |
| 1024 | 285695.07 [282529.93, 288860.22] | 429961.43 [426468.92, 433453.95] | 16701.10 [16437.68, 16964.52] | quasilinear | quasilinear |

## Paired ratios against quasilinear, batch mode

Geometric mean of per-block ratios (competitor / quasilinear) with 95% interval; values above 1 mean quasilinear was faster.

| N | direct / quasilinear | cariow_cariowa / quasilinear |
| ---: | --- | --- |
| 2 | 1.315 [1.291, 1.339] (0/24 blocks faster) | 1.565 [1.486, 1.649] (0/24 blocks faster) |
| 4 | 1.075 [1.021, 1.132] (4/24 blocks faster) | 1.254 [1.224, 1.284] (0/24 blocks faster) |
| 8 | 0.687 [0.672, 0.703] (24/24 blocks faster) | 0.785 [0.767, 0.804] (24/24 blocks faster) |
| 16 | 1.074 [1.019, 1.132] (3/24 blocks faster) | 0.927 [0.898, 0.956] (20/24 blocks faster) |
| 32 | 1.424 [1.372, 1.477] (0/24 blocks faster) | 1.250 [1.229, 1.271] (0/24 blocks faster) |
| 64 | 2.393 [2.255, 2.540] (0/24 blocks faster) | 2.109 [1.993, 2.232] (0/24 blocks faster) |
| 128 | 3.705 [3.576, 3.838] (0/24 blocks faster) | 4.087 [3.931, 4.248] (0/24 blocks faster) |
| 256 | 6.004 [5.852, 6.160] (0/24 blocks faster) | 6.105 [5.909, 6.307] (0/24 blocks faster) |
| 512 | 10.486 [10.258, 10.718] (0/24 blocks faster) | 10.169 [9.925, 10.419] (0/24 blocks faster) |
| 1024 | 17.057 [16.804, 17.313] (0/24 blocks faster) | 25.823 [25.406, 26.246] (0/24 blocks faster) |

## Paired ratios against quasilinear, single mode

Geometric mean of per-block ratios (competitor / quasilinear) with 95% interval; values above 1 mean quasilinear was faster.

| N | direct / quasilinear | cariow_cariowa / quasilinear |
| ---: | --- | --- |
| 2 | 1.027 [1.015, 1.039] (2/24 blocks faster) | 1.101 [1.087, 1.116] (0/24 blocks faster) |
| 4 | 0.994 [0.980, 1.009] (16/24 blocks faster) | 1.145 [1.112, 1.180] (0/24 blocks faster) |
| 8 | 0.746 [0.708, 0.787] (24/24 blocks faster) | 1.016 [0.956, 1.079] (6/24 blocks faster) |
| 16 | 0.721 [0.709, 0.733] (24/24 blocks faster) | 1.040 [1.004, 1.077] (7/24 blocks faster) |
| 32 | 1.314 [1.289, 1.339] (0/24 blocks faster) | 1.944 [1.895, 1.995] (0/24 blocks faster) |
| 64 | 2.154 [2.096, 2.213] (0/24 blocks faster) | 3.505 [3.410, 3.603] (0/24 blocks faster) |
| 128 | 3.424 [3.353, 3.497] (0/24 blocks faster) | 6.011 [5.907, 6.117] (0/24 blocks faster) |
| 256 | 5.446 [5.331, 5.564] (0/24 blocks faster) | 9.104 [8.879, 9.334] (0/24 blocks faster) |
| 512 | 9.515 [9.363, 9.669] (0/24 blocks faster) | 14.738 [14.518, 14.962] (0/24 blocks faster) |
| 1024 | 17.112 [16.751, 17.481] (0/24 blocks faster) | 25.757 [25.268, 26.256] (0/24 blocks faster) |

## Single-product time relative to batched time

Geometric mean of per-block ratios (single / batch) for each algorithm; values above 1 mean batching was faster.

| N | direct | cariow_cariowa | quasilinear |
| ---: | --- | --- | --- |
| 2 | 11.655 [11.535, 11.776] | 10.497 [9.950, 11.074] | 14.918 [14.728, 15.112] |
| 4 | 4.421 [4.213, 4.640] | 4.369 [4.240, 4.501] | 4.781 [4.696, 4.868] |
| 8 | 2.244 [2.191, 2.298] | 2.673 [2.592, 2.756] | 2.066 [1.952, 2.187] |
| 16 | 1.330 [1.255, 1.409] | 2.224 [2.144, 2.307] | 1.981 [1.937, 2.027] |
| 32 | 1.124 [1.086, 1.163] | 1.895 [1.850, 1.942] | 1.218 [1.197, 1.241] |
| 64 | 1.012 [0.968, 1.059] | 1.870 [1.820, 1.921] | 1.125 [1.080, 1.172] |
| 128 | 0.960 [0.924, 0.997] | 1.528 [1.470, 1.588] | 1.039 [1.021, 1.056] |
| 256 | 0.963 [0.939, 0.987] | 1.583 [1.528, 1.639] | 1.061 [1.030, 1.094] |
| 512 | 0.960 [0.936, 0.985] | 1.534 [1.500, 1.568] | 1.058 [1.041, 1.076] |
| 1024 | 0.997 [0.983, 1.012] | 0.992 [0.981, 1.002] | 0.994 [0.977, 1.012] |

## Verification against the defining recursion

Maximum norm-scaled coordinate error |actual - oracle| / (||x|| ||y||) over the verified pairs, and mismatches against the tolerance 128 eps N, for each mode.

| N | direct | cariow_cariowa | quasilinear |
| ---: | --- | --- | --- |
| 2 | batch: 0.00e+00 (0/10000); single: 0.00e+00 (0/10000) | batch: 4.09e-16 (0/10000); single: 4.09e-16 (0/10000) | batch: 0.00e+00 (0/10000); single: 0.00e+00 (0/10000) |
| 4 | batch: 2.51e-16 (0/10000); single: 2.51e-16 (0/10000) | batch: 4.24e-16 (0/10000); single: 4.24e-16 (0/10000) | batch: 3.08e-16 (0/10000); single: 3.08e-16 (0/10000) |
| 8 | batch: 3.47e-16 (0/10000); single: 3.47e-16 (0/10000) | batch: 4.13e-16 (0/10000); single: 4.13e-16 (0/10000) | batch: 4.48e-16 (0/10000); single: 4.48e-16 (0/10000) |
| 16 | batch: 4.08e-16 (0/10000); single: 4.08e-16 (0/10000) | batch: 3.88e-16 (0/10000); single: 3.88e-16 (0/10000) | batch: 5.48e-16 (0/10000); single: 5.48e-16 (0/10000) |
| 32 | batch: 2.21e-16 (0/10000); single: 2.21e-16 (0/10000) | batch: 3.63e-16 (0/10000); single: 3.63e-16 (0/10000) | batch: 3.63e-16 (0/10000); single: 3.63e-16 (0/10000) |
| 64 | batch: 1.81e-16 (0/10000); single: 1.81e-16 (0/10000) | batch: 4.35e-16 (0/10000); single: 4.35e-16 (0/10000) | batch: 2.29e-16 (0/10000); single: 2.29e-16 (0/10000) |
| 128 | batch: 1.45e-16 (0/10000); single: 1.45e-16 (0/10000) | batch: 2.12e-16 (0/10000); single: 2.12e-16 (0/10000) | batch: 1.69e-16 (0/10000); single: 1.69e-16 (0/10000) |
| 256 | batch: 9.90e-17 (0/10000); single: 9.90e-17 (0/10000) | batch: 1.80e-16 (0/10000); single: 1.80e-16 (0/10000) | batch: 1.38e-16 (0/10000); single: 1.38e-16 (0/10000) |
| 512 | batch: 8.20e-17 (0/10000); single: 8.20e-17 (0/10000) | batch: 1.24e-16 (0/10000); single: 1.24e-16 (0/10000) | batch: 1.12e-16 (0/10000); single: 1.12e-16 (0/10000) |
| 1024 | batch: 6.15e-17 (0/10000); single: 6.15e-17 (0/10000) | batch: 9.61e-17 (0/10000); single: 9.61e-17 (0/10000) | batch: 7.84e-17 (0/10000); single: 7.84e-17 (0/10000) |
