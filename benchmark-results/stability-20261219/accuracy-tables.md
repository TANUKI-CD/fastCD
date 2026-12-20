The tables summarize 13,584 cases of the full profile, each an operand pair that
was multiplied in three ways: S is the quasilinear product with sequential
accumulation, B is the quasilinear product with balanced accumulation, and D is
direct multiplication. docs/stability.md defines the error measure `eta`, the
scalar error, and the families of inputs.

**Real coefficients, dense inputs.** The three computations on the pooled
Gaussian and uniform families, where "B better / tied" gives the share of cases
in which B has a smaller `E_abs` than S and the share in which the two are
equal.

| N | Cases | Median eta, S / B / D | 99th percentile of eta, S / B / D | Largest eta, S / B / D | Median scalar error, S / B / D | B better / tied |
|---:|---:|:---|:---|:---|:---|:---|
| 2 | 512 | 0.444 / 0.444 / 0.444 | 1.22 / 1.22 / 1.22 | 1.51 / 1.51 / 1.51 | 1.98e-17 / 1.98e-17 / 1.98e-17 | 0% / 100% |
| 4 | 512 | 0.642 / 0.642 / 0.708 | 1.59 / 1.59 / 1.6 | 1.81 / 1.81 / 1.93 | 2.78e-17 / 2.78e-17 / 2.78e-17 | 0% / 100% |
| 8 | 512 | 0.985 / 0.985 / 0.963 | 2.03 / 2.03 / 1.87 | 2.65 / 2.65 / 2.21 | 3.14e-17 / 3.14e-17 / 3.97e-17 | 0% / 100% |
| 16 | 512 | 1.48 / 1.46 / 1.26 | 2.95 / 2.92 / 2.1 | 3.68 / 3.69 / 2.38 | 4.11e-17 / 3.65e-17 / 4.51e-17 | 27% / 53% |
| 32 | 512 | 1.8 / 1.79 / 1.4 | 3.13 / 3.13 / 1.99 | 3.72 / 3.7 / 2.48 | 4.71e-17 / 3.8e-17 / 4.46e-17 | 54% / 16% |
| 64 | 192 | 2.07 / 2.05 / 1.5 | 2.79 / 2.79 / 1.84 | 3 / 2.9 / 1.88 | 5.41e-17 / 2.77e-17 / 4.16e-17 | 68% / 1% |
| 128 | 192 | 2.26 / 2.24 / 1.57 | 2.96 / 2.87 / 1.79 | 3.06 / 2.93 / 1.95 | 6.55e-17 / 2.95e-17 / 2.66e-17 | 71% / 1% |
| 256 | 64 | 2.47 / 2.41 / 1.62 | 2.83 / 2.78 / 1.77 | 2.9 / 2.8 / 1.8 | 5.57e-17 / 2.7e-17 / 5.27e-17 | 89% / 0% |
| 512 | 64 | 2.66 / 2.58 / 1.71 | 2.98 / 2.88 / 1.81 | 3.02 / 2.9 / 1.82 | 7.5e-17 / 1.66e-17 / 4.48e-17 | 95% / 0% |
| 1024 | 16 | 2.81 / 2.73 / 1.74 | 3.03 / 2.93 / 1.81 | 3.04 / 2.94 / 1.81 | 9.98e-17 / 2.49e-17 / 2.41e-17 | 100% / 0% |
| 2048 | 16 | 3.03 / 2.91 / 1.8 | 3.15 / 3.02 / 1.83 | 3.15 / 3.03 / 1.84 | 4.33e-16 / 4.09e-16 / 4.14e-16 | 100% / 0% |

**Real coefficients, growth with the dimension.** The median `eta` of B on dense
inputs, divided by two reference rates of growth, and the relative error of B.

| N | Median eta | eta / (sqrt(N) log2 N) | eta / N | Median relative error | Largest relative error |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.444 | 0.314 | 0.222 | 4.93e-17 | 1.67e-16 |
| 4 | 0.642 | 0.16 | 0.16 | 7.13e-17 | 2.01e-16 |
| 8 | 0.985 | 0.116 | 0.123 | 1.09e-16 | 2.94e-16 |
| 16 | 1.46 | 0.0916 | 0.0916 | 1.64e-16 | 4.57e-16 |
| 32 | 1.79 | 0.0632 | 0.0559 | 2e-16 | 4.02e-16 |
| 64 | 2.05 | 0.0426 | 0.032 | 2.27e-16 | 3.48e-16 |
| 128 | 2.24 | 0.0283 | 0.0175 | 2.51e-16 | 3.15e-16 |
| 256 | 2.41 | 0.0188 | 0.00942 | 2.66e-16 | 3.07e-16 |
| 512 | 2.58 | 0.0127 | 0.00505 | 2.89e-16 | 3.16e-16 |
| 1024 | 2.73 | 0.00854 | 0.00267 | 3.03e-16 | 3.23e-16 |
| 2048 | 2.91 | 0.00585 | 0.00142 | 3.26e-16 | 3.39e-16 |

**Real coefficients, every family at dimension 512.**

| Family | Cases | Median eta, S / B / D | Largest relative error of B | B better / tied |
|:---|---:|:---|---:|:---|
| Gaussian | 32 | 2.75 / 2.66 / 1.69 | 3.16e-16 | 97% / 0% |
| uniform | 32 | 2.58 / 2.52 / 1.71 | 3.12e-16 | 94% / 0% |
| Rademacher | 8 | 0 / 0 / 0 | 0 | 0% / 100% |
| sparse, one nonzero | 8 | 0.375 / 0.375 / 0.375 | 6.69e-17 | 0% / 100% |
| sparse, four nonzero | 8 | 0.976 / 0.976 / 0.355 | 1.4e-16 | 0% / 100% |
| sparse, N/8 nonzero | 8 | 2.25 / 2.26 / 0.9 | 2.56e-16 | 75% / 0% |
| y = x + 2^-40 noise | 8 | 3.46 / 1.92 / 1.59 | 2.33e-16 | 88% / 12% |
| y = -x + 2^-40 noise | 8 | 6.36 / 1.93 / 1.61 | 2.48e-16 | 100% / 0% |
| y = x | 8 | 3.85 / 0.623 / 0.67 | 1.59e-16 | 88% / 0% |
| scalar cancellation | 8 | 2.03 / 1.99 / 1.63 | 2.3e-16 | 88% / 0% |
| dyadic cancellation | 8 | 0 / 0 / 0 | 0 | 0% / 100% |
| long-sum cancellation | 8 | 16 / 1.08 / 2.87 | 1.2e-16 | 100% / 0% |
| alternating magnitudes | 8 | 1.7 / 1.68 / 0.422 | 2.09e-16 | 88% / 0% |
| scalar only | 8 | 0.316 / 0.316 / 0.316 | 9.58e-17 | 0% / 100% |
| imaginary only | 8 | 2.67 / 2.61 / 1.66 | 3.12e-16 | 88% / 0% |
| repeated blocks | 8 | 6.67 / 1.91 / 1.67 | 2.68e-16 | 88% / 12% |
| recursively signed blocks | 8 | 1.61 / 1.59 / 1.45 | 2.89e-16 | 88% / 12% |
| zero divisor | 8 | 0 / 0 / 0 | undefined | 0% / 100% |
| zero divisor, perturbed by 2^-20 | 8 | 2.39 / 2.39 / 0.786 | 3.14e-10 | 100% / 0% |
| zero divisor, perturbed by 2^-40 | 8 | 2.11 / 2.11 / 0.25 | 0.000267 | 0% / 100% |
| zero divisor, perturbed by 2^-52 | 8 | 1.27 / 1.27 / 2.04e-16 | 0.648 | 0% / 100% |

**Complex coefficients, dense inputs.** The three computations on the pooled
Gaussian and uniform families, where "B better / tied" gives the share of cases
in which B has a smaller `E_abs` than S and the share in which the two are
equal.

| N | Cases | Median eta, S / B / D | 99th percentile of eta, S / B / D | Largest eta, S / B / D | Median scalar error, S / B / D | B better / tied |
|---:|---:|:---|:---|:---|:---|:---|
| 2 | 512 | 0.679 / 0.679 / 0.679 | 1.48 / 1.48 / 1.48 | 1.75 / 1.75 / 1.75 | 4.84e-17 / 4.84e-17 / 4.84e-17 | 0% / 100% |
| 4 | 512 | 0.919 / 0.919 / 0.837 | 1.96 / 1.96 / 1.67 | 3.51 / 3.51 / 1.93 | 5.93e-17 / 5.56e-17 / 5.93e-17 | 32% / 38% |
| 8 | 512 | 1.44 / 1.43 / 0.981 | 2.85 / 2.85 / 1.54 | 3.22 / 3.2 / 1.8 | 7.36e-17 / 6.86e-17 / 6.2e-17 | 37% / 21% |
| 16 | 512 | 1.71 / 1.71 / 1.11 | 2.75 / 2.75 / 1.53 | 3.58 / 3.55 / 1.66 | 8.71e-17 / 6.4e-17 / 5.79e-17 | 49% / 9% |
| 32 | 512 | 1.97 / 1.94 / 1.21 | 2.76 / 2.76 / 1.49 | 3.89 / 3.91 / 1.62 | 9.89e-17 / 7.17e-17 / 4.78e-17 | 63% / 1% |
| 64 | 192 | 2.25 / 2.22 / 1.28 | 2.87 / 2.86 / 1.53 | 3.07 / 2.89 / 1.54 | 9.93e-17 / 3.97e-17 / 4.36e-17 | 73% / 0% |
| 128 | 192 | 2.41 / 2.35 / 1.37 | 2.84 / 2.82 / 1.51 | 3.05 / 3.05 / 1.54 | 9.74e-17 / 7.77e-17 / 4.98e-17 | 86% / 0% |
| 256 | 64 | 2.56 / 2.5 / 1.44 | 3.23 / 2.81 / 1.54 | 3.3 / 2.85 / 1.55 | 1.86e-16 / 1.86e-16 / 2.8e-17 | 89% / 0% |
| 512 | 64 | 2.76 / 2.68 / 1.52 | 2.97 / 2.89 / 1.59 | 2.97 / 2.9 / 1.59 | 1.21e-15 / 1.22e-16 / 1.38e-16 | 98% / 0% |

**Complex coefficients, growth with the dimension.** The median `eta` of B on
dense inputs, divided by two reference rates of growth, and the relative error
of B.

| N | Median eta | eta / (sqrt(N) log2 N) | eta / N | Median relative error | Largest relative error |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.679 | 0.48 | 0.34 | 7.73e-17 | 2.51e-16 |
| 4 | 0.919 | 0.23 | 0.23 | 1.06e-16 | 3.72e-16 |
| 8 | 1.43 | 0.169 | 0.179 | 1.62e-16 | 4.26e-16 |
| 16 | 1.71 | 0.107 | 0.107 | 1.93e-16 | 3.83e-16 |
| 32 | 1.94 | 0.0687 | 0.0607 | 2.18e-16 | 4.09e-16 |
| 64 | 2.22 | 0.0462 | 0.0347 | 2.43e-16 | 3.28e-16 |
| 128 | 2.35 | 0.0297 | 0.0184 | 2.61e-16 | 3.27e-16 |
| 256 | 2.5 | 0.0195 | 0.00976 | 2.83e-16 | 3.2e-16 |
| 512 | 2.68 | 0.0132 | 0.00524 | 2.98e-16 | 3.29e-16 |

**Complex coefficients, every family at dimension 512.**

| Family | Cases | Median eta, S / B / D | Largest relative error of B | B better / tied |
|:---|---:|:---|---:|:---|
| Gaussian | 32 | 2.82 / 2.74 / 1.51 | 3.29e-16 | 97% / 0% |
| uniform | 32 | 2.71 / 2.64 / 1.52 | 3.03e-16 | 100% / 0% |
| Rademacher | 8 | 0 / 0 / 0 | 0 | 0% / 100% |
| sparse, one nonzero | 8 | 0.636 / 0.636 / 0.34 | 1.54e-16 | 0% / 100% |
| sparse, four nonzero | 8 | 1.76 / 1.76 / 0.609 | 2.58e-16 | 0% / 100% |
| sparse, N/8 nonzero | 8 | 2.45 / 2.43 / 1.04 | 2.83e-16 | 88% / 0% |
| y = x + 2^-40 noise | 8 | 1.91 / 1.91 / 1.38 | 3.37e-15 | 88% / 0% |
| y = -x + 2^-40 noise | 8 | 1.98 / 1.89 / 1.37 | 3e-15 | 88% / 0% |
| y = x | 8 | 0.163 / 0.101 / 0.508 | 2.44e-16 | 75% / 0% |
| scalar cancellation | 8 | 2.04 / 2.01 / 1.46 | 2.36e-16 | 100% / 0% |
| dyadic cancellation | 8 | 0 / 0 / 0 | 0 | 0% / 100% |
| long-sum cancellation | 8 | 16 / 1.16 / 1.39 | 1.29e-16 | 100% / 0% |
| alternating magnitudes | 8 | 1.84 / 1.76 / 0.634 | 2.42e-16 | 88% / 0% |
| scalar only | 8 | 0.32 / 0.32 / 0.32 | 1.01e-16 | 0% / 100% |
| imaginary only | 8 | 2.86 / 2.77 / 1.52 | 3.15e-16 | 100% / 0% |
| repeated blocks | 8 | 7.76 / 1.89 / 1.26 | 2.97e-16 | 100% / 0% |
| recursively signed blocks | 8 | 1.83 / 1.77 / 1.33 | 3.23e-16 | 100% / 0% |
| isotropic | 8 | 1.15 / 1.15 / 0.455 | 1.36e-16 | 0% / 100% |
| isotropic, perturbed by 2^-40 | 8 | 2.21 / 2 / 1.39 | 2.4e-16 | 100% / 0% |

`accuracy-summary.csv` in the study directory gives, for every family at every
dimension, the count, the median, the mean, the 95th and 99th percentiles, and
the largest value of `eta`, the relative and scalar errors, and the shares of
improved and tied cases with Wilson 95% intervals. In a group of fewer than 100
cases the 99th percentile is close to the largest value and is uncertain.
