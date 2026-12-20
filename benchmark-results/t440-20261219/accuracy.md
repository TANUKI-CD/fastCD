# Accuracy of the fused sums of products

A fused sum computes `S = x_0 y_0 + ... + x_(count-1) y_(count-1)` in one call,
over a sample of `count` real-coefficient elements `x_p` and as many `y_p`. This
report measures the error of the fused sums against references that are exact to
about 106 bits, beside the error of the other ways to compute the same sum, and
it measures the covariance in the same way. `docs/stability.md` interprets the
archived results.

## The run

| | |
|:---|:---|
| Library | fastCD 1.6.0 |
| Kernel of the fused sums | avx512 |
| Processor | Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz |
| Cases | 689 sums and 84 covariances, full profile |
| NumPy | 2.5.4 |

## Reading the tables

The error of a computed sum `S_hat` is measured in units of the unit roundoff
`u = 2^-53` times the sizes of the terms,

```text
eta = ||S_hat - S||_2 / (u sum_p ||x_p||_2 ||y_p||_2)
```

where `||.||_2` is the Euclidean norm, so an `eta` of 1 is an error of one unit
roundoff relative to the sum of the products of the operand norms.

Six methods compute each sum:

- **Fused:** the fused sum with the algorithm that the library selects.
- **Fused, direct:** the fused sum with the direct algorithm.
- **Fused, quasilinear:** the fused sum with the quasilinear algorithm.
- **Products, in sequence:** a batch of products, added one after another.
- **Products, pairwise:** the same batch, added by NumPy's pairwise `sum`.
- **Cross moments:** the binary64 matrix of the sums of `x_p[i] y_p[j]`,
  contracted with the basis signs.

Every cell gives the median and then the largest `eta` over the cases of its
row.

## Gaussian and uniform samples at each dimension

Samples of 1,024 elements.

| N | Cases | Fused | Fused, direct | Fused, quasilinear | Products, in sequence | Products, pairwise | Cross moments |
|---:|---:|:---|:---|:---|:---|:---|:---|
| 1 | 16 | 0.05 / 0.25 | 0.05 / 0.25 | 0.05 / 0.25 | 0.16 / 0.75 | 0.05 / 0.15 | 0.16 / 0.75 |
| 2 | 16 | 0.06 / 0.18 | 0.06 / 0.18 | 0.06 / 0.13 | 0.15 / 0.52 | 0.06 / 0.14 | 0.30 / 0.87 |
| 4 | 16 | 0.06 / 0.10 | 0.06 / 0.10 | 0.06 / 0.13 | 0.27 / 0.58 | 0.05 / 0.08 | 0.33 / 0.70 |
| 8 | 16 | 0.07 / 0.09 | 0.07 / 0.09 | 0.08 / 0.12 | 0.22 / 0.35 | 0.06 / 0.08 | 0.31 / 0.46 |
| 16 | 16 | 0.09 / 0.13 | 0.09 / 0.11 | 0.09 / 0.13 | 0.28 / 0.42 | 0.08 / 0.13 | 0.30 / 0.42 |
| 32 | 16 | 0.09 / 0.13 | 0.22 / 0.29 | 0.09 / 0.13 | 0.30 / 0.43 | 0.08 / 0.09 | 0.30 / 0.36 |
| 64 | 16 | 0.11 / 0.14 | 0.32 / 0.35 | 0.11 / 0.14 | 0.29 / 0.36 | 0.08 / 0.10 | 0.32 / 0.38 |
| 128 | 8 | 0.12 / 0.14 | 0.44 / 0.53 | 0.12 / 0.14 | 0.30 / 0.32 | 0.09 / 0.10 | 0.32 / 0.37 |
| 256 | 8 | 0.13 / 0.15 | 0.62 / 0.65 | 0.13 / 0.15 | 0.31 / 0.35 | 0.09 / 0.10 | 0.34 / 0.36 |
| 512 | 4 | 0.14 / 0.14 | 0.85 / 0.86 | 0.14 / 0.14 | 0.30 / 0.34 | 0.10 / 0.10 | 0.37 / 0.39 |
| 1024 | 2 | 0.15 / 0.15 | 1.19 / 1.20 | 0.15 / 0.15 | 0.30 / 0.31 | 0.10 / 0.10 | 0.42 / 0.43 |

## Every family

Samples of 1,024 elements, over all dimensions. Besides the Gaussian, uniform,
and Rademacher families, the samples include ones built to cancel or to differ
widely in size: `y = x`, `y` the conjugate of `x`, a sample whose second half
cancels its first, elements offset by the constant `10^6`, pairs scaled by
powers of two from `2^-24` to `2^24`, and elements with one nonzero coordinate.

| Family | Cases | Fused | Fused, direct | Fused, quasilinear | Products, in sequence | Products, pairwise | Cross moments |
|:---|---:|:---|:---|:---|:---|:---|:---|
| Gaussian | 67 | 0.09 / 0.25 | 0.10 / 1.17 | 0.10 / 0.25 | 0.30 / 0.75 | 0.08 / 0.13 | 0.31 / 0.87 |
| uniform | 67 | 0.09 / 0.15 | 0.08 / 1.20 | 0.10 / 0.15 | 0.26 / 0.59 | 0.08 / 0.15 | 0.32 / 0.70 |
| Rademacher | 64 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| y = x | 64 | 0.35 / 2.60 | 0.61 / 7.37 | 0.34 / 2.60 | 3.44 / 14.97 | 0.23 / 1.40 | 2.25 / 14.44 |
| y = conjugate(x) | 64 | 0.50 / 2.07 | 0.68 / 5.22 | 0.57 / 2.07 | 5.16 / 18.63 | 0.44 / 1.89 | 2.42 / 13.08 |
| cancelling halves | 64 | 0.03 / 0.05 | 0.04 / 0.44 | 0.04 / 0.05 | 0.21 / 0.64 | 0.00 / 0.00 | 0.20 / 0.61 |
| offset by 10^6 | 67 | 0.58 / 2.06 | 0.83 / 10.26 | 0.54 / 2.06 | 6.46 / 21.95 | 0.41 / 1.07 | 7.63 / 17.30 |
| graded magnitudes | 64 | 0.46 / 0.87 | 0.50 / 4.10 | 0.45 / 0.87 | 1.19 / 2.50 | 0.41 / 0.75 | 1.14 / 1.88 |
| one nonzero coordinate | 56 | 0.07 / 0.12 | 0.06 / 0.12 | 0.08 / 0.12 | 0.10 / 0.73 | 0.05 / 0.09 | 0.07 / 0.21 |

## Sample size

Gaussian and offset samples through dimension 64.

| Count | Cases | Fused | Fused, direct | Fused, quasilinear | Products, in sequence | Products, pairwise | Cross moments |
|---:|---:|:---|:---|:---|:---|:---|:---|
| 64 | 56 | 0.31 / 3.44 | 0.32 / 1.18 | 0.31 / 3.44 | 0.55 / 5.02 | 0.28 / 1.01 | 0.63 / 3.54 |
| 1024 | 112 | 0.15 / 2.06 | 0.33 / 8.88 | 0.13 / 2.06 | 0.57 / 21.95 | 0.12 / 0.97 | 0.77 / 17.30 |
| 4096 | 56 | 0.12 / 2.04 | 0.29 / 5.17 | 0.09 / 2.04 | 0.82 / 25.25 | 0.07 / 0.88 | 0.94 / 20.43 |

## Covariance

The error of a covariance is measured with the same `eta`, with the scale
`sum_p ||x_p - mean(x)||_2 ||y_p - mean(y)||_2 / (count - 1)` in place of the
sum of the products of the norms. "Covariance" is `fastcd_covariance_f64`, and
the other two methods subtract the means with NumPy and then sum the centered
products or contract the centered cross moments. The samples have 1,024
elements, through dimension 64.

| Family | Cases | Covariance | Centered products | Centered cross moments |
|:---|---:|:---|:---|:---|
| Gaussian | 28 | 0.09 / 0.14 | 0.30 / 0.64 | 0.31 / 0.73 |
| offset by 10^6 | 28 | 0.08 / 0.11 | 0.29 / 0.47 | 0.30 / 0.48 |
| offset by 10^9 | 28 | 0.11 / 0.21 | 4902.89 / 8165.83 | 4902.93 / 8165.83 |

## Agreement of the two layouts

The fused sums read the elements as they are stored or as coordinate planes, and
the two layouts returned identical bits in every sum of the study.

## Recorded data

The JSON file beside this report holds every case with its seed and the `eta` of
each method. No reference uses fastCD arithmetic: the reference of a sum is
built from error-free transformations and `math.fsum`, and the reference of a
covariance is evaluated in exact integer arithmetic.
