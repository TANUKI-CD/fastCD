# Benchmark run of 2026-12-19 on the T440

This directory holds the run on x86 that
[`docs/benchmark.md`](../../docs/benchmark.md) reports for fastCD 1.6.0:
products over real and complex coefficients and finite fields, the SIMD
kernels, the fused sums with their accuracy study, and the comparison with
the Kyosu and hypercomplex libraries. The stability study of the same commit
is in [`stability-20261219`](../stability-20261219/README.md), the runs on
two ARM processors are in [`arm-20261219`](../arm-20261219/README.md) and
[`mac-20261219`](../mac-20261219/README.md), and
[`machines-20261219`](../machines-20261219/machines.md) puts the three
machines side by side.

## Host and builds

* Dell PowerEdge T440, Intel Xeon Gold 6148 (80 logical CPUs, two sockets,
  two SMT threads per core), Linux 7.2.11, shared host; no CPU governor,
  turbo, or SMT settings were changed.
* Source: commit `8a80c74`, built from a clean checkout. Each JSON file
  records the commit, that the checkout was clean, and the hashes of the
  sources and executables that it measured.
* Builds: CMake Release (`-O3 -DNDEBUG`, `-fno-fast-math -ffp-contract=off`),
  GCC 16.2.1. The runners, but not the library, were built with
  `-Wa,-mbranches-within-32B-boundaries`, recorded as `runner_options` in the
  build records. Eight builds of the commit were used:
  * default options, with `-DFASTCD_BUILD_FLINT_BENCHMARK=ON`: the kernels of
    multiplication with 8 lanes (AVX-512) and the AVX-512 kernel of the fused
    sums, for the real, SIMD, domains, and sums protocols and the comparison;
  * `-DFASTCD_TUNING_DEFINITIONS=FASTCD_SIMD_LANE_LIMIT=4` and `=2`: the
    kernels of multiplication with 4 lanes (AVX2) and 2 lanes (SSE2);
  * `-DFASTCD_TUNING_DEFINITIONS=FASTCD_DISABLE_SIMD=1`: the scalar code alone;
  * `-DFASTCD_TUNING_DEFINITIONS=FASTCD_SUM_MAX_KERNEL=2`: the AVX2 kernel of
    the fused sums;
  * `-DFASTCD_ENABLE_SUM_SIMD=OFF`: the portable kernel of the fused sums,
    which without `-mfma` rounds each product and sum separately;
  * `-DBUILD_SHARED_LIBS=ON`: the library loaded by the accuracy study;
  * a Clang 23.1.3 build with the address and undefined-behavior sanitizers,
    used for its tests only.
* The previous release was built from the tag `v1.5.1` with default options.
* All CTest tests passed on each of these nine builds before timing.
* Matrix product: `cblas_dgemm` of Intel MKL 2026.2.1 (`libmkl_rt.so.3` from
  the `mkl` wheel), loaded by the runner, one thread. It was given to the
  AVX-512 sums runs only.
* Comparison: Kyosu at commit `c3eac14` and EVE at commit `be1e8b6`, compiled
  with `-O3 -march=native -DNDEBUG`, hypercomplex 0.3.4, and pyfastcd built
  from the measured commit.
* Python 3.14.8 and NumPy 2.5.4.

## Files

Times are local (UTC-5) on 2026-12-19 unless a date is given.

| File | Content | CPU | Wall time |
|---|---|---:|---|
| `compare.json`, `compare.md` | Kyosu and hypercomplex against fastCD, dimensions 2 to 1024, speed and rounding error | 7 | 16:26 to 16:41 |
| `real.json`, `real.md` | real coefficients, three algorithms and the octonion kernel, dimensions 2 to 1024, 10,000 pairs per cell | 2 | 12-20, 10:42 to 11:13 |
| `real-v1.5.1.json`, `real-v1.5.1.md` | the same protocol on the build of `v1.5.1`, with the driver and runner of that release | 2 | 16:59 to 17:38 |
| `simd.json`, `simd.md` | scalar code against the kernels with 2, 4, and 8 lanes, over R and C, dimensions 16 to 4096 | 2 | 17:38 to 17:41 |
| `real-avx2.json`, `real-avx2.md` | the real protocol with the lane count limited to 4 | 2 | 17:41 to 18:14 |
| `real-sse2.json`, `real-sse2.md` | the real protocol with the lane count limited to 2 | 2 | 18:14 to 18:52 |
| `real-scalar.json`, `real-scalar.md` | the real protocol on the scalar build | 2 | 18:52 to 19:32 |
| `domains.json`, `domains.md` | direct against quasilinear over nine finite fields and C, batch and single, 1,000 pairs per cell | 2 | 19:32 to 20:26 |
| `sums.json`, `sums.md` | sums protocol, AVX-512 kernel, 8,192 elements per cell in samples of 64, 1,024, and 4,096 | 2 | 20:26 to 20:33 |
| `sums-one-sample.json`, `sums-one-sample.md` | the same with one sample of 1,024 elements per cell | 2 | 20:33 to 20:35 |
| `sums-avx2.json`, `sums-avx2.md` | as `sums`, AVX2 kernel, no BLAS library | 2 | 20:35 to 20:39 |
| `sums-portable.json`, `sums-portable.md` | as `sums`, portable kernel, no BLAS library | 2 | 20:39 to 20:45 |
| `accuracy.json`, `accuracy.md` | accuracy study of the fused sums, full profile: 689 sums and 84 covariances, AVX-512 kernel, 15 worker processes | 10 to 38, even | 20:45 to 20:51 |
| `host-load.log` | load average and busy fraction of CPUs 2 and 7, of their SMT siblings, and of both sockets, every 5 s | | 16:27 to 21:38, and 12-20, 10:42 to 11:13 |

The drivers ran one after another from the checkout, each with the runner of
the build named above, and the comparison ran beside them on the other socket:

```sh
python3 benchmarks/benchmark.py --runner build/fastcd_benchmark \
    --output benchmark-results/t440-20261219/real.json --cpu 2
python3 benchmarks/simd.py --runner build/fastcd_simd_benchmark \
    --output benchmark-results/t440-20261219/simd.json --cpu 2
python3 benchmarks/benchmark.py --protocol domains \
    --runner build/fastcd_domains_benchmark \
    --output benchmark-results/t440-20261219/domains.json \
    --trials 1000 --cpu 2 --subprocess-timeout 14400
python3 benchmarks/benchmark.py --protocol sums \
    --runner build/fastcd_sums_benchmark \
    --output benchmark-results/t440-20261219/sums.json \
    --counts 64,1024,4096 --cpu 2 \
    --blas $VENV/lib/libmkl_rt.so.3 --blas-name "Intel MKL 2026.2.1"
python3 benchmarks/benchmark.py --protocol sums \
    --runner build/fastcd_sums_benchmark \
    --output benchmark-results/t440-20261219/sums-one-sample.json \
    --trials 1024 --counts 1024 --cpu 2 \
    --blas $VENV/lib/libmkl_rt.so.3 --blas-name "Intel MKL 2026.2.1"
OPENBLAS_NUM_THREADS=1 taskset -c 10-38:2 python3 benchmarks/stability_sums.py \
    --library build-shared/libfastcd.so \
    --output benchmark-results/t440-20261219/accuracy.json --workers 15
python3 benchmarks/compare.py --kyosu $KYOSU/include --eve $EVE/include \
    --library build/libfastcd.a --build-dir build/compare \
    --output benchmark-results/t440-20261219/compare.json --cpu 7 \
    --kyosu-max 1024 --hypercomplex-max 1024 --compile-memory-gb 75
```

The runs `real-avx2`, `real-sse2`, `real-scalar`, `sums-avx2`, and
`sums-portable` repeat the command of their protocol with the runner of their
build and without `--blas`. Every other option kept its default: 60 blocks for
the sums protocol and 24 for the others, two warmup passes, a 20 ms minimum
observation, and the master seed 20260906.

## Protocol notes

* The FLINT protocol was not run for this release. The comparison with FLINT
  that `docs/benchmark.md` reports is the one in
  [`t440-20261120`](../t440-20261120/README.md).
* The real protocol was run three times, and `real.json` is the third run.
  The first two, on 2026-12-19 at 16:26 and at 21:05, ran while other jobs
  loaded the host: their means were 5% and 9% above those of a quiet host and
  their intervals about twice as wide, so they were discarded. The third ran
  on 2026-12-20 with a load average of 3.1.
* The other steps ran on 2026-12-19 with a load average between 3.6 and 6.6
  and about 2.7 busy CPUs on socket 0 besides the measured one. The SMT
  sibling of CPU 2 stayed below 25% busy apart from brief peaks, of at most
  61% during `real-avx2` and 46% during the final `real` run.
* The comparison ran from 16:26 to 16:41 on socket 1, during the heaviest
  load of the day, with a load average of 6.6 and at most 14.3. Its intervals
  are about 6% of the mean, wider than those of the other steps.
* The stability study ran from 20:51 to 21:04, when other jobs occupied about
  7 CPUs of socket 1. Its timings agree within 3% with a study of the same
  code on a quiet host, and its control column is the same.
* The real protocol starts a new runner process for every observation. The
  domains and sums protocols run all blocks of a cell in one process and give
  each block its own stack offset, recorded as `stack_offset` in every raw
  observation, and the SIMD protocol does the same for all the lane counts of
  a dimension.
* All products were verified outside the timers against independent
  references, and no check failed. The SIMD protocol compared the output of
  every lane count with the output of the scalar code at every dimension, and
  all were identical bit for bit.
* The domains protocol used 1,000 pairs per cell instead of the default
  10,000, because the direct algorithm and the independent verification both
  cost `O(N^2)` coefficient products per pair.

## Interpreting the intervals

The intervals describe variation between the timing blocks of one run. For
the domains and sums protocols, all blocks of a cell share one process, and
with it one placement in physical memory, which affects cache behavior once a
cell no longer fits in the per-core L2 cache. In repeated runs on this host,
individual finite-field cells from dimension 64 upward differed by up to 17%,
and direct/quasilinear ratios by up to 8%. Small differences between cells,
and ties, should be read with this in mind.

On this processor family, branches that straddle a 32-byte boundary run
slower (Intel's JCC erratum). The runners are padded against this, but the
library is measured as built, so its code placement is part of what is
timed. Single products at dimension 16 and below, where the per-call path is
a large part of the time, are the most sensitive to it.

## Results in brief

* Real coefficients: quasilinear has the lowest mean from dimension 32 upward
  in both modes, by 9 times over direct in batches and 26 times in single
  products at dimension 1024. Direct has the lowest mean for single products
  at dimensions 2 through 16, and for batches the three algorithms are within
  their intervals of one another at dimensions 4, 8, and 16. Automatic
  selection takes the fastest algorithm or one tied with it in every cell
  except batches at dimension 2, where direct is 5% faster than the selected
  quasilinear and the interval of their ratio begins at 1.000.
* Against `v1.5.1`: the selected algorithm is 1.5 to 2.8 times as fast in
  batches and 1.2 to 2.3 times as fast in single products.
* SIMD kernels: with 8 lanes, batches of quasilinear products are 4.7 times
  as fast as the scalar code at dimension 16 and 3.0 times at 1024, and single
  quasilinear products are about 3 times as fast from dimension 128.
* Octonion kernel: against direct at dimension 8, its time is 0.96 of direct
  in batches and 0.87 in single products with 8 lanes.
* Finite fields and C: direct is faster at dimension 2 and quasilinear from
  dimension 8, apart from ties, by 8 to 70 times over the finite fields and
  about 120 times over C at dimension 1024.
* Fused sums, AVX-512 kernel: a fused sum of elements is 1.3 to 2.4 times as
  fast as a batch of products followed by a sum, and faster than one `dgemm`
  and the contraction with the basis signs from dimension 32 upward at every
  sample size.
* Accuracy of the fused sums: over all nine input families and sample sizes
  the largest `eta` of the fused sum is 3.4, and the covariance's is at most
  0.21; [`accuracy.md`](accuracy.md) has every table.
* Comparison: Kyosu is faster than fastCD through dimension 8 and slower from
  16, by 62 times for single products at dimension 1024, and hypercomplex is
  46 to about 790,000 times slower than pyfastcd.
