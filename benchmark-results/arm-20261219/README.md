# Benchmark run of 2026-12-19 on a Cortex-X925

This directory holds the run of fastCD 1.6.0 on an AArch64 processor that
[`docs/benchmark.md`](../../docs/benchmark.md) reports beside the run on x86
in [`t440-20261219`](../t440-20261219/README.md).
[`machines-20261219`](../machines-20261219/machines.md) puts the machines side
by side.

## Host and builds

* A rented machine with 10 Cortex-X925 and 10 Cortex-A725 cores, 121 GB of
  memory, and Linux 7.0.0. Every timing ran pinned to one Cortex-X925 core,
  and nothing else ran on the machine.
* Source: commit `8a80c74`, built from a clean checkout, and the tag `v1.5.1`
  for the previous release.
* Builds: CMake Release with GCC 13.3.0, and with Clang 18.1.3 for one run of
  the SIMD protocol. The kernels of multiplication have 2 lanes (AArch64
  SIMD). All CTest tests passed on each build before timing.
* Comparison: Kyosu at commit `c3eac14` and EVE at commit `be1e8b6`, compiled
  with GCC and `-O3 -march=native -DNDEBUG`, hypercomplex 0.3.4, and pyfastcd
  built from the measured commit, with Python 3.12.3 and NumPy 2.5.5.

## Files

| File | Content |
|---|---|
| `results-20261219-211849-arm-gcc-default.*` | real coefficients, three algorithms and the octonion kernel, dimensions 2 to 1024 |
| `results-20261219-215035-arm-v1.5.1-default.*` | the same protocol on the build of `v1.5.1` |
| `simd-20261219-211523-arm-gcc-Linux-aarch64/` | scalar code against the kernels with 2 lanes, with the test log |
| `simd-20261219-214814-arm-clang-Linux-aarch64/` | the same with Clang |
| `compare.json`, `compare.md` | Kyosu and hypercomplex against fastCD |
| `run.sh`, `logs/` | the script that ran the steps one after another, and their logs and times (UTC) |

`benchmarks/run_dedicated.sh` produced the two results of the real protocol
and `benchmarks/run_simd.sh` the two of the SIMD protocol. The first of those
also compared the accuracy of the default build with that of a scalar build on
the pilot profile of the stability study, whose per-case results stay under
`raw/` on the measuring machine and are not distributed.

## Notes

* Kyosu's single product was measured through dimension 512, because the
  compiler did not build it at dimension 1024 within 75 GB of memory. This run
  used a version of the comparison driver that times fastCD's C interface
  only where it built a runner with Kyosu, so those two columns are empty at
  dimension 1024, while the columns of pyfastcd are complete.
* The results of the SIMD protocol with GCC and with Clang have the same
  digest as those of the x86 run, so the three builds computed the same
  products bit for bit.

## Results in brief

* Quasilinear has the lowest mean from dimension 32 upward in both modes.
  Below 32, direct has it for batches at 2, 4, and 8 and for single products
  at 4, 8, and 16, and Cariow-Cariowa for batches at 16. Automatic selection
  takes the fastest algorithm in every cell except single products at
  dimension 2, where the three algorithms are within 1% of one another.
* Against `v1.5.1`, and against Kyosu and hypercomplex, see the reports named
  above.
