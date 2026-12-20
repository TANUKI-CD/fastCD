# Benchmark run of 2026-12-19 on Apple silicon

This directory holds the run of fastCD 1.6.0 on an Apple M1 that
[`docs/benchmark.md`](../../docs/benchmark.md) reports beside the runs in
[`t440-20261219`](../t440-20261219/README.md) and
[`arm-20261219`](../arm-20261219/README.md).
[`machines-20261219`](../machines-20261219/machines.md) puts the machines side
by side.

## Host and builds

* A virtual machine on an Apple M1 with 4 cores and 4 GB of memory, running
  macOS 27.2.1. macOS does not pin a process to a core, so the runs were left
  to the scheduler, and nothing else ran in the machine.
* Source: commit `8929276`, built from a clean checkout, and the tag `v1.5.1`
  for the previous release. Commit `8929276` differs from the commit `8a80c74`
  of the other two runs in the algorithms that `AUTO` selects on Apple
  silicon and in the comparison driver, and the code of the library on x86
  and on other AArch64 targets is the same in both.
* Builds: CMake Release with Apple clang 21.0.0. The kernels of
  multiplication have 2 lanes (AArch64 SIMD). All CTest tests passed before
  timing.
* Comparison: Kyosu at commit `c3eac14` and EVE at commit `be1e8b6`, compiled
  with `-O3 -march=native -DNDEBUG`, hypercomplex 0.3.4, and pyfastcd built
  from the measured commit, with Python 3.12.16 and NumPy 2.5.5.

## Files

| File | Content |
|---|---|
| `results-20261219-145402-mac-default.*` | real coefficients, three algorithms and the octonion kernel, dimensions 2 to 1024 |
| `results-20261219-151102-mac-v1.5.1-default.*` | the same protocol on the build of `v1.5.1` |
| `simd-20261219-145145-mac-Darwin-arm64/` | scalar code against the kernels with 2 lanes, with the test log |
| `compare.json`, `compare.md` | Kyosu and hypercomplex against fastCD |
| `run.sh`, `logs/` | the script that ran the steps one after another, and their logs and local times |

`benchmarks/run_dedicated.sh` produced the two results of the real protocol
and `benchmarks/run_simd.sh` that of the SIMD protocol, which also compared
the accuracy of the default build with that of a scalar build on the pilot
profile of the stability study. Its per-case results stay under `raw/` on the
measuring machine and are not distributed.

## Notes

* With 4 GB of memory, Kyosu's single product was measured through dimension
  256 and its product on `eve::wide` through 128, and hypercomplex through
  256. fastCD was measured through 1024.
* The results of the SIMD protocol have the digest of the x86 and Cortex-X925
  runs in 58 of the 59 pairs of an operation and a dimension. The one that
  differs is the batch under `AUTO` at dimension 16, where Apple silicon
  selects the quasilinear algorithm and the other targets Cariow-Cariowa.

## Results in brief

* Quasilinear has the lowest mean from dimension 4 upward for single
  products and from dimension 16 upward for batches. Cariow-Cariowa has it
  for single products at dimension 2, and direct for batches at 2, 4, and 8,
  tied with quasilinear at 8. Automatic selection takes the fastest algorithm
  in every cell.
* Against `v1.5.1`, and against Kyosu and hypercomplex, see the reports named
  above.
