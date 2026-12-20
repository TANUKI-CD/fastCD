# Changelog

All notable changes to fastCD are recorded in this file. The project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); the format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The C library and the
`pyfastcd` package share one version number, defined in `src/fastcd.c`.

## [1.6.0] - 2026-12-20

### Added

- SIMD kernels of real and complex multiplication with 2, 4, and 8 lanes. A
  batch puts one product in each lane, and a single quasilinear product puts its
  recursive calls there. GCC and Clang builds have kernels of 2 lanes on targets
  with SSE2 or AArch64 SIMD, and x86 builds also have kernels for AVX2 and
  AVX-512 (CMake option `FASTCD_ENABLE_MUL_SIMD`), among which the library
  selects by the processor when a product runs. Every lane count returns the
  bits of the scalar code.
- `fastcd_simd_lanes` and `fastcd_simd_name`, which report the kernels of
  multiplication that the processor runs, and `fastcd_sum_simd_name`, which
  reports the kernel of the fused sums.
- `FASTCD_ALGORITHM_OCTONION_RANK44`, and `"octonion_rank44"` in `pyfastcd`: a
  specialized kernel that multiplies octonions over R and over C with 44
  multiplications and 60 additions, where direct multiplication uses 64 and 56.
  It is selected by name at dimension 8, `AUTO` never selects it, and its
  results can differ from those of direct multiplication in the last bits.
- Benchmarks of the SIMD kernels (`benchmarks/simd.py`), a report that combines
  the results of several machines (`benchmarks/machines.py`), and a comparison
  of speed and rounding error with the Kyosu and hypercomplex libraries
  (`benchmarks/compare.py`).
- A step of the stability study that checks that every named algorithm returns
  the bits of an earlier release (`benchmarks/stability_release.py`).

### Changed

- `AUTO` selects its algorithm for real products by target as well as by
  dimension, with one set of choices for x86, one for Apple silicon, and one
  for other AArch64 targets, each the fastest in measurements on that kind of
  processor. Its results can therefore differ in the last bits between targets
  and from those of 1.5.1: on x86, single products at dimension 2 use direct
  multiplication instead of quasilinear multiplication, which changes only the
  sign of a zero result, and on AArch64 the choices differ at several
  dimensions below 32. Builds without SIMD kernels have one rule for batches,
  which now selects quasilinear multiplication at dimension 4 where it selected
  direct multiplication. A product with a named algorithm returns the same bits
  as in 1.5.1 and on every target.
- Products are faster at every dimension: on the Xeon Gold 6148 of the
  benchmark, single products are 1.2 to 2.3 times and batches 1.5 to 2.8 times
  as fast as in 1.5.1.
- Workspace lengths of products above dimension 16 in builds with SIMD kernels.
  As before, programs obtain them from the query functions.
- Fused sums of products and the covariance are no longer described as
  experimental.
- The documentation says "element" where it said "record" for the stored
  coefficients of one element.
- Updated the banner to the holiday version :3

### Fixed

- The alternating product and the commutator over C (`FASTCD_OP_IMAG_CROSS` and
  `FASTCD_OP_COMMUTATOR`, and `imag_cross` and `commutator` in `pyfastcd` for
  complex parents) no longer lose accuracy when the scalar parts of the operands
  are much larger than the imaginary parts. They computed the whole product and
  removed the terms of the scalar parts afterwards, which cancelled, and they
  now multiply copies whose scalar parts are zero, so the result does not depend
  on those parts. Their workspace over C is `4N` doubles longer, as
  `fastcd_workspace_size_c128` reports for those operations. Real and
  finite-field results were not affected.

## [1.5.1] - 2026-11-22

### Changed

- Rewrote all docs pages for increased flow, clarity, and readability.
- Reorganized README and shortened some sections.

## [1.5.0] - 2026-11-21

### Added

- Fused sums of products for real coefficients. `fastcd_mul_sum_f64` and
  `fastcd_mul_sum_with_algorithm_f64` return
  `x_0 y_0 + ... + x_(count-1) y_(count-1)` for strided records, and
  `fastcd_mul_sum_planes_f64` and `fastcd_mul_sum_planes_with_algorithm_f64`
  for elements stored as coordinate planes. The multiplications of the
  direct or quasilinear algorithm are accumulated over the elements and the
  algorithm's output additions are applied once, so no product is stored. A
  `FastCDSumMapF64` shifts and scales the coordinates of records as they are
  read. `fastcd_default_sum_algorithm` and `fastcd_mul_sum_workspace_size`
  report the automatic choice and the workspace length. `AUTO` uses the
  direct sum through dimension 8 and the quasilinear sum above.
- `fastcd_covariance_f64` and `fastcd_covariance_workspace_size`: the
  covariance `sum_p (x_p - mean(x)) conjugate(y_p - mean(y)) / (count - ddof)`
  of two samples of elements, computed as a fused sum. Each mean is held as
  the first record plus the mean of the differences from it, and samples of
  extreme magnitude are scaled by a power of two to reduce intermediate
  overflow and underflow. At dimension 2,
  with records `[real, imag]`, it is the covariance of complex samples. The
  status `FASTCD_INVALID_COUNT` reports a count that does not exceed `ddof`.
- AVX-512 and AVX2 kernels for the fused sums, chosen at run time in GCC and
  Clang builds for x86 (CMake option `FASTCD_ENABLE_SUM_SIMD`), and a
  portable kernel for other builds.
- `Algebra.multiply_sum`, `Algebra.covariance` and
  `Algebra.default_sum_algorithm` in `pyfastcd`, for parents with real
  coefficients. `Algebra(dimension=2).covariance` on arrays of
  `[real, imag]` rows corresponds to `numpy.cov(z, w, ddof=ddof)[0, 1]`.
  The parent with `complex128` coefficients (`char=0, deg=2`) raises `TypeError`.
- The `sums` benchmark protocol (`benchmarks/sums.py`, runner
  `fastcd_sums_benchmark`), which times the fused sums against a batch of
  products and, with `--blas`, against one `dgemm` of a BLAS library loaded
  at run time and the contraction with the basis signs; and
  `benchmarks/stability_sums.py`, an accuracy study of the fused sums and
  the covariance against an error-free reference. The tuning macro
  `FASTCD_SUM_MAX_KERNEL` keeps a build from selecting the wider kernels for
  such measurements.
- The benchmark run of 2026-11-20 in `benchmark-results/t440-20261120/`,
  measured from commit `93c9bd8` and reported by the README tables and
  `docs/benchmark.md`: every protocol, including the fused sums with one run
  for each of the AVX-512, AVX2 and portable kernels, and their accuracy
  study. The stability study in `benchmark-results/stability-20261120/`
  measures the same commit, and `docs/stability.md` summarizes it.
- `tools/check_fused_sum_counts.py`, which checks the operation counts of
  the fused sums against the kernel source, and
  [Fused sums of products](docs/mathematics.md#fused-sums-of-products) in the
  mathematics notes.

## [1.4.0] - 2026-11-12

### Changed

- `pyfastcd` runs `Element` arithmetic over C and finite fields inside the
  extension module, as it does over R. Operators, named methods, integer
  powers, comparison, hashing and coefficient access no longer pass through
  the Python layer when the operands share one parent, or when an element is
  combined with a builtin scalar or a scalar of its coefficient field. In
  interpreter timings on the Dell PowerEdge T440 on 2026-11-12, a product of
  two elements at dimension 8 took about 0.22 us over C and 0.24 us over
  F_7, against 41 us and 51 us in 1.3.1 and 0.13 us for the C kernel call.
- `ElementArray` operations over every coefficient field spend less time
  outside the kernels. Operands are expanded with NumPy only when two
  different batch shapes are combined, the kernels repeat an operand that
  holds one record, and contiguous finite-field batches are validated in one
  pass. In the same timings, a product of two one-record arrays at dimension
  8 took about 1.9 us over R and 2.3 us over C and F_7, against 23 us, 30 us
  and 32 us, and batches of 4096 products at dimension 8 ran within 4% of
  the batch kernels over every coefficient field.
- `tools/verify_octonion_leaf.py` has been reformatted to pass CI linting.

### Added

- `python/tests/test_domain_elements.py`, which requires `Element` and
  `ElementArray` arithmetic over C and finite fields to agree record for
  record, and tests single-record operands, strided storage, residue checks
  and shared storage for batches.

## [1.3.1] - 2026-11-10

### Added

- A release workflow, `.github/workflows/release.yml`, that builds the source
  distribution and wheels for CPython 3.10 through 3.14 on Linux, macOS and
  Windows and publishes them to PyPI when a version tag is pushed.

### Fixed

- `README.md`, `docs/benchmark.md`, `docs/stability.md` and the archives
  `benchmark-results/t440-20261109/` and
  `benchmark-results/stability-20261107/` name the measured commits by
  their hashes in the published history, `33addc9` and `558e609`.

## [1.3.0] - 2026-11-10

### Added

- Drivers for an exact-reference accuracy study and paired timings
  (`benchmarks/stability*.py`), run end to end by
  `benchmarks/stability_study.py`; the C regression test
  `tests/test_stability.c`; and the study in
  `benchmark-results/stability-20261107/`, which `docs/stability.md`
  summarizes.
- `tools/check_stability_archives.py`, a read-only check of the published
  study files against their recorded hashes, of the tables in
  `docs/stability.md` against the study, and of the measured commit's source
  against the recorded source. With `--full` it also checks the raw data,
  which is not distributed.
- The benchmark run of 2026-11-09 in `benchmark-results/t440-20261109/`,
  which the README tables and `docs/benchmark.md` report.
- `tools/check_cariow_counts.py`, which checks the Cariow-Cariowa operation
  counts in `docs/mathematics.md` through dimension 1024, and a CI job that
  runs it.

### Changed

- Floating-point sums whose length grows with the dimension are accumulated
  in blocks of eight with a balanced tree between blocks: in the quasilinear
  kernels, in the complex-coefficient pairing shared by quadratic norms,
  squares, anticommutators and reciprocals, and in the Cariow-Cariowa
  correction sums above dimension 256. Real quasilinear products from
  dimension 16 upward, complex quasilinear products from dimension 4
  upward, and the complex-coefficient operations that use the pairing from
  dimension 16 upward can round differently from 1.2.0, as can
  Cariow-Cariowa results at dimensions 512 and 1024. Direct and
  finite-field results, the public API, workspace sizes and the published
  arithmetic counts are unchanged.
- Over C and finite fields, AUTO selects direct multiplication up to
  dimension 4. Finite-field direct multiplication uses the packed field
  arithmetic of the quasilinear kernels from dimension 16 on.
- For real coefficients, AUTO selects direct multiplication for single
  products at dimension 4. Batches at dimension 4 still use quasilinear
  where the two-lane SIMD kernels are built; other builds follow the
  single-product choice for batches, as before.
- The benchmark runners for finite fields and for the comparison with FLINT
  (Fast Library for Number Theory), an independent exact-arithmetic C
  library, time each block at its own stack offset, spread over a 4 KB page,
  so that the observations of a cell do not share one stack placement.
- The benchmark runners are built with branch padding where the compiler
  supports it, so that timing loops do not depend on 32-byte code placement
  on Skylake-family processors. The library is built as before.
- `tools/check_v110_compat.py` accepts the two differences that the
  compatibility rules permit: floating-point results that differ by
  rounding, and a different `"auto"` choice. Every other result must still
  match v1.1.0 exactly.

### Fixed

- Finite-field operations in the Python package rejected NumPy `uint32`
  arrays on Windows, where NumPy exports them with the buffer format `L`.
- CTest runs of GCC sanitizer builds turn off AddressSanitizer's
  use-after-return detection, whose frames misalign the AVX-512 stack
  variables of the finite-field kernels (GCC bug 110027) and crashed the
  finite-field tests.

## [1.2.0] - 2026-11-04

### Added

- `FiniteField(char=..., deg=...)`: immutable, cached finite fields for use
  as coefficients, with deterministic irreducible polynomial selection,
  and `FiniteField.from_modulus` for an explicit polynomial. Field scalars
  and batches use the `Element` and `ElementArray` classes with exact
  polynomial storage.
- `char`, `deg`, and `field` arguments on `Algebra` and `cd_element` select
  complex or odd-characteristic finite-field coefficients. Calls without
  them keep their real-coefficient behavior.
- Finite-field quasilinear CD multiplication with fixed-degree arithmetic
  and runtime-dispatched x86 kernels, an independent direct recursion,
  structural operations, field scalars, broadcasting, output buffers and
  buffer/NumPy/DLPack support.
- Complex CD arithmetic through the complex alternating recursion, alongside
  a direct implementation of the defining recursion.
- `quadratic_norm()` on all elements and arrays, returning the canonical
  coefficient-field quadratic form; `norm_squared()` returns the same form.
- C headers `<fastcd/arithmetic.h>`, `<fastcd/complex.h>` and
  `<fastcd/finite.h>` for finite and complex contexts, workspace queries,
  record operations, products, batches and quadratic norms. The real C ABI
  is unchanged.
- Benchmark protocols for complex and finite fields (`--protocol domains`)
  and for comparison with FLINT (Fast Library for Number Theory)
  (`--protocol flint`), with full-corpus verification, paired confidence
  intervals and reproducible corpus and build manifests. Only the FLINT
  benchmark executable links FLINT.
- C and Python tests for the new coefficient fields, exact workspace
  boundary checks, a portable reduction test, v1.1.0 pickle fixtures,
  `tools/check_v110_compat.py`, and type stubs that infer coefficient types.
- T440 benchmark data for the 1.2.0 source: the full real-coefficient
  protocol through dimension 1024, direct versus quasilinear over the
  default finite fields and C, and the FLINT comparison. The README tables
  use this run.

## [1.1.0] - 2026-10-26

### Changed

- Automatic single-product selection at dimension 4 now uses quasilinear
  instead of direct, including one-record batches and composite operations.
  This follows the lower measured mean in the earlier 2026-10-23 T440 run;
  the paired 95% interval still includes equal performance. AUTO results
  can round differently from the previous direct default.
- Quasilinear multiplication uses a fused nonrecursive bilinear map and a
  specialized complex octonion alternating-product base case; arithmetic
  counts and validation instructions are documented in
  `docs/mathematics.md`. Its floating-point rounding can differ from version
  1.0.0.
- The complex octonion base case of the quasilinear recursion uses 72
  products, 156 additions/subtractions and 15 halvings, 243 operations in
  total, so a full dimension-16 real product uses 417 operations. The
  arithmetic-count check covers dimensions through 1024, and the
  mathematics documentation gives the addition-count argument for the
  fixed nonrecursive-map decomposition.
- The C and Python stability documentation clarifies that AUTO choices,
  workspace lengths, and arithmetic schedules can change between compatible
  releases; bitwise floating-point reproducibility across versions is not
  guaranteed.

### Added

- Full T440 benchmark data through dimension 1024 with the paper's input
  corpora and protocol. The run passes all 600,000 verification checks and
  supports the current AUTO choices. Source distributions include the
  benchmark archives linked by the documentation.
- CI checks for quasilinear arithmetic counts and the complete source
  distribution to wheel to installed-package test path, including byte-for-byte
  verification of the bundled benchmark archives.

### Fixed

- Documentation matches scalar-comparison exceptions, NumPy return types,
  zero-copy layout rules, and the current arithmetic schedules. The
  nonrecursive-map addition-count argument is given in full, and the
  mathematics documentation follows the notation of the paper's v2.
- NumPy boolean scalars are rejected as dimensions, levels, and basis indices,
  matching Python booleans consistently across supported NumPy versions.
- README image and file links use absolute URLs on `git.tanuki-cd.com`, so the
  package description links to the canonical repository when rendered on PyPI.
- Scalar equality preserves the exact values of integers, decimals, fractions,
  and NumPy scalars instead of rounding comparison operands to binary64.
  Equal hashable scalars and `Element` values now remain interchangeable in
  dictionaries and sets. `ElementArray` uses the same comparison rules;
  supplying `__float__` alone does not imply numeric equality.
- Cariow-Cariowa batches return immediately when SIMD pairing processes every
  record, avoiding out-of-range tail pointers for minimally allocated padded
  batches. Multiplication arithmetic and the archived paper data are unchanged.
- The kernel generator's fixed-length `zip` traversals explicitly use
  `strict=True`, satisfying the configured lint checks without changing the
  generated kernels.
- CMake reconfigures when the canonical version changes, including builds
  with the benchmark disabled, keeping installed package metadata in sync.

## [1.0.0] - 2026-09-13

The first public release.

### Added

- C library `libfastcd`: direct, Cariow-Cariowa, and quasilinear
  Cayley-Dickson multiplication with benchmark-derived automatic selection,
  strided batch products with two-lane SIMD pairing, coordinate and structural
  operations, cross products, commutators, associators, indexed basis
  operations, and matrix-free operator commutators.
- Python package `pyfastcd`: `Algebra`, `Element`, `ElementArray`,
  `BasisProduct`, and `cd_element`, with NumPy ufunc, buffer, and DLPack
  interoperability and complete type stubs.
- Independent reference oracles for the C and Python test suites, and a
  reproducible benchmark driver that records source, executable, and corpus
  hashes with its results.
- Single quasilinear products above dimension 16 evaluate the two recursive
  calls of the top complex-kernel call in the two SIMD lanes and continue
  through the paired kernel, bitwise identical for finite results to the
  scalar and batched forms; the quasilinear workspace query grows
  accordingly. The `FASTCD_CC_DOUBLING=1` tuning option evaluates
  Cariow-Cariowa products through one doubling step with paired
  half-dimensional kernels, and `benchmarks/run_dedicated.sh` scripts a
  complete build, test, and benchmark run.
- Cariow-Cariowa multiplication is available through dimension 1024 via a
  table-driven kernel with the same operations as the generated kernels; it
  needs `2N` workspace doubles above dimension 64 and is not recommended
  there. The benchmark times it at every supported dimension by default;
  `--max-cc-dimension` restricts the timed range, and dimensions above the
  cap are marked "not timed" as opposed to "unavailable".
