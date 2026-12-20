# Benchmarks

fastCD multiplies with three algorithms, and the library chooses among them
automatically by dimension. Direct multiplication and the algorithm of Cariow
and Cariowa use a number of operations that grows with the square of the
dimension, while the quasilinear algorithm uses `O(N log N)` operations (see
[Multiplication algorithms](mathematics.md#multiplication-algorithms)), but a
smaller operation count does not by itself guarantee that an algorithm will be
faster at a certain dimension for a given implementation. On an actual CPU the
running time also depends on how the structure of an algorithm maps onto the
hardware: how regularly it reads memory, how much of its work can run in SIMD
registers, how much bookkeeping its recursion needs, and how large the fixed
cost of a call is compared with the arithmetic. An algorithm can therefore be
faster or slower at a given dimension than its operation count suggests, and the
only way to know which algorithm is fastest there is to time the implementations
themselves.

This project's benchmark does exactly this in order to justify the choices of
`AUTO`, the automatic selection, with reproducible data. It does not try to
prove that one algorithm is faster than another in general, for example that
quasilinear multiplication is faster than Cariow-Cariowa at some dimension for
all implementations on every machine; instead, it measures fastCD's
implementations as the library ships them, on one machine of each kind that the
library distinguishes, and asks which of them the library should call at each
dimension.

The benchmark also justifies a second choice, which concerns the arithmetic
underneath the products rather than the algorithms. Cayley-Dickson products over
finite fields need fast arithmetic in prime fields and their extensions, and
instead of relying for it on an external library such as FLINT (Fast Library for
Number Theory), a widely used C library for number theory and exact arithmetic,
fastCD uses a finite-field kernel developed for the project, because that kernel
was measured against FLINT and found to be significantly faster. The comparison
with FLINT on this page provides that evidence. Like the rest of the benchmark,
it does not try to show that fastCD's finite-field arithmetic is better than
FLINT's in general; it only explains why fastCD implements this arithmetic
itself instead of depending on an existing, mature library, with FLINT as the
example.

A third part of the benchmark looks outward instead of justifying a choice
inside the library. A program that needs Cayley-Dickson products can also use
other software for them, so the benchmark measures fastCD against two such
libraries, Kyosu, a C++ library, and hypercomplex, a Python package, on the same
operands. It reports where each is the faster, and the [stability
study](stability.md#accuracy-of-other-libraries) reports the rounding errors of
the three from the same run.

The measurements show that over the real numbers the quasilinear product is the
fastest from dimension 32 on, both in single products and in batches, and at
dimension 1024 it is 26 times faster than direct multiplication in single
products and 9 times faster in batches, while below dimension 32 the fastest
algorithm depends on the dimension, on whether the products are batched, and on
the processor. The SIMD kernels of the library make a product up to 5 times
faster than its scalar code on a processor with AVX-512, and they return the
same bits. Over the complex numbers and finite fields, the quasilinear product
is the fastest from dimension 8 on, and direct multiplication is the fastest at
dimension 2, with the two being close at dimension 4. Against two other
libraries that multiply Cayley-Dickson elements, fastCD is slower through
dimension 8 and faster from dimension 16 on, by 62 times at dimension 1024.
fastCD's finite-field arithmetic, finally, is faster than FLINT's in every field
and at every dimension measured, by factors of 2 to 7 for a single field
multiplication and of 2 to 465 for complete products from dimension 16 on.

The sections below describe what is measured and how the timings are made,
report the results for real coefficients, for the SIMD kernels, for other
processors, for the specialized octonion kernel, for complex coefficients and
finite fields, for fastCD's finite-field arithmetic against FLINT, for fused
sums of products, and for the comparison with other libraries, show how these
results set the automatic choices, and end with the limitations of the
measurements and with instructions for running the benchmark.

## What is measured

Not all of the three algorithms are available for every coefficient field. All
three are supported with real coefficients, with Cariow-Cariowa available over
the real numbers through dimension 1024, while complex and finite-field
coefficients have direct and quasilinear multiplication only. `AUTO` accordingly
makes four kinds of choice: one for real single products, one for real batches,
one for complex and finite-field products, and one for fused sums (see [Fused
sums of products](mathematics.md#fused-sums-of-products)). The two choices for
real products are made separately for x86, for Apple silicon, and for other
AArch64 targets, because the measurements rank the algorithms differently on
them.

Only the native calls of the C library are timed, with every input, output, and
workspace allocated beforehand, so that allocation, Python overhead, and the
verification of results stay outside the timers. The timings therefore show what
a program calling the C library pays for the arithmetic itself. The comparison
with other libraries is the one exception, since one of them is a Python
package, and it says where its times include the cost of a Python call.

Products are timed in two *modes*, which can rank the algorithms differently.
*Batch mode* makes one call for all the products of a pass over the inputs, and
the SIMD kernels of the library then compute several products at once, one in
each *lane* of a SIMD instruction: 2 with SSE2 or AArch64 SIMD, 4 with AVX2, and
8 with AVX-512 (see [SIMD kernels](c-api.md#calling-contract)). *Single mode*
makes one call per product, and since every call validates its arguments and
selects its kernel, which costs about 10 ns on the archived x86 host, that cost
dominates the time of a product below dimension 8. A single quasilinear product
from dimension 32 on also uses the lanes, for the recursive calls of its top
levels, and a single direct product from dimension 8 on runs code compiled for
the widest instruction set of the processor.

The benchmark consists of seven experiments, called *protocols*, each of which
answers one question. The driver `benchmarks/benchmark.py` runs the first four,
and the others have drivers of their own:

- **Real coefficients** (`real`): which of the three algorithms is the fastest
  in each mode at each dimension from 2 through 1024, and how does the
  specialized octonion kernel compare with them?
- **Complex coefficients and finite fields** (`domains`): where does quasilinear
  multiplication overtake direct multiplication over the complex numbers and
  over finite fields of odd characteristic?
- **Comparison with FLINT** (`flint`): is fastCD's finite-field arithmetic
  enough faster than FLINT's to justify implementing it in fastCD rather than
  depending on FLINT?
- **Fused sums** (`sums`): when is a fused sum, which computes
  `x_0 y_0 + ... + x_(P-1) y_(P-1)` without forming the products (see [Fused
  sums of products](mathematics.md#fused-sums-of-products)), faster than a batch
  of products followed by a sum, and which algorithm should it use?
- **SIMD kernels** (`benchmarks/simd.py`): how much faster than the scalar code
  are the kernels of each lane count, and do they return its bits?
- **Several machines** (`benchmarks/machines.py`): is the algorithm that the
  library selects the fastest on each of several processors, and do they
  compute the same products?
- **Other libraries** (`benchmarks/compare.py`): how do the speed and the
  rounding error of fastCD compare with those of other software for the same
  product?

## How timings are made

### Corpora and verification

Every protocol times a fixed *corpus*, a deterministic set of operand pairs for
each dimension and, where the protocol has them, for each field. The driver
generates the corpus with NumPy from a recorded seed, stores it for reuse, and
binds it to a manifest of its parameters and its hash, so that a run never times
inputs other than the ones it reports. Every product is also checked against an
independent implementation outside the timers, and a failed check is reported as
a failure, never as a timing; the result sections below name the reference that
each protocol uses.

### Observations, blocks, and tasks

An *observation* times complete passes over the corpus: after two untimed warmup
passes, the runner calibrates the number of passes so that the observation lasts
at least 20 ms, and divides the elapsed time by the number of products. A *task*
is one thing being timed, such as one algorithm in one mode, or one library in
the comparison with FLINT, and a *cell* is one dimension, together with one
field or one sample size where the protocol has them.

Each cell is timed in a run of *blocks*, 24 by default, and each block takes one
observation of every task. The order of the tasks rotates from block to block,
so that each task holds each position equally often, and every ratio between two
tasks is formed within a block, so that a slow change in the state of the host,
such as a drift in clock frequency, affects both sides of the ratio.

### Code and stack placement

A timing can also depend on where the runner's code and stack happen to lie in
memory, which has nothing to do with the arithmetic being measured, and the
runners are built so that placement does not decide the results. The real
protocol starts a new runner process for every observation, which gives each
observation its own placement in memory. The other protocols run all the blocks
of a cell in one process and instead give each block its own stack offset,
spread evenly in 16-byte steps over a 4 KB page, because some finite-field
kernels run markedly slower at a few stack positions, and one position shared by
a whole cell would shift all of its observations together.

Code placement matters in a second way on the archived processor. On
Skylake-family processors from Intel, a jump instruction that crosses or ends on
a 32-byte boundary runs markedly slower (Intel's JCC erratum), so an unrelated
edit to a runner could move a timing loop onto such a boundary and change its
timings. Where the compiler supports it, CMake therefore builds the four runners
with `-mbranches-within-32B-boundaries`, which pads their code so that no branch
lies across such a boundary, while the library itself is built as it ships; the
build record lists the option as `runner_options`.

### Statistics

A time is the mean over the blocks, in nanoseconds per product, with a two-sided
95% Student-t interval whose degrees of freedom are capped at 30. A ratio is the
geometric mean of the per-block ratios, with its own 95% interval, and each
table below states which side a ratio above 1 favors. The *fastest mean* of a
real cell names the algorithm with the lowest mean, or a tie when the interval
of the paired ratio between the two lowest means contains 1.

What an interval covers depends on the protocol, since it describes only the
variation between the blocks of one run. In the real protocol every observation
has its own process, so the interval covers differences between processes as
well. In the other protocols a cell keeps one process, and with it one placement
in physical memory, which affects cache behavior once the data of a cell no
longer fit in the per-core L2 cache: in repeated runs on the archived host,
individual finite-field cells from dimension 64 upward differed by up to 17%,
and direct/quasilinear ratios by up to 8%, more than their intervals suggest.

## The archived runs

The results on this page come from runs on three machines on 2026-12-19 and
2026-12-20, archived with their commands, builds, and logs:

| Archive | Machine | Compiler | Commit |
| --- | --- | --- | --- |
| [`t440-20261219`](../benchmark-results/t440-20261219/README.md) | Dell PowerEdge T440, Intel Xeon Gold 6148 (x86, AVX-512), Linux | GCC 16.2.1 | `8a80c74` |
| [`arm-20261219`](../benchmark-results/arm-20261219/README.md) | Cortex-X925 (AArch64), Linux | GCC 13.3.0 and Clang 18.1.3 | `8a80c74` |
| [`mac-20261219`](../benchmark-results/mac-20261219/README.md) | Apple M1 (AArch64) in a virtual machine, macOS | Apple clang 21.0.0 | `8929276` |

The x86 machine is the reference: unless a section names another machine, its
numbers come from the T440, a Skylake-family server that is shared with other
work, on which no frequency governor, turbo, or SMT settings were changed, but
on which each protocol ran pinned to one logical CPU. The library was built by
CMake in its Release configuration
(`-O3 -DNDEBUG -fno-fast-math -ffp-contract=off`), and the domains protocol used
1,000 operand pairs per cell instead of the default 10,000, which keeps its run
time to an hour rather than a day.

The two commits differ in the algorithms that `AUTO` selects on Apple silicon,
which were set from the first run on the Mac and measured again afterwards, and
in the driver of the comparison with other libraries. The code of the library
on x86 and on other AArch64 targets is the same in both: the compiled library is
identical byte for byte on x86, and the machine code and data of the selection
are identical on AArch64 Linux.

The released source differs from the measured commits in two places, neither of
which a protocol on this page times. Builds without SIMD kernels received their
own rule for batches, in code that builds with kernels do not compile (see [How
the results set the defaults](#how-the-results-set-the-defaults)). And the
complex code changed: the alternating product and the commutator over C, which
lost accuracy when the scalar parts of their operands were much larger than the
imaginary parts, now multiply copies of their operands with those parts set to
zero. In the released x86 library every object file except that of the complex
code is identical byte for byte to the measured one, and within the complex code
the product, its batch function, and the kernels they call are identical
instruction for instruction, the differences being confined to the function that
applies the other operations and to the workspace query. A single complex
product passes through that function, so the complex timings were repeated on
the T440 with the measured and the released library side by side: the two agreed
within 1% at every dimension from 16 on and within the noise of the host, about
5%, below it. The results of the T440 and of the Cortex-X925 therefore describe
the released source, and the complex results on this page are those of the
measured commit.

Two parts of the page do not come from these runs. The comparison with FLINT
was not repeated for this release, since the finite-field arithmetic did not
change, and its section still reports the run of 2026-11-20 in
[`t440-20261120`](../benchmark-results/t440-20261120/README.md), measured from
commit `93c9bd8`. And the T440 was under load from other jobs during part of
2026-12-19, so its real protocol was repeated on a quiet host the next day and
the earlier runs were discarded, while the comparison with other libraries,
which ran under that load, has intervals of about 6% of its means, wider than
the rest; [Limitations](#limitations) says what follows from that.

Every check of the runs passed: every real, complex, and finite-field product
against its independent reference, every lane count against the scalar code,
and every agreement check of the fused sums. Every JSON file records the hash of
each source file that it measured.

## Real coefficients

The real protocol times the three algorithms in both modes on 10,000 operand
pairs at each dimension, with independent uniform coordinates scaled to give
norms between 0.5 and 2, and in the first block it checks every product against
an independent binary64 implementation of the defining recursion. A product
passes when every coordinate lies within `128 * DBL_EPSILON * N * ||x||_2 *
||y||_2` of the reference, a bound on the disagreement between two
floating-point evaluations rather than on the error against the exact product.
The tables give the mean time per product with its 95% interval, the fastest
mean as defined in [Statistics](#statistics), and the algorithm that `AUTO`
selects for the mode on x86.

**Batch products** (ns per product)

| N | Direct | Cariow-Cariowa | Quasilinear | Fastest | Selected |
|---:|:---|:---|:---|:---|:---|
| 2 | 0.59 [0.57, 0.61] | 0.76 [0.73, 0.79] | 0.62 [0.59, 0.65] | direct | quasilinear |
| 4 | 2.14 [2.05, 2.23] | 2.49 [2.40, 2.57] | 2.14 [2.07, 2.21] | tie (quasilinear, direct) | quasilinear |
| 8 | 8.44 [8.19, 8.69] | 8.19 [8.00, 8.37] | 8.32 [8.12, 8.52] | tie (Cariow-Cariowa, quasilinear) | direct |
| 16 | 26.72 [25.77, 27.67] | 21.95 [21.14, 22.75] | 21.73 [20.91, 22.55] | tie (quasilinear, Cariow-Cariowa) | Cariow-Cariowa |
| 32 | 96.35 [93.03, 99.67] | 88.72 [84.81, 92.63] | 68.40 [66.57, 70.23] | quasilinear | quasilinear |
| 64 | 348.89 [337.19, 360.59] | 382.63 [369.65, 395.61] | 185.86 [179.86, 191.87] | quasilinear | quasilinear |
| 128 | 1281.62 [1240.69, 1322.55] | 1634.00 [1567.34, 1700.65] | 510.05 [496.20, 523.89] | quasilinear | quasilinear |
| 256 | 4951.55 [4728.43, 5174.67] | 9825.91 [9512.44, 10139.38] | 1525.65 [1479.28, 1572.01] | quasilinear | quasilinear |
| 512 | 17699.84 [17169.89, 18229.80] | 68780.96 [68167.67, 69394.25] | 3454.89 [3353.72, 3556.06] | quasilinear | quasilinear |
| 1024 | 69806.27 [67909.15, 71703.39] | 424931.24 [420764.23, 429098.24] | 7667.99 [7461.26, 7874.73] | quasilinear | quasilinear |

**Single products** (ns per product)

| N | Direct | Cariow-Cariowa | Quasilinear | Fastest | Selected |
|---:|:---|:---|:---|:---|:---|
| 2 | 10.36 [10.26, 10.46] | 13.70 [13.45, 13.95] | 11.47 [11.30, 11.63] | direct | direct |
| 4 | 12.49 [12.28, 12.69] | 17.23 [16.83, 17.63] | 14.12 [13.96, 14.27] | direct | direct |
| 8 | 23.46 [22.81, 24.11] | 35.82 [35.24, 36.40] | 33.52 [33.12, 33.92] | direct | direct |
| 16 | 44.04 [42.64, 45.43] | 114.71 [113.56, 115.87] | 97.97 [96.88, 99.05] | direct | direct |
| 32 | 207.93 [200.02, 215.84] | 445.77 [435.79, 455.75] | 170.69 [167.44, 173.94] | quasilinear | quasilinear |
| 64 | 801.39 [768.54, 834.25] | 1951.11 [1927.61, 1974.62] | 344.90 [335.05, 354.75] | quasilinear | quasilinear |
| 128 | 3096.41 [3008.12, 3184.71] | 7759.46 [7642.51, 7876.40] | 585.97 [562.02, 609.93] | quasilinear | quasilinear |
| 256 | 12260.72 [11918.27, 12603.18] | 28286.48 [28029.95, 28543.01] | 1536.35 [1476.66, 1596.03] | quasilinear | quasilinear |
| 512 | 49507.29 [48289.79, 50724.79] | 110368.68 [109402.51, 111334.85] | 3547.62 [3427.63, 3667.62] | quasilinear | quasilinear |
| 1024 | 200426.51 [196327.30, 204525.71] | 431100.81 [425755.78, 436445.84] | 7687.07 [7462.62, 7911.52] | quasilinear | quasilinear |

**Small dimensions.** Below dimension 32 the fixed costs of a call decide the
ranking, and since these costs differ between the modes, so do the rankings. In
single mode every product pays for its call, which at dimension 2 makes a
single product take 17 times as long as one product of a batch, and among single
products direct multiplication is the fastest at every dimension from 2 through
16. In batch mode, where the cost of the call is shared by all the products,
the three algorithms are close to one another: at dimensions 4, 8, and 16 the
two lowest means are within each other's intervals, and at dimension 2 direct
multiplication is 5% ahead of the quasilinear product with an interval that
reaches down to a tie.

**From dimension 32.** From dimension 32 on, the quasilinear product is the
fastest in both modes, and its lead over direct multiplication grows with the
dimension. In single products it is 1.2 times faster at dimension 32, 8 times at
256, and 26 times at 1024, and in batches, where the kernels of direct
multiplication gain more from the lanes, 1.4 times at 32, 3.3 times at 256, and
9 times at 1024.

**Single products and batches.** A batch is faster per product than a loop of
single calls through dimension 64, by 17 times at dimension 2, 2.8 times at 8,
and 1.9 times at 64, because below that dimension a batch fills the lanes with
whole products while a single product can use them only for its own recursion.
From dimension 128 on, where a single quasilinear product fills the lanes
itself, the two modes take the same time.

**Operation counts are not running time.** Cariow-Cariowa shows most clearly
that operation counts alone do not decide running time. At dimensions 128
through 1024 it needs only 0.51 to 0.58 times the
[operations](mathematics.md#operation-counts) of direct multiplication, yet its
single products are 2.1 to 2.6 times slower than direct from dimension 16 on,
and its batches are slower from dimension 64, by 1.3 times at 128 and 6 times at
1024. The reason lies in its structure on the hardware: through dimension 64 it
runs generated straight-line kernels, and at dimensions 16 and 32 its batches
are faster than those of direct multiplication, but above 64 it runs a
table-driven
kernel whose sign corrections need index lookups and gathered loads, which gain
less from the lanes as the dimension grows and nothing at 1024.

## SIMD kernels

The timings above were made with the kernels of 8 lanes, which the library
selects on a processor with AVX-512, and a program on another processor runs
other kernels. The SIMD protocol therefore measures each lane count that a
processor supports against the scalar code, on the same operands and in the same
process, and checks outside the timers that every lane count returns the bits of
the scalar code. On the T440 it compared 1, 2, 4, and 8 lanes at dimensions 16
through 4096, and every comparison of results was identical bit for bit.

Each cell of the following table divides the scalar time by the time of a lane
count, so a value above 1 means that the kernels were the faster:

| Operation | N | Scalar, ns | 2 lanes | 4 lanes | 8 lanes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Batch of quasilinear products | 16 | 84.0 | 1.70 | 3.20 | 4.74 |
| | 64 | 697.6 | 1.72 | 3.06 | 4.24 |
| | 256 | 3,944 | 1.57 | 2.45 | 3.14 |
| | 1024 | 20,565 | 1.49 | 2.14 | 3.03 |
| Single quasilinear product | 32 | 303.1 | 1.46 | 1.74 | 1.74 |
| | 128 | 1,710 | 1.58 | 2.31 | 2.95 |
| | 1024 | 20,465 | 1.50 | 2.10 | 2.89 |
| Batch of direct products | 16 | 56.8 | 1.00 | 1.44 | 2.43 |
| | 256 | 17,849 | 0.96 | 1.80 | 3.47 |
| | 1024 | 280,931 | 0.98 | 1.84 | 3.74 |
| Batch of quasilinear products over C | 16 | 298.0 | 1.95 | 3.42 | 5.28 |
| | 1024 | 50,001 | 1.48 | 2.32 | 3.19 |

**What the lanes gain.** With 8 lanes a batch of quasilinear products is 4.7
times as fast as the scalar code at dimension 16 and 3 times as fast from
dimension 256 on, where the data of a batch no longer fit the cache and memory
limits the gain. A single quasilinear product gains nothing at dimension 16,
which has no single-product kernel, 1.7 times at dimension 32, and about 3 times
from dimension 128, the first at which its recursion fills 8 lanes. Batches of
direct products gain nothing from 2 lanes on x86, because the compiler already
vectorizes the scalar leaves of direct multiplication, and 3.5 times from 8.

**Whole builds.** The real protocol was also run on three further builds of the
same source, limited to 4 lanes, to 2 lanes, and to the scalar code, and on the
previous release. The table gives the time of the algorithm that `AUTO` selects
in each, in ns per product:

| N | Mode | Scalar | 2 lanes | 4 lanes | 8 lanes | 1.5.1 | 1.5.1 / 8 lanes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | batch | 1.35 | 1.03 | 0.86 | 0.62 | 1.04 | 1.68 |
| 8 | batch | 12.49 | 12.37 | 9.32 | 8.44 | 12.85 | 1.52 |
| 16 | batch | 65.42 | 52.00 | 29.60 | 21.95 | 51.84 | 2.36 |
| 64 | batch | 704.0 | 416.9 | 265.7 | 185.9 | 499.6 | 2.69 |
| 256 | batch | 4,315 | 2,867 | 1,924 | 1,526 | 3,138 | 2.06 |
| 1024 | batch | 20,580 | 14,400 | 10,440 | 7,668 | 16,800 | 2.19 |
| 2 | single | 11.99 | 10.47 | 10.54 | 10.36 | 15.56 | 1.50 |
| 8 | single | 25.46 | 25.31 | 24.23 | 23.46 | 28.84 | 1.23 |
| 16 | single | 80.61 | 72.79 | 48.16 | 44.04 | 79.91 | 1.81 |
| 64 | single | 722.7 | 461.4 | 348.9 | 344.9 | 557.4 | 1.62 |
| 256 | single | 4,417 | 2,922 | 1,955 | 1,536 | 3,328 | 2.17 |
| 1024 | single | 20,930 | 14,810 | 10,060 | 7,687 | 16,700 | 2.17 |

Release 1.5.1 had kernels of 2 lanes at dimensions 16 through 512 and none
elsewhere, so against it the release gains 1.5 to 2.8 times in batches and 1.2
to 2.3 times in single products on this processor, at every dimension. The
results of every named algorithm are the same bits in both releases, as the
[stability study](stability.md#agreement-with-the-previous-release) checks.

## Other processors

The choices of `AUTO` are worth having only if they are the fastest on the
processors that run the library, not on one of them, so the real and SIMD
protocols were also run on two AArch64 machines, a Cortex-X925 under Linux and
an Apple M1 under macOS, both with kernels of 2 lanes. The report
[`machines-20261219`](../benchmark-results/machines-20261219/machines.md) puts
the three machines side by side, and the following table names the algorithm
with the lowest mean on each below dimension 32, where a tie means that the
interval of the ratio between the two lowest means contains 1:

| N | Mode | Xeon Gold 6148 | Cortex-X925 | Apple M1 |
| ---: | --- | --- | --- | --- |
| 2 | batch | direct | direct | direct |
| 4 | batch | tie (quasilinear, direct) | direct | direct |
| 8 | batch | tie (Cariow-Cariowa, quasilinear) | direct | tie (direct, quasilinear) |
| 16 | batch | tie (quasilinear, Cariow-Cariowa) | Cariow-Cariowa | quasilinear |
| 2 | single | direct | tie (Cariow-Cariowa, quasilinear) | Cariow-Cariowa |
| 4 | single | direct | direct | quasilinear |
| 8 | single | direct | tie (direct, quasilinear) | quasilinear |
| 16 | single | direct | direct | quasilinear |

**From dimension 32** the quasilinear product is the fastest on all three
machines in both modes, and at dimension 1024 it is 24 times faster than direct
multiplication in single products on the Cortex-X925 and 29 times on the M1.

**Below dimension 32** the machines disagree. On the Cortex-X925, direct
multiplication is the fastest single product at dimensions 4, 8, and 16, as on
x86, while on the M1 the quasilinear product is faster there by 3% to 17%. In
batches the two AArch64 machines agree with each other at dimensions 2, 4, and
8, where direct multiplication leads, and differ at 16.

**Agreement of results.** The SIMD protocol reports a digest of the scalar
results of each operation at each dimension, which depends only on the operands
and the arithmetic. The x86 build and both builds on the Cortex-X925 report the
same digests in all 59 cells, so the three computed the same products bit for
bit, and the M1 reports the same in 58 of them. The one that differs is the
batch under `AUTO` at dimension 16, where the M1 runs a different algorithm.

## Specialized kernels

Besides the three algorithms, the library has a kernel for the octonions alone,
`FASTCD_ALGORITHM_OCTONION_RANK44`, which uses 44 multiplications of
coefficients where direct multiplication uses 64 (see [The octonion kernel of
rank 44](mathematics.md#the-octonion-kernel-of-rank-44)). Fewer multiplications
do not by themselves make it faster, for the reason this page began with, so the
real protocol times it at dimension 8 against the algorithm that `AUTO` selects
there. Each cell divides the time of the kernel by the time of that algorithm,
so a value below 1 means that the kernel was the faster:

| Machine and kernels | Batch | Single |
| --- | ---: | ---: |
| Xeon Gold 6148, 8 lanes | 0.96 | 0.87 |
| Xeon Gold 6148, 4 lanes | 0.90 | 1.08 |
| Xeon Gold 6148, 2 lanes | 0.90 | 1.07 |
| Xeon Gold 6148, scalar code | 0.89 | 1.12 |
| Cortex-X925, 2 lanes | 0.93 | 0.95 |
| Apple M1, 2 lanes | 0.92 | 0.96 |

In batches the kernel is 4% to 11% faster than the selected algorithm on every
machine and with every lane count. In single products it is faster on the two
AArch64 machines and with AVX-512, by 4% to 13%, and 7% to 12% slower on x86
with fewer lanes, where the compiler vectorizes the regular loops of direct
multiplication better than the irregular sums of the kernel.

The kernel is therefore not selected by `AUTO`: its advantage is small, it is
not an advantage on every processor, and its results differ from those of the
selected algorithm in the last bits, which would change the results of existing
programs at dimension 8 for a gain of a few percent. A program that multiplies
many octonions on a processor where the kernel is the faster selects it by name.

## Complex coefficients and finite fields

Over the complex numbers and finite fields the choice is only between direct and
quasilinear multiplication, but where the quasilinear product overtakes direct
multiplication cannot be read off from the real results, because an operation on
complex or finite-field coefficients costs differently from an operation on real
ones, and finite-field operations cost differently in every field. The domains
protocol therefore compares the two algorithms over the complex numbers and over
nine finite fields: the prime fields F_3, F_5, F_13, F_65521, and F_2147483647,
and the extension fields F_(3^5), F_(5^2), F_(13^5), and F_(65521^2). A
finite-field coefficient is stored as `deg` residues in the polynomial basis of
a deterministic irreducible polynomial, which the run records, and every pair is
verified before timing, finite-field products against independent schoolbook
polynomial arithmetic and complex products against long-double arithmetic with a
norm-scaled tolerance.

The first table gives, for single products, the paired ratio of the direct time
to the quasilinear time, so that a ratio above 1 favors quasilinear
multiplication, and an asterisk marks a ratio whose 95% interval contains 1:

| Field | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 | N = 128 | N = 256 | N = 512 | N = 1024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F_3 | 0.70 | 0.91 | 1.53 | 1.55 | 2.04 | 2.29 | 2.19 | 2.75 | 7.21 | 17.41 |
| F_5 | 0.70 | 0.92 | 1.49 | 1.52 | 2.08 | 1.98 | 2.17 | 6.50 | 17.17 | 33.20 |
| F_13 | 0.72 | 0.91 | 1.40 | 1.54 | 2.03 | 2.32 | 2.74 | 7.16 | 17.68 | 35.15 |
| F_65521 | 0.70 | 0.92 | 1.41 | 1.52 | 2.06 | 2.25 | 5.21 | 10.15 | 19.37 | 34.56 |
| F_2147483647 | 0.71 | 0.91 | 1.37 | 1.52 | 2.08 | 2.08 | 5.36 | 10.17 | 18.56 | 36.10 |
| F_(3^5) | 0.96 | 0.98 | 1.13 | 1.08 | 1.03* | 0.98* | 1.13 | 2.22 | 4.35 | 8.32 |
| F_(5^2) | 0.90 | 1.02 | 1.18 | 1.27 | 1.85 | 4.06 | 8.43 | 15.46 | 28.61 | 49.07 |
| F_(13^5) | 0.97 | 0.99* | 1.10 | 1.23 | 3.06 | 6.28 | 12.59 | 21.94 | 39.69 | 69.65 |
| F_(65521^2) | 0.93 | 1.06 | 1.18 | 1.07 | 1.96 | 3.95 | 7.58 | 14.03 | 25.54 | 43.51 |
| C | 0.83 | 1.04* | 1.20 | 3.21 | 6.53 | 14.91 | 28.09 | 47.74 | 74.58 | 119.91 |

The second table gives the time of a single quasilinear product, in nanoseconds:

| Field | N = 16 | N = 64 | N = 256 | N = 1024 |
| --- | ---: | ---: | ---: | ---: |
| F_3 | 307.6 | 761.1 | 961.4 | 2301.1 |
| F_5 | 295.5 | 969.9 | 1305.1 | 3796.1 |
| F_13 | 308.4 | 792.7 | 1476.8 | 4963.3 |
| F_65521 | 309.6 | 877.7 | 2899.1 | 14439.3 |
| F_2147483647 | 308.0 | 933.8 | 2965.7 | 13350.9 |
| F_(3^5) | 1014.8 | 1702.6 | 5229.6 | 19345.7 |
| F_(5^2) | 581.1 | 1985.4 | 7334.5 | 37402.1 |
| F_(13^5) | 3334.8 | 4592.7 | 20506.7 | 101068.7 |
| F_(65521^2) | 1309.4 | 2860.6 | 12261.2 | 61980.0 |
| C | 167.1 | 556.9 | 2805.7 | 18236.7 |

**Crossover.** Direct multiplication is faster at dimension 2 in every cell
except batches over C, where the two tie. At dimension 4 the picture is mixed:
direct multiplication is faster over the five prime fields, the two tie over
F_(13^5) and over C, they are within 2% of each other over F_(3^5), and
quasilinear multiplication is 2% to 6% faster over F_(5^2) and F_(65521^2). From
dimension 8 on, quasilinear multiplication is faster in every cell except ties
over F_(3^5) at dimensions 32 and 64.

**Why the gains differ between fields.** At dimension 1024 the quasilinear
product is between 8.3 times (F_(3^5)) and 70 times (F_(13^5)) faster than
direct multiplication over the finite fields. The spread comes from the
coefficient arithmetic, whose polynomial multiplications, reductions, and
changes of representation cost different amounts at each characteristic and
degree, so that the operation counts of
[mathematics.md](mathematics.md#operation-counts), which count field
operations, do not translate into the same speedup in every field.

**Complex coefficients.** Over C the quasilinear product has SIMD kernels from
dimension 16 on and direct multiplication has none there, so the ratio jumps
from 1.2 at dimension 8 to 3.2 at dimension 16 and reaches 120 at 1024. A batch
gains more than a single product at the dimensions where it can put whole
products in the lanes: one quasilinear product of a batch takes 56 ns at
dimension 16 against 167 ns alone, and 201 ns against 340 ns at dimension 32,
while from dimension 128 on the two take the same time. Below dimension 16 a
single complex product costs several times one product of a batch, 44 ns against
3 ns at dimension 2, because the kernels of those dimensions serve batches only.

**Batches and single products over finite fields.** Over the finite fields,
from dimension 16 on, the batch and single times of each algorithm differ by at
most 8%, so the tables of single products also describe batches. The archive's
`domains.md` gives both modes at every dimension, with the confidence intervals.

## Comparison with FLINT

The results of this section are those of the run of 2026-11-20, from commit
`93c9bd8`, the source of fastCD 1.5.0. The protocol was not run again for this
release, whose changes do not touch the finite-field arithmetic, and the
`domains` results above, which use that arithmetic, agree with those of the
earlier run.

This comparison provides the evidence for the second choice described in the
introduction: that fastCD implements its own finite-field arithmetic instead of
depending on FLINT, the C library for number theory and exact arithmetic that it
would otherwise use for prime fields and their extensions. The comparison of
fastCD's algorithms in the previous section cannot provide this evidence,
because all of them run on that same arithmetic, so this protocol times fastCD's
arithmetic against FLINT's directly. As in the rest of the benchmark, the
question is narrow: whether the arithmetic developed for fastCD is fast enough
to justify itself, not whether it is faster than FLINT's in general.

FLINT has no Cayley-Dickson multiplication, so the comparison measures the
arithmetic underneath it, in two workloads. The *scalar workload* times one
field multiplication, `fastcd_ff_field_mul` against FLINT's `nmod_mul` for prime
fields or `fq_nmod_mul` for extension fields, and so isolates the coefficient
arithmetic. The *CD workload* times one complete product: fastCD's quasilinear
product against the same quasilinear schedule (`benchmarks/flint_schedule.h`)
evaluated with FLINT's field operations, so that both sides perform the same
algorithm with the same basis convention and the same defining polynomial, and
the ratio compares their coefficient arithmetic, not two algorithms.

Both implementations receive identical canonical operands, and the extension
fields use FLINT's polynomial-basis representation `fq_nmod`, not Zech
logarithms. Conversion to FLINT objects, the construction of contexts, corpus
input and output, allocation, warmup, and verification are outside the timers,
while the work inside FLINT's arithmetic routines is inside them, and FLINT is
restricted to one thread. Each observation replays the full corpus with a pass
count common to both implementations, calibrated so that even the faster one
reaches the 20 ms target, and the two alternate their positions across the 24
paired blocks. An independent schoolbook implementation checks every pair before
timing and every final timed output afterwards. Besides the nine fields of the
domains protocol, the comparison includes three fields of degree 12, F_(3^12),
F_(13^12), and F_(2147483647^12), and FLINT is version 3.6.0. The ratios are
paired geometric means of the FLINT time over the fastCD time, so a ratio above
1 favors fastCD.

**Scalar field multiplication** (ns per product)

| Field | fastCD | FLINT | FLINT/fastCD [95% CI] |
| --- | ---: | ---: | --- |
| F_3 | 1.97 | 6.88 | 3.50 [3.44, 3.56] |
| F_5 | 1.95 | 6.88 | 3.54 [3.49, 3.58] |
| F_13 | 1.92 | 6.79 | 3.53 [3.49, 3.58] |
| F_(3^5) | 52.90 | 151.49 | 2.86 [2.83, 2.89] |
| F_(5^2) | 9.79 | 60.89 | 6.22 [6.12, 6.32] |
| F_(13^5) | 60.02 | 252.10 | 4.20 [4.15, 4.25] |
| F_65521 | 1.91 | 6.79 | 3.55 [3.50, 3.60] |
| F_(65521^2) | 9.94 | 69.75 | 7.02 [6.90, 7.14] |
| F_2147483647 | 1.99 | 6.95 | 3.49 [3.46, 3.52] |
| F_(3^12) | 256.75 | 605.46 | 2.36 [2.33, 2.38] |
| F_(13^12) | 333.59 | 655.09 | 1.96 [1.95, 1.98] |
| F_(2147483647^12) | 345.47 | 1274.63 | 3.69 [3.63, 3.75] |

**Complete CD multiplication:** fastCD ns / FLINT ns (FLINT/fastCD)

| Field | N = 16 | N = 64 | N = 256 | N = 1024 |
| --- | ---: | ---: | ---: | ---: |
| F_3 | 303 / 2304 (7.6x) | 786 / 17361 (22.2x) | 887 / 103072 (116x) | 2246 / 545555 (243x) |
| F_5 | 299 / 2471 (8.3x) | 796 / 18553 (23.4x) | 1182 / 108894 (92.2x) | 3849 / 576029 (150x) |
| F_13 | 296 / 2567 (8.7x) | 751 / 19130 (25.6x) | 1483 / 113451 (76.7x) | 5004 / 600521 (120x) |
| F_(3^5) | 1029 / 37610 (36.6x) | 1688 / 276146 (164x) | 5628 / 1614466 (288x) | 18632 / 8654929 (465x) |
| F_(5^2) | 562 / 17677 (31.5x) | 1841 / 133960 (72.9x) | 7191 / 797087 (111x) | 37879 / 4215793 (112x) |
| F_(13^5) | 3524 / 51723 (14.8x) | 4448 / 371973 (83.7x) | 20086 / 2195058 (110x) | 93398 / 11414018 (122x) |
| F_65521 | 303 / 2576 (8.5x) | 787 / 19267 (24.6x) | 2547 / 113299 (44.6x) | 12292 / 601869 (49.2x) |
| F_(65521^2) | 1266 / 18949 (15.0x) | 2831 / 129650 (46.1x) | 11412 / 760777 (67.1x) | 55952 / 4096556 (73.4x) |
| F_2147483647 | 300 / 2620 (8.7x) | 791 / 19541 (24.7x) | 2736 / 115812 (42.5x) | 12658 / 613825 (48.6x) |
| F_(3^12) | 4733 / 122398 (25.9x) | 4794 / 876796 (183x) | 17578 / 5104046 (291x) | 72578 / 26821623 (370x) |
| F_(13^12) | 60584 / 127766 (2.1x) | 43241 / 921304 (21.3x) | 96070 / 5211185 (54.3x) | 354900 / 27519067 (77.6x) |
| F_(2147483647^12) | 14639 / 237063 (16.3x) | 29288 / 1694677 (58.0x) | 100696 / 9885669 (98.5x) | 460726 / 52064812 (113x) |

Both workloads favor fastCD's arithmetic in every field and at every dimension
measured, which is the evidence for implementing that arithmetic in fastCD: its
scalar multiplication is between 1.96 and 7.02 times as fast as FLINT's in these
fields, and its complete products are between 2.1 and 465 times as fast at the
dimensions shown, with the ratio growing with the dimension in every field. The
complete products gain more than the scalar multiplications because they also
include fastCD's specialization by degree, its SIMD packing of coefficients, and
the field-specific maps that split extension-field products into prime-field
products, as well as differences in data layout and fastCD's validation of
buffers, so the CD ratios do not isolate the contribution of scalar
multiplication. The `flint.md` of that archive gives every dimension and the
confidence intervals of the CD cells.

## Fused sums

Many computations need the sum of the products of many pairs of elements rather
than the products themselves, a covariance of samples of elements being one
example. Computed as a batch of products followed by a sum, such a sum stores
every product and spends the output additions of the multiplication algorithm
once for every product, whereas a fused sum accumulates the multiplications of
the algorithm over all the pairs and spends its output additions only once (see
[Fused sums of products](mathematics.md#fused-sums-of-products)). The sums
protocol measures how much time this saves, which algorithm a fused sum should
use at each dimension, and how a fused sum compares with a matrix product of the
cross moments of the samples, another way to obtain the same sum with a
general-purpose linear-algebra library.

The sums protocol cuts a corpus of standard normal real-coefficient elements
into *samples* of a given size and times four ways of computing the sum of the
products of each sample:

- **Products:** `fastcd_mul_batch_f64` on the sample, followed by a sum over the
  products, which is what a program without the fused sums would call.
- **Elements:** `fastcd_mul_sum_f64`, the fused sum of the elements as stored,
  one element after another.
- **Planes:** `fastcd_mul_sum_planes_f64`, the same fused sum of elements stored
  as coordinate planes, in which each coordinate of the sample is one contiguous
  row.
- **Matrix product:** the matrix of real cross moments
  `G[i][j] = sum_p x_p[i] y_p[j]`, computed by one `dgemm`, and contracted with
  the basis signs. fastCD contains no matrix product, so the runner loads
  `cblas_dgemm` at run time from a shared BLAS library, in the archived run
  Intel MKL 2026.2.1 with one thread.

Times are per element. A cell has 8,192 elements in samples of 64, 1,024, or
4,096 elements and is timed in 60 blocks. The first sample of every cell is
verified against a long-double contraction of the cross moments, every sample
must give the same sum in every task within a norm-scaled bound, and the planes
must return the same bits as the elements wherever both run the same algorithm.
The following table gives the means with the AVX-512 kernel for samples of 1,024
elements, where the planes use the algorithm that `AUTO` selects, and each ratio
divides the time of the first task by that of the second, so a ratio above 1
favors the second:

| N | Products | Elements | Planes | `dgemm` | Products/elements | `dgemm`/elements | `dgemm`/planes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3.80 | 2.43 | 0.61 | 1.50 | 1.56 | 0.62 | 2.46 |
| 4 | 5.14 | 2.41 | 1.33 | 2.07 | 2.13 | 0.86 | 1.56 |
| 8 | 10.76 | 5.32 | 3.41 | 3.27 | 2.02 | 0.61 | 0.96 |
| 16 | 25.54 | 17.77 | 16.21 | 14.17 | 1.43 | 0.80 | 0.88 |
| 32 | 73.81 | 45.24 | 41.80 | 48.83 | 1.63 | 1.08 | 1.17 |
| 64 | 202.61 | 110.90 | 109.83 | 160.00 | 1.83 | 1.45 | 1.45 |
| 128 | 538.00 | 268.38 | 350.49 | 680.65 | 2.01 | 2.53 | 1.93 |
| 256 | 1420.15 | 671.28 | 1085.55 | 2134.84 | 2.11 | 3.18 | 1.96 |
| 512 | 3708.33 | 1847.41 | 2717.88 | 8400.94 | 2.00 | 4.54 | 3.08 |
| 1024 | 8535.00 | 5167.37 | 6671.56 | 30320.98 | 1.65 | 5.86 | 4.53 |

**Against a batch of products.** With the AVX-512 kernel the fused sum of
elements is between 1.3 and 2.4 times as fast as a batch of products followed by
a sum, at every dimension and with all three sample sizes. The margin is smaller
than before the batches of products had kernels of 8 lanes, since the fused sum
is now compared with a faster alternative.

**Against the matrix product.** With samples of 1,024 or 4,096 elements, the
fused sum of elements is slower than the matrix product at dimensions 2 through
16, while with samples of 64 elements it is faster at dimensions 2, 4, and 8 and
within 8% at 16. From dimension 32 on it is faster with every sample size: 1.1
to 1.3 times at dimension 32, 1.5 to 1.8 times at 64, and 5.8 to 8.3 times at
1024.

**Layouts.** Through dimension 64 the planes are as fast as the elements or
faster, by 4 times at dimension 2, since the kernels must first rewrite elements
into planes, but from dimension 128 on, with samples of 1,024 or 4,096 elements,
they are slower by up to 1.6 times, because with 8,192 elements per cell the
rows of a sample lie on separate pages, while the elements are read as one
stream. With a single sample of 1,024 elements, which keeps the operands in
cache through dimension 32, the two layouts are within 7% of each other from
dimension 128 through 512, and the planes take 15% longer at 1024
(`sums-one-sample.md` in the archive).

**Kernels.** The library chooses the kernel of the fused sums at run time, by
the features of the processor, so the speed of a fused sum depends on the
processor. With the AVX2 kernel the fused sum of elements ranges from 1.6 times
as fast as a batch of products to 1.25 times slower, since the kernels of
multiplication in that build still have 8 lanes, and with the portable kernel it
is up to 3 times slower than the batch. The fused sum is thus the faster choice
where its kernel matches the kernels of multiplication, as it does with
AVX-512.

## Comparison with other libraries

The sections above compare the algorithms of fastCD with one another, which is
what `AUTO` needs, but they do not say how the library compares with the other
software that a program could use for the same product. This section measures
it against two such libraries, in speed here and in rounding error in the
[stability study](stability.md#accuracy-of-other-libraries).

Kyosu is a C++ library of hypercomplex arithmetic built on the SIMD library EVE.
An element carries its dimension as a template parameter, so a program fixes the
dimension when it is compiled, and the product evaluates the doubling formula.
hypercomplex is a Python package that evaluates the same formula recursively on
Python objects. Both therefore do the work of direct multiplication, at a cost
that grows with the square of the dimension, and both support every dimension
that is a power of two, which is why they are the two compared.

The libraries differ in how a program multiplies many pairs, so the comparison
pairs like with like. *One product per call* sets Kyosu's operator on two
elements against one validated call of `fastcd_mul_f64`. *Many products at once*
sets Kyosu's operator on two `eve::wide` values, each of which holds one element
in each lane and which the program packs before the timer starts, against one
validated batch call of fastCD on the elements as stored. hypercomplex has only
the first mode and is set against pyfastcd, the Python interface of fastCD, with
the elements of both built before the timer starts. Kyosu was compiled with
`-O3 -march=native`, which lets the compiler use every instruction set of the
processor and fuse multiplications with additions, while fastCD is its default
build, which selects its kernels at run time and never fuses the two.

**One product per call** (ns per product, T440, and Kyosu's time divided by
fastCD's, so a ratio above 1 means that fastCD was the faster)

| N | Kyosu | fastCD | Kyosu / fastCD |
| ---: | ---: | ---: | ---: |
| 2 | 1.22 | 12.41 | 0.10 |
| 4 | 2.52 | 14.30 | 0.18 |
| 8 | 8.40 | 24.87 | 0.34 |
| 16 | 74.19 | 43.14 | 1.72 |
| 32 | 360.7 | 171.5 | 2.10 |
| 64 | 1,551 | 332.3 | 4.66 |
| 128 | 6,233 | 524.7 | 11.91 |
| 256 | 25,881 | 1,254 | 20.78 |
| 512 | 106,991 | 2,860 | 37.65 |
| 1024 | 409,178 | 6,621 | 62.14 |

**Many products at once** (the same, with 4 lanes in `eve::wide`)

| N | Kyosu, `eve::wide` | fastCD, batch | Kyosu / fastCD |
| ---: | ---: | ---: | ---: |
| 2 | 0.49 | 0.64 | 0.76 |
| 4 | 1.51 | 1.91 | 0.79 |
| 8 | 4.05 | 6.93 | 0.59 |
| 16 | 23.41 | 16.36 | 1.44 |
| 32 | 111.0 | 57.70 | 1.93 |
| 64 | 507.1 | 153.2 | 3.32 |
| 128 | 2,176 | 395.2 | 5.56 |
| 256 | 9,564 | 1,226 | 7.85 |
| 512 |  | 2,989 |  |
| 1024 |  | 6,587 |  |

**Where each is faster.** Kyosu is the faster through dimension 8, by 10 times
for a single product at dimension 2 and 1.3 to 1.7 times on `eve::wide`, and
fastCD is the faster from dimension 16 on, by 21 times for a single product at
dimension 256 and 62 times at 1024. The two halves have different causes. Below
dimension 16 the arithmetic is small and the cost of the call decides: Kyosu's
product is a template that the compiler places inside the loop of the caller,
with no check of its arguments, while a call of fastCD crosses a function
boundary, validates its arguments, and selects its kernel, which costs about 10
ns, more than the product itself at dimension 2. From dimension 16 on the
arithmetic decides, and a product that grows with `N^2` falls behind one that
grows with `N log N`.

**Other processors.** The table gives the same ratios on the three machines,
where a blank cell is a dimension at which Kyosu was not measured there:

| N | Single, T440 | Single, Cortex-X925 | Single, Apple M1 | Batch, T440 | Batch, Cortex-X925 | Batch, Apple M1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.10 | 0.10 | 0.09 | 0.76 | 0.60 | 0.89 |
| 4 | 0.18 | 0.36 | 0.28 | 0.79 | 5.71 | 0.63 |
| 8 | 0.34 | 1.48 | 0.68 | 0.59 | 9.80 | 0.66 |
| 16 | 1.72 | 2.64 | 1.48 | 1.44 | 10.21 | 1.33 |
| 64 | 4.66 | 9.69 | 4.31 | 3.32 | 22.25 | 2.92 |
| 256 | 20.78 | 30.49 | 13.90 | 7.85 | 63.53 |  |
| 512 | 37.65 | 53.37 |  |  |  |  |
| 1024 | 62.14 |  |  |  |  |  |

The crossover is at dimension 16 on the M1 as on the T440, and at dimension 8 on
the Cortex-X925. On that machine `eve::wide`, which has 2 lanes there, is slower
than Kyosu's own single product from dimension 4 on, so the batches of fastCD
are 6 to 64 times faster.

**From Python** (per product, T440, including the cost of the Python call)

| N | hypercomplex | pyfastcd | pyfastcd, batch | hypercomplex / pyfastcd |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 5.0 us | 109 ns | 56.9 ns | 46 |
| 4 | 40.0 us | 114 ns | 62.2 ns | 348 |
| 8 | 225.1 us | 145 ns | 72.1 ns | 1,549 |
| 16 | 1.0 ms | 193 ns | 86.6 ns | 5,577 |
| 32 | 4.6 ms | 300 ns | 124 ns | 15,492 |
| 64 | 20.2 ms | 543 ns | 222 ns | 37,299 |
| 128 | 82.0 ms | 861 ns | 467 ns | 95,875 |
| 256 | 332.0 ms | 1586 ns | 1169 ns | 211,863 |
| 512 | 1.35 s | 3022 ns | 2826 ns | 453,294 |
| 1024 | 5.45 s | 6977 ns | 6381 ns | 789,192 |

pyfastcd is faster than hypercomplex at every dimension, by 46 times at
dimension 2 and by about 790,000 times at 1024, where one product takes 5.5 s
in hypercomplex and 7 us in pyfastcd. The gap is wider than against Kyosu
because hypercomplex computes in the Python interpreter, one object for each
half of each element at each level of its recursion, while pyfastcd makes one
call into the compiled kernel.

**What the comparison covers.** It covers real multiplication only, on operands
with uniform coordinates, and for Kyosu only the dimensions at which it could
be compiled, since the time and the memory of compiling it grow about fivefold
with each doubling of the dimension: `eve::wide` was measured through dimension
256, the single product through 1024 on the T440 and through 512 on the
Cortex-X925, where the compiler exhausted 75 GB at 1024, and both through
smaller dimensions on the M1, which has 4 GB. The T440 comparison ran while
other jobs loaded the host, which widened its intervals to about 6% of the
means and changes none of the conclusions, the smallest margin between the
libraries being 1.3 times.

## How the results set the defaults

For real products, `AUTO` takes its choices from the tables
`auto_single_by_level` and `auto_batch_by_level` in `src/fastcd.c`, which the C
and Python interfaces share. Each table has one form for x86, one for Apple
silicon, and one for other AArch64 targets, and each choice is the fastest mean
of its cell on the machine of that kind in the archived runs, or an algorithm
tied with it:

| N | Single, x86 and AArch64 | Single, Apple silicon | Batch, x86 | Batch, AArch64 | Batch, Apple silicon |
| ---: | --- | --- | --- | --- | --- |
| 2 | direct | Cariow-Cariowa | quasilinear | direct | direct |
| 4 | direct | quasilinear | quasilinear | direct | direct |
| 8 | direct | quasilinear | direct | direct | direct |
| 16 | direct | quasilinear | Cariow-Cariowa | Cariow-Cariowa | quasilinear |
| 32 and above | quasilinear | quasilinear | quasilinear | quasilinear | quasilinear |

From dimension 32 on, every machine agrees and the choice is the quasilinear
product. Below it, the choices that separate the targets rest on these
measurements:

- **Single products on Apple silicon.** On the M1 the quasilinear product is
  faster than direct multiplication by 7% at dimension 4, 3% at 8, and 17% at
  16, and Cariow-Cariowa is the fastest at dimension 2, by 4%, while on the
  Xeon and on the Cortex-X925 direct multiplication is the fastest or tied at
  each of those dimensions.
- **Batches at dimensions 2 and 4.** Direct multiplication is faster than the
  quasilinear product on both AArch64 machines, by 8% and 2% on the
  Cortex-X925 and by 2% at both dimensions on the M1, while on the Xeon the two
  are tied at dimension 4 and within 5% at dimension 2.
- **Batches at dimension 16.** The quasilinear product is 7% faster than
  Cariow-Cariowa on the M1, Cariow-Cariowa is the fastest on the Cortex-X925,
  and the two are tied on the Xeon.

Where two algorithms are tied on a target, the table keeps the algorithm that
earlier releases selected there, so that results under `AUTO` change only where
a measurement asks for it. That is the case for batches at dimensions 2 through
16 on x86. The one change on x86 in this release is single products at
dimension 2, where the quasilinear product takes 11% longer than direct
multiplication, and on the Cortex-X925 the three algorithms are within 1% of one
another there, so that target shares the x86 table for single products.

The batch tables describe builds with SIMD kernels. Builds without them compute
a batch one product at a time with the scalar code, and they have one batch rule
on every target, from the scalar build of the archived run: quasilinear
multiplication at dimensions 2 and 4, where it is 24% and 8% faster than direct
multiplication, direct multiplication at 8 and 16, and quasilinear
multiplication above. That rule was set after the run from its timings of the
three algorithms, so the run reports another selection for that build, and at
dimension 32 it keeps the quasilinear product although direct multiplication
was 5% faster there.

Over the complex numbers and finite fields, `AUTO` uses direct multiplication
through dimension 4 and quasilinear multiplication above, in both modes, for
every field, and on every target. This single rule matches the fastest algorithm
in every cell except at dimension 4 over F_(5^2) and F_(65521^2), where
quasilinear multiplication is 2% to 6% faster, a margin within the 8% by which
direct/quasilinear ratios varied between repeated runs.

Fused sums use the direct algorithm through dimension 8 and the quasilinear
algorithm above, with every kernel. The choice at dimension 16 rests on all
three kernels, since the ratio of direct to quasilinear time there depends on
the kernel (a ratio above 1 favors quasilinear):

| Kernel | Direct/quasilinear, N = 8 | Direct/quasilinear, N = 16 |
| --- | --- | --- |
| AVX-512 | 0.72 to 0.89 | 0.86 to 1.00 |
| AVX2 | 0.84 to 0.91 | 0.98 to 1.08 |
| Portable | 0.92 to 0.93 | 1.84 |

The ranges are over the three sample sizes. At dimension 8 the direct sum is
faster with every kernel, while at dimension 16 it is faster only with the
AVX-512 kernel, by up to 14%, the two are level with AVX2, and the direct sum
takes 1.8 times as long with the portable kernel, so the quasilinear sum is the
choice that serves every kernel, at the cost of that margin for AVX-512. Above
dimension 16 the direct sum is a plain loop over the `N^2` products, and at
dimension 32 it takes 11 times as long as the quasilinear sum with AVX-512.

These tables reflect one run on one machine of each kind, so they should be
reviewed against the results of any new run, especially on a different kind of
processor.

## Limitations

- The results come from three machines, one of each kind that `AUTO`
  distinguishes, each built with one compiler. Other processors and compilers
  can rank the algorithms differently where the margins are small, and the
  choices for Apple silicon rest on one virtual machine with 4 GB of memory, on
  which the runs could not be pinned to a core.
- The T440 is a shared host with an unpinned clock frequency. Its real protocol
  was repeated until it ran on a quiet host, and the comparison with other
  libraries ran under load, with intervals of about 6% of its means.
- The library is measured as it ships, so the placement of its own code is part
  of each timing. Where two algorithms are within a few percent of each other,
  as for batches at dimensions 2 through 16 on x86, the ranking can change with
  an unrelated edit to the library.
- The domains protocol used 1,000 pairs per cell, and its intervals cover only
  the variation within one process.
- The comparison with FLINT is that of release 1.5.0 and was not repeated. The
  finite fields form a representative selection, not a survey of all primes or
  all irreducible polynomials, and the comparison covers only FLINT's
  polynomial-basis representation of extension fields.
- The comparison with Kyosu and hypercomplex covers real multiplication on
  uniform operands, and it compares a default build of fastCD with a build of
  Kyosu for the native processor.
- The matrix product in the sums protocol comes from one BLAS library running on
  one thread, and only the AVX-512 kernel was compared with it.

## Running the benchmark

### The real protocol

To build fastCD and run the real protocol on a GNU/Linux system:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
cmake --build build --parallel
python3 benchmarks/benchmark.py --runner build/fastcd_benchmark \
    --output benchmark-results/results-current.json
```

The driver requires NumPy. It writes a JSON file with the raw observations, the
corpus hashes, the hashes of the source files and executables, the build
options, and the state of the CPU (the frequency governor, turbo or boost, and
SMT, where the kernel exposes them), and a Markdown report beside it. It never
overwrites an existing report, so each run needs a new output path, and after
each dimension it saves the results so far as `<name>.partial.json`, which it
removes when the run completes. Rebuild before running, since CMake writes the
build record to `fastcd-build-Release.txt` beside the runner and the driver
refuses to run if the sources have changed since; for a multi-configuration
build, `--build-metadata` selects the record.

On Linux the driver and its runner processes stay on the first allowed CPU
unless `--cpu` selects another, and a full run takes about forty minutes on a
server core, most of it spent on the two quadratic algorithms and the
verification at dimension 1024. `--modes batch` or `--modes single` restricts
the run to one mode, and `--max-cc-dimension 64` stops timing Cariow-Cariowa
above dimension 64, in which case the report marks those cells "not timed", as
opposed to "unavailable" where the library does not support an algorithm. The
three algorithms in two modes make six tasks, or four when one algorithm is not
timed, so a block count that is a multiple of 12, such as the default 24, keeps
every task in every position equally often in both cases. If a check fails, the
driver still writes both reports, marks the run and each failing algorithm with
the status `verification_failure`, together with the mismatch counts and the
largest errors, and exits with a nonzero status.

`benchmarks/run_dedicated.sh` performs a complete run on a dedicated machine: a
fresh Release build, the C test suite, and the full benchmark into a timestamped
file under `benchmark-results/`, optionally followed by the same steps for a
build with `FASTCD_CC_DOUBLING=1` (`--cc-doubling`).

| Option | Default | Meaning |
| --- | --- | --- |
| `--dimensions` | `2,...,1024` | comma-separated powers of two to time |
| `--trials` | `10000` | pairs per dimension |
| `--blocks` | `24` | timing blocks; each yields one observation per task |
| `--warmup` | `2` | untimed corpus passes before each observation |
| `--min-time-ms` | `20` | calibration target per observation |
| `--seed` | `20260906` | master corpus seed |
| `--norm-min`, `--norm-max` | `0.5`, `2.0` | operand norm range |
| `--corpora` | `benchmark-corpora` | directory of `corpus-nN.f64` files |
| `--max-direct-dimension` | `1024` | largest dimension at which direct is timed |
| `--max-cc-dimension` | `1024` | largest dimension at which Cariow-Cariowa is timed |
| `--verify-trials` | all | pairs verified in the first block |
| `--cpu` | first allowed | logical CPU to pin (Linux) |
| `--subprocess-timeout` | `3600` | seconds allowed for one runner invocation |
| `--build-metadata` | beside runner | build record for a multi-configuration build |

### The domains protocol

```sh
python3 benchmarks/benchmark.py --protocol domains \
    --runner build/fastcd_domains_benchmark \
    --output benchmark-results/domains-current.json
```

`--fields char:deg,...` chooses the fields, where `0:2` denotes C, the
characteristic is an odd prime at most 2147483647, and the degree is 1 through
12; for example, `--fields 13:5,0:2 --dimensions 8,32,128` selects two
coefficient fields and three dimensions. The corpora are separate from those of
the real protocol, and a manifest that does not match an existing corpus file is
rejected. The two algorithms in two modes make four tasks, and the block count
must be a multiple of the task count.

The default of 10,000 pairs per cell makes this protocol long, because direct
multiplication and the verification both perform `O(N^2)` coefficient products
per pair, and the verification computes each extension-field product with about
`deg^2` residue products, so the largest cells dominate the run time. The
archived run used `--trials 1000` and took 54 minutes, 15 of them in its largest
cell, F_(13^5) at dimension 1024, and the default would take roughly ten times
as long. Each cell runs in its own runner process with a one-hour limit, which a
10,000-pair cell at dimension 1024 over an extension field can exceed, so such
runs need a larger `--subprocess-timeout`, in seconds; a smaller `--trials`
gives a quick pilot, whose results should be read with that value in mind.

`benchmarks/domains.py` accepts the same options when run directly. For complex
coefficients, `--fields 0:2 --baseline` also times a quasilinear implementation
that splits each complex product into three real products, with packing and
reconstruction inside its timer; this adds a third algorithm, so the block count
must then be a multiple of six.

### The FLINT protocol

Install FLINT's development headers and library through your package manager or
the [FLINT installation instructions](https://flintlib.org/doc/install.html),
then build and run the comparison runner:

```sh
cmake -S . -B build-flint -DCMAKE_BUILD_TYPE=Release \
    -DFASTCD_BUILD_FLINT_BENCHMARK=ON
cmake --build build-flint --parallel
ctest --test-dir build-flint --output-on-failure
python3 benchmarks/benchmark.py --protocol flint \
    --runner build-flint/fastcd_flint_benchmark \
    --output benchmark-results/flint-current.json
```

For a nonstandard installation, add `-DCMAKE_PREFIX_PATH=/path/to/flint` or
expose its `flint.pc` through `PKG_CONFIG_PATH`. Only the comparison runner
links FLINT: the library, the installed headers, and the Python package do not
depend on it, and a missing FLINT is reported only when
`FASTCD_BUILD_FLINT_BENCHMARK=ON`. CTest checks every supported extension degree
against the independent oracle, together with the workspace and overlap errors
of the FLINT adapters. The driver checks that the compile-time and run-time
FLINT versions match, and CMake records the hashes of the linked FLINT library
and headers, but neither can recover how an externally installed FLINT was
compiled, so FLINT's own build options should be recorded alongside published
results.

`--workloads scalar` or `--workloads cd` selects one workload, and `--fields`
accepts any supported characteristic and degree, for example
`3:12,13:5,2147483647:12`; scalar multiplication is measured once per field, and
CD multiplication at the selected `--dimensions`. The comparison makes one call
per product, because its adapters have no batch entry, and the run-time notes of
the domains protocol apply here as well: the cells of degree 12 at dimension
1024, where FLINT's extension arithmetic is slowest, took more than an hour each
with 1,000 pairs in the archived run, so they need a larger
`--subprocess-timeout`.

### The sums protocol

```sh
python3 benchmarks/benchmark.py --protocol sums \
    --runner build/fastcd_sums_benchmark \
    --blas /path/to/libmkl_rt.so --blas-name "Intel MKL" \
    --output benchmark-results/sums-current.json
```

`--blas` names the shared BLAS library from which the matrix product is loaded,
and without it that task is left out; `--blas-symbol` and `--blas-ilp64` select
another entry point or 64-bit integer arguments, and the report records the path
and hash of the library. `--counts` takes several sample sizes, each of which
must divide `--trials`, and since a cell has three to five tasks, the block
count must be a multiple of the number of tasks at every dimension, which the
default of 60 is for every combination. The direct sum has `N^2` multiplications
per element and is timed through `--max-direct-dimension`, 64 by default and at
least 8. With the default 8,192 elements the operands of a cell do not fit the
L2 cache from dimension 16 on, as in a pass over a large array, while
`--trials 1024` with one sample of 1,024 elements keeps them in cache through
dimension 32; the two settings can rank the tasks differently at low dimensions,
where loading the operands takes as long as the arithmetic.

`benchmarks/sums.py` accepts the same options when run directly, and the
protocol is not part of `--protocol all`. Since the library chooses the kernel
of the fused sums at run time, one build measures one kernel on a given
processor; to measure another, configure a second build with
`-DFASTCD_TUNING_DEFINITIONS=FASTCD_SUM_MAX_KERNEL=2`, which keeps the AVX-512
kernel from being selected, or with `-DFASTCD_ENABLE_SUM_SIMD=OFF`, which leaves
only the portable kernel.

### The SIMD protocol

```sh
python3 benchmarks/simd.py --runner build/fastcd_simd_benchmark \
    --output benchmark-results/simd-current.json
```

The runner `fastcd_simd_benchmark` is built with the library on targets that
have SIMD kernels. It times every operation that the kernels serve with the
scalar code and with every lane count that the processor runs, selecting each in
turn within one process, at dimensions 16 through 4096 by default, and it stops
with an error if a lane count returns other bits than the scalar code. The
report gives the speedup of each lane count and a digest of the results, which
is the same on every machine that computed the same products.

To measure a whole protocol with fewer lanes than the processor supports,
configure a second build with
`-DFASTCD_TUNING_DEFINITIONS=FASTCD_SIMD_LANE_LIMIT=4`, or `=2`, which keeps the
wider kernels from being selected, or with `FASTCD_DISABLE_SIMD=1`, which leaves
only the scalar code.

### Other machines

Two scripts run a complete measurement on a machine other than the one where
the library is developed, from a checkout of the repository:

```sh
benchmarks/run_dedicated.sh --label NAME
benchmarks/run_simd.sh --label NAME --python PYTHON
```

`run_dedicated.sh` builds the library, runs its tests, and runs the real
protocol, and `run_simd.sh` does the same for the SIMD protocol and then
compares the accuracy of the default build with that of a scalar build on a
short profile of the [stability study](stability.md), which needs gmpy2 and
which `--accuracy none` skips. Both write their results to new directories
under `benchmark-results/`, where the per-case accuracy results go into a
subdirectory `raw/` that git ignores, and `--cc` selects the compiler. On Linux
they pin the run to one CPU, by default one of those with the highest maximum
frequency, so that a processor whose cores differ in speed is measured on a fast
core.

`benchmarks/machines.py` then combines the results of several machines into one
report:

```sh
python3 benchmarks/machines.py --output machines.md \
    x86=real-x86.json x86=simd-x86.json arm=real-arm.json arm=simd-arm.json
```

Each argument gives a label for a machine and a result of the real or of the
SIMD protocol. The report names the fastest algorithm on each machine beside the
algorithm that the library selects there, gives what that selection costs where
it is not the fastest, and compares the digests of the results. It measures
nothing itself and takes every number from the files.

### The comparison with other libraries

```sh
python3 benchmarks/compare.py --kyosu /path/to/kyosu/include \
    --eve /path/to/eve/include --library build/libfastcd.a \
    --build-dir build/compare --output benchmark-results/compare-current.json
```

The driver needs checkouts of Kyosu and EVE, which are header-only, a C++20
compiler, and an interpreter that can import `hypercomplex`, `pyfastcd`, NumPy,
and gmpy2, where `pyfastcd` should be built from the same source as the library.
It compiles `benchmarks/compare.cpp` once for each dimension, because Kyosu
fixes the dimension of an element at compile time, times the tasks in rotating
blocks, and compares the products of every task with exact products in rational
arithmetic.

Compiling Kyosu takes time and memory that grow about fivefold with each
doubling of the dimension, about 10 GB at dimension 512 with GCC, so three
options bound the work: `--kyosu-max` for its single products (512 by default),
`--wide-max` for its products on `eve::wide` (256), and `--hypercomplex-max` for
hypercomplex (256), whose product takes seconds at dimension 1024.
`--compile-memory-gb` caps the memory of one compilation where the system
allows a cap, and a runner that does not build is recorded in the report
instead of ending the run. At a dimension without Kyosu the runner is compiled
without it and times fastCD alone.

### All protocols

`--protocol all` runs the real, domains, and FLINT protocols one after another
from one build:

```sh
python3 benchmarks/benchmark.py --protocol all \
    --runner build-flint/fastcd_benchmark \
    --output benchmark-results/all-current.json
```

`--runner` names `fastcd_benchmark`, and the other runners are found beside it
or named with `--domain-runner` and `--flint-runner`, while
`--domain-build-metadata` and `--flint-build-metadata` select their build
records in a multi-configuration build. Before timing starts, the driver checks
every runner, build record, and required dependency. With
`--output results.json` it writes `results.real.json`, `results.domains.json`,
and `results.flint.json`, each with its own Markdown report, and `results.json`
and `results.md` index them; existing files are never overwritten, and results
from different protocols are never combined into one statistic. The corpus and
timing options apply to every protocol, `--modes` applies to the real and
domains protocols, and `--fields` selects the domains fields and, through its
finite subset, the FLINT fields, so at least one finite field is required. Each
protocol's corpora go into their own subdirectory of `--corpora`.

### Build options that change what is measured

Besides the lane limit described under [The SIMD protocol](#the-simd-protocol),
two build options, both passed through `-DFASTCD_TUNING_DEFINITIONS=...` at
configure time, change the kernels being measured. `FASTCD_DISABLE_SIMD=1`
removes the explicit SIMD kernels but not the compiler's own vectorization, so a
scalar-only comparison with GCC also needs `-fno-tree-vectorize` in
`CMAKE_C_FLAGS`. `FASTCD_CC_DOUBLING=1` evaluates Cariow-Cariowa products at
dimensions 16 through 64 as the four half-dimensional products of one
Cayley-Dickson doubling step, two per SIMD lane; this is a different arithmetic
schedule from the fixed-dimension procedure of Cariow and Cariowa, so it is off
by default and its results should be reported separately.
