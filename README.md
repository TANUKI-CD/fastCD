![fastCD](https://git.tanuki-cd.com/algebraity/fastCD/raw/branch/simd/assets/fastCD-holiday.png)

# fastCD - v1.6.0

fastCD is a lean C kernel for Cayley-Dickson multiplication over real and complex numbers and finite fields, with a NumPy-compatible Python extension, written for researchers and engineers in need of faster Cayley-Dickson multiplication. The key advantage of fastCD is that it implements a **new O(N log N) algorithm** which, to the author's knowledge, has never been presented before. See the [accompanying paper](https://arxiv.org/abs/2609.11588) for more information on the mathematical foundations and rigorous derivation of correctness and time complexity. fastCD may not be completely suitable for every application, but it is licensed under the [MIT License](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/LICENSE) so that it may be improved upon and adapted to the user's needs completely, with no questions asked.

Besides the quasilinear algorithm, fastCD includes direct Cayley-Dickson multiplication and the algorithm of [Cariow and Cariowa](https://doi.org/10.15199/48.2015.02.09). All three are available for real coefficients, while complex and finite-field coefficients use direct and quasilinear. Quasilinear has the best asymptotic complexity of the three, but it is not the fastest at every low dimension, so the default algorithm for each dimension was chosen from single-core benchmarks of single and batched products. Over the real numbers on x86, direct is the default for single products through dimension 16, and direct or Cariow-Cariowa is the default for batches at dimensions 8 and 16, while the defaults below dimension 32 differ on ARM; see [Benchmark](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/benchmark.md).

In an exact-reference accuracy study, the median floating-point error of the quasilinear product on pooled Gaussian and uniform inputs is within a factor of two of direct multiplication at every tested dimension; see [Numerical stability](#numerical-stability). fastCD is also faster than the leading numerical software for hypercomplex arithmetic from N=16 onward, reaching at N=1024 up to **62x faster** than [Kyosu](https://github.com/jfalcou/kyosu) in a direct comparison and around **790,000x faster** than the Python package [hypercomplex](https://pypi.org/project/hypercomplex) at the same dimension.

The canonical source repository is
[git.tanuki-cd.com/algebraity/fastCD](https://git.tanuki-cd.com/algebraity/fastCD).

## Benchmarks

fastCD was timed on one core of an Intel Xeon Gold 6148 in a Dell PowerEdge T440, with every timed product verified against an independent implementation, and compared on the same operands with Kyosu and hypercomplex. The [benchmark documentation](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/benchmark.md) describes the method, gives the full results on three processors, and explains how to rerun them.

<div align="center">
  <table width="100%">
    <tr>
      <td align="center" valign="top" width="50%">
        <img src="https://git.tanuki-cd.com/algebraity/fastCD/raw/branch/simd/assets/plots/speed-algorithms.png" alt="Time per single product of the direct, Cariow-Cariowa, and quasilinear algorithms" width="100%"><br>
        <div style="min-height: 3em;">
          <em>The three algorithms of fastCD over the real numbers, one product per call.</em>
        </div>
      </td>
      <td align="center" valign="top" width="50%">
        <img src="https://git.tanuki-cd.com/algebraity/fastCD/raw/branch/simd/assets/plots/speed-kyosu.png" alt="Time per product of Kyosu and fastCD" width="100%"><br>
        <div style="min-height: 3em;">
          <em>fastCD against Kyosu, one product per call.</em>
        </div>
      </td>
    </tr>
  </table>
  <table width="100%">
    <tr>
      <td align="center" valign="top" width="100%">
        <img src="https://git.tanuki-cd.com/algebraity/fastCD/raw/branch/simd/assets/plots/speed-hypercomplex.png" alt="Time per product of hypercomplex and pyfastcd on a logarithmic scale" width="50%"><br>
        <div style="min-height: 3em;">
          <em>pyfastcd against hypercomplex from Python, on a logarithmic scale.</em>
        </div>
      </td>
    </tr>
  </table>
</div>

From dimension 32 on, quasilinear multiplication is the fastest of the three algorithms, in single products and in batches, and at dimension 1024 it is 26 times faster than direct multiplication. The two upper charts have a linear time axis, which shows that gap as it is but hides the small dimensions, where the cost of a call decides: Kyosu, whose product is compiled into the calling program, is faster than fastCD through dimension 8, and fastCD is faster from dimension 16 on. The SIMD kernels of fastCD make its products 1.2 to 2.8 times faster than in v1.5.1 on this processor, and they return the same bits as its scalar code.

Over the complex numbers and finite fields, quasilinear multiplication is the fastest from dimension 8 on, apart from ties, with an advantage at dimension 1024 of 8 to 120 times depending on the field (see [Complex coefficients and finite fields](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/benchmark.md#complex-coefficients-and-finite-fields)). For sums of many products, the fused sum is 1.3 to 2.4 times faster than a batch of products followed by a sum (see [Fused sums](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/benchmark.md#fused-sums)). fastCD implements its own finite-field arithmetic instead of depending on FLINT (Fast Library for Number Theory), an independent exact-arithmetic C library, because in the same workloads its arithmetic was 2 to 7 times faster for a single field multiplication and 2 to 465 times faster within complete products from dimension 16 on (see [Comparison with FLINT](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/benchmark.md#comparison-with-flint)).

## Numerical stability

Every floating-point sum in the quasilinear product whose length grows with the dimension is added in blocks of eight, with the block totals combined by a balanced tree, which keeps its rounding error close to that of direct multiplication. Measured against exact products on 13,584 operand pairs, with the error `eta = ||fl(xy) - xy||_2 / (u ||x||_2 ||y||_2)` and `u = 2^-53`, the median error of the quasilinear product on Gaussian and uniform inputs is within a factor of two of that of direct multiplication at every tested dimension:

<div align="center">
  <table width="100%">
    <tr>
      <td align="center" valign="top" width="50%">
        <img src="https://git.tanuki-cd.com/algebraity/fastCD/raw/branch/simd/assets/plots/error-algorithms.png" alt="Median error of the quasilinear and direct products by dimension" width="100%"><br>
        <div style="min-height: 3em;">
          <em>Median error of the quasilinear and direct products over the real numbers.</em>
        </div>
      </td>
      <td align="center" valign="top" width="50%">
        <img src="https://git.tanuki-cd.com/algebraity/fastCD/raw/branch/simd/assets/plots/error-libraries.png" alt="Median error of fastCD, Kyosu, and hypercomplex by dimension" width="100%"><br>
        <div style="min-height: 3em;">
          <em>Median error of fastCD, Kyosu, and hypercomplex on the same operands.</em>
        </div>
      </td>
    </tr>
  </table>
</div>

The largest error in the whole corpus is 3.7 over R and 4.1 over C, against 2.9 and 2.2 for direct multiplication; these figures describe the inputs tested, not a worst case, and [Numerical stability](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/stability.md) gives the method, the full results, and the cost of the balanced sums. On the same scale, the median errors of Kyosu and hypercomplex, which evaluate the direct formula, lie between 0.4 and 1.6, against 0.5 to 2.8 for the default algorithms of fastCD. The error of a fused sum of products was below that of the same products computed as a batch and added in sequence, and every named algorithm returns the same bits as in v1.5.1 and on every processor.

## Convention

The `n`th Cayley-Dickson algebra is denoted by `A_n` and it is defined recursively by

```text
A_0 := F,   A_n := A_(n-1) x A_(n-1),   (a,b)(c,d) := (ac - conjugate(d) b, d a + b conjugate(c))
```

where the coefficient field `F` is the real numbers (the default), the complex numbers, or an
odd-characteristic finite field `F_(p^d)`. An element is a contiguous array of `N := 2^n`
coefficients in the recursive standard basis: coordinate zero is the scalar part, and the two
halves of the array are the pair `(a, b)`. Each coefficient is one `double` over R, two
`double`s with the real part first over C (`complex128` in NumPy), and `d` `uint32` residues
over `F_(p^d)`. [Conventions and results](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/mathematics.md)
gives the full conventions and explains the algorithms: the basis signs, the quadratic form,
how the quasilinear recursion works, and the exact operation counts.

## Using the C library

The C library can be used by including the `fastcd.h` header file and using fastCD functions
within a normal C program; `<fastcd/complex.h>` and `<fastcd/finite.h>` declare the complex and
finite-field arithmetic. Here is an example of supported usage over the real numbers.

```c
#include <stdlib.h>
#include <fastcd/fastcd.h>

int main(void) {
    const size_t N = 16;
    double x[16] = {1.0, 2.0};
    double y[16] = {3.0, 4.0};
    double product[16];
    size_t length;

    if (fastcd_mul_workspace_size(N, &length) != FASTCD_SUCCESS) return 1;
    double* scratch = length == 0 ? NULL : malloc(length * sizeof(*scratch));
    if (length != 0 && scratch == NULL) return 1;

    FastCDWorkspaceF64 workspace = {scratch, length};
    FastCDStatus status = fastcd_mul_f64(product, x, y, N,
            length == 0 ? NULL : &workspace);
    free(scratch);
    return status == FASTCD_SUCCESS ? 0 : 1;
}
```

A sum of many products does not need the products themselves. `fastcd_mul_sum_f64` returns `x_0 y_0 + ... + x_(count-1) y_(count-1)` as a *fused sum*, which accumulates the multiplications of the algorithm over all pairs and applies its additions once, and `fastcd_covariance_f64` uses the same sum for the covariance of two samples of elements. Both are available for real coefficients.

```c
#include <stdlib.h>
#include <fastcd/fastcd.h>

int main(void) {
    enum { N = 16, COUNT = 1000 };
    static double xs[COUNT * N], ys[COUNT * N];    /* COUNT elements each */
    double sum[N], cov[N];
    size_t length;

    for (size_t i = 0; i < COUNT * N; i++) {
        xs[i] = (double)(i % 7);
        ys[i] = (double)(i % 5);
    }
    if (fastcd_covariance_workspace_size(N, &length) != FASTCD_SUCCESS) return 1;
    double* scratch = malloc(length * sizeof(*scratch));
    if (scratch == NULL) return 1;
    FastCDWorkspaceF64 workspace = {scratch, length};

    /* sum = xs[0] ys[0] + ... + xs[COUNT - 1] ys[COUNT - 1] */
    FastCDStatus status = fastcd_mul_sum_f64(sum, xs, N, ys, N, COUNT, N, NULL,
            &workspace);
    /* cov = sum_p (x_p - mean(x)) conjugate(y_p - mean(y)) / (COUNT - 1) */
    if (status == FASTCD_SUCCESS) {
        status = fastcd_covariance_f64(cov, xs, N, ys, N, COUNT, N, 1, &workspace);
    }
    free(scratch);
    return status == FASTCD_SUCCESS ? 0 : 1;
}
```

For more information on how to get started using fastCD in C and to familiarize yourself with the API, take a look at [C quick start](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/quickstart-c.md) and [C API reference](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/c-api.md).

## Using Python

fastCD can be used in Python via the package `pyfastcd`. It requires CPython 3.10 or newer
and NumPy 1.26 or newer. To install it from PyPI with `pip`, run:

```sh
pip install pyfastcd
```

The package can also be built from source from this repository. This also requires a C11
compiler, Python development headers, and CMake 3.18 or newer. To build and install it
from the repository root, run:

```sh
python -m pip install .
```

After importing `pyfastcd`, you can use the `Algebra`, `FiniteField`, `Element`, and `ElementArray` classes. Here's an example of what you can do over the real numbers; `Algebra(dimension=8, char=13, deg=5)` or `Algebra(dimension=8, char=0, deg=2)` selects octonions over `F_(13^5)` or over the complex numbers.

```python
import numpy as np
import pyfastcd as fcd

O = fcd.Algebra(dimension=8)
a = O([1, 2, 3, 4, 5, 6, 7, 8])
b = O.basis(2)

product = a * b
square = a ** 2
commutator = a.commutator(b)

x = O.asarray(np.ones((1000, 8)))
y = x * b                                  # batch product, leading axes broadcast
z = O.multiply(x, b, algorithm="quasilinear")
```

For real coefficients, `multiply_sum` and `covariance` return the fused sum of products and the covariance of two samples as one `Element`, without storing the products:

```python
rng = np.random.default_rng(0)
s = O.asarray(rng.normal(size=(1000, 8)))
t = O.asarray(rng.normal(size=(1000, 8)))

total = O.multiply_sum(s, t)               # s[0] * t[0] + ... + s[999] * t[999]
cov = O.covariance(s, t)                   # sum((s - mean) * conjugate(t - mean)) / 999
```

At dimension 2, with each sample stored as `[real, imag]`, `covariance` is the ordinary complex covariance, `numpy.cov(z, w, ddof=ddof)[0, 1]`.

An `Element` is one immutable Cayley-Dickson element. An `ElementArray` holds a batch of elements in a NumPy coefficient array of shape `(..., N)`
(or `(..., N, d)` over an extension field) and evaluates batch operations in compiled code. See the [Python quick start](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/quickstart-python.md) and
the [Python API reference](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/python-api.md) for more information on how each class works.

## Building the C library

A C11 compiler and CMake 3.18 or newer are required to build. Unix-like systems link
the system math library. From the repository root, run:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
cmake -E chdir build ctest --output-on-failure
cmake --install build --prefix /desired/prefix
```

The default configuration builds the static library, the test suite, and the
benchmark runner together. `-DBUILD_SHARED_LIBS=ON` builds a shared library, and
`-DBUILD_TESTING=OFF -DFASTCD_BUILD_BENCHMARK=OFF` builds the library alone.
Builds with GCC or Clang include SIMD kernels of multiplication, and an x86 build
selects among its SSE2, AVX2, and AVX-512 kernels when a program runs, so one
build serves every x86 processor; `-DFASTCD_ENABLE_MUL_SIMD=OFF` leaves the AVX2
and AVX-512 kernels out. The kernels change the speed of a product and never its
result.
The installation provides the `<fastcd/*.h>` headers, `libfastcd`, the license, and
a CMake package: use `find_package(fastcd CONFIG REQUIRED)` and link
`fastcd::fastcd`.

## Documentation

- [C quick start](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/quickstart-c.md) and [C API reference](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/c-api.md)
- [Python quick start](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/quickstart-python.md) and
  [Python API reference](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/python-api.md)
- [Conventions and results](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/mathematics.md)
- [Benchmarks](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/benchmark.md)
- [Numerical stability](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/docs/stability.md)

## License and Attribution

All code is released under the [MIT License](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/LICENSE) and is presented with no warranty or guarantees. You may use it in any way for any purpose and are not restricted by the original author of the code. To cite the software, use the metadata in [CITATION.cff](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/CITATION.cff). The changelog is in [CHANGELOG.md](https://git.tanuki-cd.com/algebraity/fastCD/src/branch/main/CHANGELOG.md).

The quasilinear algorithm is due to Harrison Lemley (me!), [*Quasilinear
multiplication in the Cayley-Dickson tower*](https://arxiv.org/abs/2609.11588). The
Cariow-Cariowa algorithm follows Aleksandr Cariow and Galina Cariowa,
[*An unified approach for developing rationalized algorithms for hypercomplex
number multiplication*](https://doi.org/10.15199/48.2015.02.09), *Przegląd
Elektrotechniczny* 91(2), 36-39 (2015).
