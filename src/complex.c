/*
 * The functions of <fastcd/complex.h>: Cayley-Dickson arithmetic with complex
 * coefficients.
 *
 * Quasilinear multiplication reuses the real template quasilinear_impl.h,
 * included below over double with the prefix c128_. Its kernel
 * c128_complex_cross computes the alternating product for coefficients
 * a + iota b, held as two planes of doubles for the parts a and b, where iota
 * is a scalar with iota^2 = -1. Identifying iota with the complex unit i
 * therefore makes the kernel compute X cross Y for the imaginary parts X and
 * Y of complex elements x and y. product() splits the interleaved
 * coefficients into planes, calls the kernel once at full dimension, and
 * adds the other terms of xy in complex arithmetic. The one-call root of the
 * real product needs real halves, so it does not apply, and the kernel makes
 * both recursive calls at every level.
 *
 * This file holds the scalar code, which every build has. In builds with
 * SIMD kernels, quasilinear products and batches run the kernels of
 * complex_simd.h at the dimensions that simd.h sets, and batches below
 * dimension 16, direct or quasilinear, those of complex_direct_simd.h. The
 * kernels perform the operations of product() and direct() in the same
 * order, so they return the results of the scalar code. Single direct
 * products, and direct batches from dimension 16, are scalar in every build.
 */
#include "fastcd/complex.h"
#include "finite_backend.h"
#include "simd.h"
#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#ifndef FASTCD_QL_COMPLEX_LEAF
#define FASTCD_QL_COMPLEX_LEAF 8
#endif
#ifndef FASTCD_QL_FULL_LEAF
#define FASTCD_QL_FULL_LEAF 16
#endif
#define FASTCD_REAL double
#define FASTCD_ZERO 0.0
#define FASTCD_NAME(n) c128_##n
#include "generated/quasilinear_kernels.h"
#include "quasilinear_impl.h"
#include "generated/octonion_kernels.h"
#undef FASTCD_NAME
#undef FASTCD_ZERO
#undef FASTCD_REAL
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

// Local name for the public complex coefficient type
typedef FastCDComplexF64 C;

/* ---------- Complex coefficient arithmetic ---------- */

// Add two coefficient-field scalars
static C add(C a, C b) {
    C r = {a.real + b.real, a.imag + b.imag};
    return r;
}

// Subtract two coefficient-field scalars
static C sub(C a, C b) {
    C r = {a.real - b.real, a.imag - b.imag};
    return r;
}

// Negate a scalar without applying complex conjugation
static C neg(C a) {
    C r = {-a.real, -a.imag};
    return r;
}

// Multiply complex coefficients, independently of the CD level
static C mul(C a, C b) {
    C r = {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
    return r;
}

// Test for the exact zero that division and the reciprocal reject
static int zero(C a) {
    return a.real == 0.0 && a.imag == 0.0;
}

/* Dividing through by the larger component avoids forming
 * a.real^2 + a.imag^2, which can overflow when the reciprocal itself is
 * representable. */
// Invert one nonzero complex coefficient
static C inverse(C a) {
    C r;
    if (fabs(a.real) >= fabs(a.imag)) {
        double t = a.imag / a.real, den = 1 + t * t;
        r.real = (1 / a.real) / den;
        r.imag = -(t / a.real) / den;
    } else {
        double t = a.real / a.imag, den = 1 + t * t;
        r.real = (t / a.imag) / den;
        r.imag = -(1 / a.imag) / den;
    }
    return r;
}

// Compare byte intervals without subtracting unrelated C pointers
static int overlap(const void* a, size_t an, const void* b, size_t bn) {
    uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return an && bn && (x <= y ? y - x < an : x - y < bn);
}

/* The balanced tree keeps a pair of partial sums for every bit of size_t, so
 * this function is never inlined, and callers that sum one block or less do
 * not reserve that storage. */
// Sum x_i y_i over a range in blocks, with balanced accumulation
static FASTCD_NOINLINE C dot_blocks(const C* x, const C* y, size_t begin, size_t n) {
    c128_BalancedTree2 tree;
    c128_Sum2 total = {0, 0};
    tree.blocks = 0;
    for (size_t base = begin; base < n; base += FASTCD_SUM_BLOCK) {
        size_t count = n - base < FASTCD_SUM_BLOCK ? n - base : FASTCD_SUM_BLOCK;
        C first = mul(x[base], y[base]);
        total.first = first.real;
        total.second = first.imag;
        for (size_t i = base + 1; i < base + count; i++) {
            C term = mul(x[i], y[i]);
            total.first = total.first + term.real;
            total.second = total.second + term.imag;
        }
        if (count == FASTCD_SUM_BLOCK) c128_sum2_block(&tree, total);
    }
    total = c128_sum2_finish(&tree, total, (n - begin) % FASTCD_SUM_BLOCK != 0);
    C result = {total.first, total.second};
    return result;
}

// Sum x_i y_i over a range, without the tree when the range is short
static C dot_range(const C* x, const C* y, size_t begin, size_t n) {
    if (n - begin > FASTCD_SUM_BLOCK) return dot_blocks(x, y, begin, n);
    C result = {0, 0};
    if (begin == n) return result;
    result = mul(x[begin], y[begin]);
    for (size_t i = begin + 1; i < n; i++) result = add(result, mul(x[i], y[i]));
    return result;
}

/* ---------- Defining and quasilinear products ---------- */

/* Conjugation in the doubling formula is the Cayley-Dickson conjugation, which
 * negates coordinates 1 to N-1 and leaves each complex coefficient
 * unconjugated. */
// Multiply by the doubling formula in complex arithmetic
static void direct(C* out, const C* x, const C* y, size_t n, C* work) {
    if (n <= 4) {
        /* Through dimension 4, output k sums x_i y_j over the pairs with
         * i XOR j = k. A term is positive when i or j is 0, negative when
         * i = j, and otherwise positive exactly for the cyclic pairs (1,2),
         * (2,3), and (3,1), from e1 e2 = e3, which is the test i % 3 + 1 == j.
         * Each sum starts from its first product rather than from zero, which
         * preserves the sign of a zero result. */
        for (size_t k = 0; k < n; k++) {
            C sum = mul(x[0], y[k]);
            for (size_t i = 1; i < n; i++) {
                size_t j = i ^ k;
                C term = mul(x[i], y[j]);
                int positive = j == 0 || (i != j && i % 3 + 1 == j);
                sum = positive ? add(sum, term) : sub(sum, term);
            }
            out[k] = sum;
        }
        return;
    }
    size_t h = n / 2;
    // Two half-size temporaries precede the scratch of the recursive calls,
    // which run in sequence and share it
    C* temp = work;
    C* product = temp + h;
    C* child = product + h;
    // Lower half: ac - conjugate(d)b, keeping the multiplication order
    direct(out, x, y, h, child);
    temp[0] = y[h];
    for (size_t i = 1; i < h; i++) temp[i] = neg(y[h + i]);
    direct(product, temp, x + h, h, child);
    for (size_t i = 0; i < h; i++) out[i] = sub(out[i], product[i]);
    // Upper half: da + b conjugate(c), reusing the two temporaries
    direct(out + h, y + h, x, h, child);
    temp[0] = y[0];
    for (size_t i = 1; i < h; i++) temp[i] = neg(y[i]);
    direct(product, x + h, temp, h, child);
    for (size_t i = 0; i < h; i++) out[h + i] = add(out[h + i], product[i]);
}

// Evaluate a validated product, resolving AUTO as over finite fields
static void product(
        C* out, const C* x, const C* y, size_t n, FastCDAlgorithm alg, double* work) {
    if (alg == FASTCD_ALGORITHM_AUTO) alg = fastcd_domain_auto_algorithm(n);
    if (alg == FASTCD_ALGORITHM_DIRECT) {
        direct(out, x, y, n, (C*)work);
        return;
    }
    // The octonion kernel of rank 44 takes planes of real and imaginary parts
    if (alg == FASTCD_ALGORITHM_OCTONION_RANK44) {
        double x_real[8], x_imag[8], y_real[8], y_imag[8];
        double out_real[8], out_imag[8];

        for (size_t i = 0; i < 8; i++) {
            x_real[i] = x[i].real;
            x_imag[i] = x[i].imag;
            y_real[i] = y[i].real;
            y_imag[i] = y[i].imag;
        }
        c128_octonion_complex_mul_8(out_real, out_imag, x_real, x_imag, y_real,
                y_imag);
        for (size_t i = 0; i < 8; i++) {
            out[i].real = out_real[i];
            out[i].imag = out_imag[i];
        }
        return;
    }
    // The SIMD kernel takes the coefficients as pairs of doubles
    if (n >= FASTCD_SIMD_C128_MIN) {
        FastCDSimdProduct* kernel = fastcd_simd_product(FASTCD_SIMD_C128_MUL, n);

        if (kernel != NULL) {
            kernel((double*)(void*)out, (const double*)(const void*)x,
                    (const double*)(const void*)y, n, work);
            return;
        }
    }
    /* The workspace holds x and y split into planes of real and imaginary
     * parts, then two result planes and the scratch of c128_complex_cross.
     * The kernel never reads coordinate 0 of its inputs, so it computes
     * X cross Y from the planes of x and y directly. */
    double* xr = work;
    double* xi = xr + n;
    double* yr = xi + n;
    double* yi = yr + n;
    double* rr = yi + n;
    double* ri = rr + n;
    for (size_t i = 0; i < n; i++) {
        xr[i] = x[i].real;
        xi[i] = x[i].imag;
        yr[i] = y[i].real;
        yi[i] = y[i].imag;
    }
    c128_complex_cross(rr, ri, xr, xi, yr, yi, n, ri + n);
    /* With x = alpha + X and y = beta + Y, complete
     * xy = (alpha beta - <X,Y>) + alpha Y + beta X + X cross Y. */
    C q = mul(x[0], y[0]);
    for (size_t i = 1; i < n; i++) {
        C cross = {rr[i], ri[i]};
        out[i] = add(cross, add(mul(x[0], y[i]), mul(y[0], x[i])));
    }
    if (n > 1) {
        C pairing = dot_range(x, y, 1, n);
        q = sub(q, pairing);
    }
    out[0] = q;
}

/* ---------- Checked public operations ---------- */

// Return whether a product over C accepts an algorithm at a dimension
static int algorithm_supported(FastCDAlgorithm alg, size_t n) {
    // The octonion kernel of rank 44 exists at dimension 8 only
    if (alg == FASTCD_ALGORITHM_OCTONION_RANK44) return n == 8;
    return alg == FASTCD_ALGORITHM_AUTO || alg == FASTCD_ALGORITHM_DIRECT ||
            alg == FASTCD_ALGORITHM_QUASILINEAR;
}

// Query scratch in doubles, with all byte-size arithmetic checked first
FastCDStatus fastcd_workspace_size_c128(size_t n, FastCDOperation op, size_t* length) {
    if (!length) return FASTCD_NULL_POINTER;
    if (!fastcd_valid_dimension(n)) return FASTCD_INVALID_DIMENSION;
    if (op < FASTCD_OP_MULTIPLY || op > FASTCD_OP_RIGHT_OPERATOR_COMMUTATOR)
        return FASTCD_UNSUPPORTED_ALGORITHM;
    if (n > (SIZE_MAX / sizeof(double) - 71) / 32) return FASTCD_SIZE_OVERFLOW;
    /* A product asks for the larger of two lengths. The scalar code needs
     * 10N doubles, since the quasilinear product uses six planes of N
     * doubles and less than 4N of recursion scratch and the direct product
     * less than 4N, and 64 more are a margin that neither uses. A build with
     * SIMD kernels may run the single-product kernel instead, which needs at
     * most 28N + 7. The composites also hold two intermediate elements, and
     * the alternating product and the commutator two copies of their
     * operands, 4N more doubles in either case, so no length exceeds
     * 32N + 71, the bound of the overflow check above. */
    int composite = op == FASTCD_OP_ASSOCIATOR ||
            op == FASTCD_OP_LEFT_OPERATOR_COMMUTATOR ||
            op == FASTCD_OP_RIGHT_OPERATOR_COMMUTATOR;
    int copies = composite || op == FASTCD_OP_IMAG_CROSS ||
            op == FASTCD_OP_COMMUTATOR;
    size_t product_length = 10 * n + 64;
    size_t simd_length = fastcd_simd_product_workspace(FASTCD_SIMD_C128_MUL, n);
    if (simd_length > product_length) product_length = simd_length;
    *length = (op == FASTCD_OP_MULTIPLY || copies)
            ? product_length + (copies ? 4 * n : 0)
            : 0;
    return FASTCD_SUCCESS;
}

// Accumulate the coefficient-bilinear pairing; no scalar is conjugated
static C dot(const C* x, const C* y, size_t n) {
    return dot_range(x, y, 0, n);
}

// Validate the whole call before writing, then apply one operation
FastCDStatus fastcd_apply_c128(C* out, const C* x, const C* y, const C* z, size_t n,
        FastCDOperation op, size_t index, FastCDAlgorithm alg,
        const FastCDWorkspaceF64* w) {
    size_t need;
    FastCDStatus s = fastcd_workspace_size_c128(n, op, &need);
    if (s) return s;
    if (!algorithm_supported(alg, n)) return FASTCD_UNSUPPORTED_ALGORITHM;
    if (!out || !x) return FASTCD_NULL_POINTER;
    int binary = op == FASTCD_OP_MULTIPLY || op == FASTCD_OP_ADD ||
            op == FASTCD_OP_SUBTRACT || op == FASTCD_OP_SCALE ||
            op == FASTCD_OP_DIVIDE || op == FASTCD_OP_INNER ||
            op == FASTCD_OP_IMAG_CROSS || op == FASTCD_OP_COMMUTATOR ||
            op == FASTCD_OP_ANTICOMMUTATOR || op == FASTCD_OP_ASSOCIATOR ||
            op == FASTCD_OP_LEFT_OPERATOR_COMMUTATOR ||
            op == FASTCD_OP_RIGHT_OPERATOR_COMMUTATOR;
    int ternary = op == FASTCD_OP_ASSOCIATOR ||
            op == FASTCD_OP_LEFT_OPERATOR_COMMUTATOR ||
            op == FASTCD_OP_RIGHT_OPERATOR_COMMUTATOR;
    if ((binary && !y) || (ternary && !z) || (need && (!w || !w->data)))
        return FASTCD_NULL_POINTER;
    if (need && w->length < need) return FASTCD_INSUFFICIENT_WORKSPACE;
    if ((op == FASTCD_OP_BASIS_LEFT || op == FASTCD_OP_BASIS_RIGHT) && index >= n)
        return FASTCD_INVALID_BASIS_INDEX;
    // Byte spans of the operands, in the shapes that arithmetic.h gives
    size_t bytes = n * sizeof(C),
           ob = (op == FASTCD_OP_INNER || op == FASTCD_OP_QUADRATIC_NORM) ? sizeof(C)
                                                                          : bytes;
    size_t yb = (op == FASTCD_OP_SCALE || op == FASTCD_OP_DIVIDE) ? sizeof(C) : bytes;
    /* These operations tolerate out == x: each output coefficient depends
     * only on the same input coefficient and on scalars saved before the
     * first store. */
    int alias = op == FASTCD_OP_ADD || op == FASTCD_OP_SUBTRACT ||
            op == FASTCD_OP_NEGATE || op == FASTCD_OP_SCALE || op == FASTCD_OP_DIVIDE ||
            op == FASTCD_OP_CONJUGATE || op == FASTCD_OP_IMAG_PART ||
            op == FASTCD_OP_RECIPROCAL || op == FASTCD_OP_SQUARE;
    double* work = need ? w->data : NULL;
    // The overlap checks cover only the workspace prefix this call uses
    if ((overlap(out, ob, x, bytes) && !(alias && out == x)) ||
            (binary && overlap(out, ob, y, yb) &&
                    !((op == FASTCD_OP_ADD || op == FASTCD_OP_SUBTRACT) && out == y)) ||
            (ternary && overlap(out, ob, z, bytes)) ||
            (binary && op != FASTCD_OP_SCALE && op != FASTCD_OP_DIVIDE && x != y &&
                    overlap(x, bytes, y, yb)) ||
            overlap(work, need * 8, out, ob) || overlap(work, need * 8, x, bytes) ||
            (binary && overlap(work, need * 8, y, yb)) ||
            (ternary && overlap(work, need * 8, z, bytes)))
        return FASTCD_OVERLAPPING_BUFFERS;
    C q, t, alpha, beta;
    if (op == FASTCD_OP_MULTIPLY)
        product(out, x, y, n, alg, work);
    else if (op == FASTCD_OP_ADD || op == FASTCD_OP_SUBTRACT) {
        for (size_t i = 0; i < n; i++)
            out[i] = op == FASTCD_OP_ADD ? add(x[i], y[i]) : sub(x[i], y[i]);
    } else if (op == FASTCD_OP_NEGATE || op == FASTCD_OP_CONJUGATE ||
            op == FASTCD_OP_IMAG_PART) {
        for (size_t i = 0; i < n; i++) {
            if (op == FASTCD_OP_IMAG_PART && i == 0) {
                C a = {0, 0};
                out[i] = a;
            } else
                out[i] = op == FASTCD_OP_NEGATE || (op == FASTCD_OP_CONJUGATE && i)
                        ? neg(x[i])
                        : x[i];
        }
    } else if (op == FASTCD_OP_SCALE || op == FASTCD_OP_DIVIDE) {
        // Copy the scalar and reject a zero divisor before the first store
        t = y[0];
        if (op == FASTCD_OP_DIVIDE) {
            if (zero(t)) return FASTCD_ZERO_NORM;
            t = inverse(t);
        }
        for (size_t i = 0; i < n; i++) out[i] = mul(x[i], t);
    } else if (op == FASTCD_OP_INNER || op == FASTCD_OP_QUADRATIC_NORM)
        out[0] = dot(x, op == FASTCD_OP_INNER ? y : x, n);
    else if (op == FASTCD_OP_RECIPROCAL) {
        /* The reciprocal conjugate(x)/Q(x) is defined only for Q(x) != 0, and
         * computing 1/Q(x) before the first store makes out == x safe. */
        q = dot(x, x, n);
        if (zero(q)) return FASTCD_ZERO_NORM;
        t = inverse(q);
        for (size_t i = 0; i < n; i++) out[i] = mul(i ? neg(x[i]) : x[i], t);
    } else if (op == FASTCD_OP_SQUARE || op == FASTCD_OP_ANTICOMMUTATOR) {
        // Save alpha, beta, and <X,Y> first, so that squares can run in place
        if (op == FASTCD_OP_SQUARE) y = x;
        alpha = x[0];
        beta = y[0];
        q = sub(mul(alpha, beta), dot(x + 1, y + 1, n - 1));
        if (op == FASTCD_OP_ANTICOMMUTATOR) q = add(q, q);
        for (size_t i = 1; i < n; i++) {
            t = add(mul(alpha, y[i]), mul(beta, x[i]));
            out[i] = op == FASTCD_OP_ANTICOMMUTATOR ? add(t, t) : t;
        }
        out[0] = q;
    } else if (op == FASTCD_OP_IMAG_CROSS || op == FASTCD_OP_COMMUTATOR) {
        /* X cross Y = [x,y]/2 is the imaginary part of the product of the
         * imaginary parts, so the product runs on copies of x and y whose
         * scalar coordinates are zero. Removing alpha Y + beta X from xy
         * instead would cancel, and lose X cross Y to rounding when the
         * scalar parts are large. The copies precede the scratch of the
         * product. */
        C zero = {0, 0};
        C* a = (C*)work;
        C* b = a + n;
        memcpy(a, x, n * sizeof(C));
        memcpy(b, y, n * sizeof(C));
        a[0] = zero;
        b[0] = zero;
        product(out, a, b, n, alg, (double*)(b + n));
        out[0] = zero;
        if (op == FASTCD_OP_COMMUTATOR) {
            for (size_t i = 1; i < n; i++) out[i] = add(out[i], out[i]);
        }
    } else if (op == FASTCD_OP_BASIS_LEFT || op == FASTCD_OP_BASIS_RIGHT) {
        // A basis product is a signed permutation of complete coefficients
        for (size_t i = 0; i < n; i++) {
            FastCDBasisProduct b;
            fastcd_basis_product(&b, n, op == FASTCD_OP_BASIS_LEFT ? index : i,
                    op == FASTCD_OP_BASIS_LEFT ? i : index);
            out[b.index] = b.sign < 0 ? neg(x[i]) : x[i];
        }
    } else {
        /* a holds the parenthesized product of each term, b keeps the first
         * term, and out receives the second before out = b - out. The four
         * products share the scratch after b. */
        C* a = (C*)work;
        C* b = a + n;
        double* scratch = (double*)(b + n);
        if (op == FASTCD_OP_ASSOCIATOR) {
            product(a, x, y, n, alg, scratch);
            product(b, a, z, n, alg, scratch);
            product(a, y, z, n, alg, scratch);
            product(out, x, a, n, alg, scratch);
        } else if (op == FASTCD_OP_LEFT_OPERATOR_COMMUTATOR) {
            product(a, y, z, n, alg, scratch);
            product(b, x, a, n, alg, scratch);
            product(a, x, z, n, alg, scratch);
            product(out, y, a, n, alg, scratch);
        } else {
            product(a, z, y, n, alg, scratch);
            product(b, a, x, n, alg, scratch);
            product(a, z, x, n, alg, scratch);
            product(out, a, y, n, alg, scratch);
        }
        for (size_t i = 0; i < n; i++) out[i] = sub(b[i], out[i]);
    }
    return FASTCD_SUCCESS;
}

// Multiply two complex elements with the requested algorithm
FastCDStatus fastcd_mul_with_algorithm_c128(C* out, const C* x, const C* y, size_t n,
        FastCDAlgorithm a, const FastCDWorkspaceF64* w) {
    return fastcd_apply_c128(out, x, y, NULL, n, FASTCD_OP_MULTIPLY, 0, a, w);
}

// Multiply two complex elements with AUTO
FastCDStatus fastcd_mul_c128(
        C* out, const C* x, const C* y, size_t n, const FastCDWorkspaceF64* w) {
    return fastcd_mul_with_algorithm_c128(out, x, y, n, FASTCD_ALGORITHM_AUTO, w);
}

// Return Q(x) = sum_i x_i^2 as one complex coefficient
FastCDStatus fastcd_quadratic_norm_c128(C* out, const C* x, size_t n) {
    return fastcd_apply_c128(out, x, NULL, NULL, n, FASTCD_OP_QUADRATIC_NORM, 0,
            FASTCD_ALGORITHM_AUTO, NULL);
}

// Validate a strided batch once, then reuse its scratch for each product
FastCDStatus fastcd_mul_batch_c128(C* out, size_t os, const C* x, size_t xs, const C* y,
        size_t ys, size_t count, size_t n, FastCDAlgorithm alg,
        const FastCDWorkspaceF64* w) {
    size_t need;
    FastCDStatus s = fastcd_workspace_size_c128(n, FASTCD_OP_MULTIPLY, &need);
    if (s) return s;
    if (!algorithm_supported(alg, n)) return FASTCD_UNSUPPORTED_ALGORITHM;
    if (!count) return FASTCD_SUCCESS;
    if (count == 1) return fastcd_mul_with_algorithm_c128(out, x, y, n, alg, w);
    if (os < n || (xs && xs < n) || (ys && ys < n)) return FASTCD_INVALID_STRIDE;
    if (!out || !x || !y || !w || !w->data) return FASTCD_NULL_POINTER;
    if (w->length < need) return FASTCD_INSUFFICIENT_WORKSPACE;
    /* Check that each span ends within SIZE_MAX bytes before computing its
     * byte length, which would otherwise wrap. */
    size_t limit = SIZE_MAX / sizeof(C);
    if (n > limit || count - 1 > (limit - n) / os ||
            (xs && count - 1 > (limit - n) / xs) ||
            (ys && count - 1 > (limit - n) / ys))
        return FASTCD_SIZE_OVERFLOW;
    size_t ob = ((count - 1) * os + n) * sizeof(C),
           xb = ((count - 1) * xs + n) * sizeof(C),
           yb = ((count - 1) * ys + n) * sizeof(C);
    if (overlap(out, ob, x, xb) || overlap(out, ob, y, yb) ||
            overlap(w->data, need * 8, out, ob) || overlap(w->data, need * 8, x, xb) ||
            overlap(w->data, need * 8, y, yb))
        return FASTCD_OVERLAPPING_BUFFERS;
    // Detect every rejected input overlap before any result is written
    for (size_t i = 0; i < count; i++)
        if (x + i * xs != y + i * ys &&
                overlap(x + i * xs, n * sizeof(C), y + i * ys, n * sizeof(C)))
            return FASTCD_OVERLAPPING_BUFFERS;
    /* The SIMD batch kernels take the leading products: quasilinear ones at
     * the dimensions that simd.h sets, and direct ones below dimension 16 */
    if (alg == FASTCD_ALGORITHM_AUTO) alg = fastcd_domain_auto_algorithm(n);
    size_t done = fastcd_simd_batch(alg == FASTCD_ALGORITHM_DIRECT
                ? FASTCD_SIMD_C128_DIRECT_BATCH
                : alg == FASTCD_ALGORITHM_OCTONION_RANK44
                ? FASTCD_SIMD_C128_OCTONION_BATCH : FASTCD_SIMD_C128_BATCH,
            (double*)(void*)out, os, (const double*)(const void*)x, xs,
            (const double*)(const void*)y, ys, count, n, w->data);
    for (size_t i = done; i < count; i++)
        product(out + i * os, x + i * xs, y + i * ys, n, alg, w->data);
    return FASTCD_SUCCESS;
}
