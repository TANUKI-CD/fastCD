#include <stdint.h>

#include "fastcd_internal.h"
#include "pair.h"

/*
 * Quasilinear multiplication of real elements: single products, alternating
 * products, and batches, and the scratch lengths they need. The algorithm is
 * the one of docs/mathematics.md: a product is completed from the
 * alternating product X cross Y of the imaginary parts, which the one-call
 * root reduces to one call of the kernel C_(n-1), and each call of C_k above
 * the leaves makes two calls of half the dimension, so a product takes
 * O(N log N) operations and O(N) scratch.
 *
 * Generated straight-line code ends the recursion: complete products and
 * alternating products through FASTCD_QL_FULL_LEAF, and calls of the kernel
 * through max(8, FASTCD_QL_COMPLEX_LEAF), where dimension 8 is the octonion
 * leaf. When FASTCD_SUM_BLOCK has its default value of 8, the generated code
 * performs the same operations as the recursion, so the two cutoffs change
 * the speed but not the result.
 *
 * In builds with the two-lane SIMD type, a single product or alternating
 * product above the full leaf runs quasilinear_simd.h, and batches of two or
 * more products at dimensions 16 through FASTCD_PAIR_MAX_DIMENSION evaluate
 * two products at a time, one per lane, through the paired instantiation of
 * quasilinear_impl.h. Both perform the same operations in each lane as the
 * scalar recursion, so neither changes the result.
 */

#ifndef FASTCD_QL_COMPLEX_LEAF
#define FASTCD_QL_COMPLEX_LEAF 8
#endif
#ifndef FASTCD_QL_FULL_LEAF
#define FASTCD_QL_FULL_LEAF 16
#endif
#if FASTCD_QL_COMPLEX_LEAF != 4 && FASTCD_QL_COMPLEX_LEAF != 8 && FASTCD_QL_COMPLEX_LEAF != 16
#error "FASTCD_QL_COMPLEX_LEAF must be 4, 8, or 16"
#endif
#if FASTCD_QL_FULL_LEAF != 8 && FASTCD_QL_FULL_LEAF != 16 && FASTCD_QL_FULL_LEAF != 32
#error "FASTCD_QL_FULL_LEAF must be 8, 16, or 32"
#endif

#define FASTCD_REAL double
#define FASTCD_ZERO 0.0
#define FASTCD_NAME(name) fastcd_##name
#include "generated/quasilinear_kernels.h"
#include "quasilinear_impl.h"
#undef FASTCD_NAME
#undef FASTCD_ZERO
#undef FASTCD_REAL

#if FASTCD_HAVE_PAIR
#define FASTCD_REAL FastCDPair
#define FASTCD_ZERO ((FastCDPair){0.0, 0.0})
#define FASTCD_NAME(name) fastcd_pair_##name
#include "generated/quasilinear_kernels.h"
#include "quasilinear_impl.h"
#undef FASTCD_NAME
#undef FASTCD_ZERO
#undef FASTCD_REAL
#include "quasilinear_simd.h"
#endif

// Evaluate one complete quasilinear product without validation
void fastcd_quasilinear_mul(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace) {
#if FASTCD_HAVE_PAIR
    if (dimension > FASTCD_QL_FULL_LEAF) {
        ql_simd_cross_recursive(out, x, y, dimension, workspace);
        ql_simd_reconstruct(out, x, y, dimension);
        return;
    }
#endif
    fastcd_ql_mul_recursive(out, x, y, dimension, workspace);
}

// Compute one quasilinear alternating product without validation
void fastcd_quasilinear_cross(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace) {
#if FASTCD_HAVE_PAIR
    if (dimension > FASTCD_QL_FULL_LEAF) {
        ql_simd_cross_recursive(out, x, y, dimension, workspace);
        return;
    }
#endif
    fastcd_ql_cross_recursive(out, x, y, dimension, workspace);
}

// Evaluate a validated strided batch of quasilinear products
void fastcd_quasilinear_mul_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
#if FASTCD_HAVE_PAIR
    if (count >= 2 && dimension >= 16
            && dimension <= FASTCD_PAIR_MAX_DIMENSION) {
        size_t paired = fastcd_pair_batch(out, out_stride, x, x_stride, y,
                y_stride, count, dimension, fastcd_pair_ql_mul_recursive);

        if (paired != count) {
            fastcd_quasilinear_mul(out + paired * out_stride,
                    x + paired * x_stride, y + paired * y_stride, dimension,
                    workspace);
        }
        return;
    }
#endif
#define FASTCD_QL_BATCH(kernel) \
    for (size_t i = 0; i < count; i++) { \
        kernel(out + i * out_stride, x + i * x_stride, y + i * y_stride); \
    } \
    return
    switch (dimension) {
        case 1: FASTCD_QL_BATCH(fastcd_ql_mul_1);
        case 2: FASTCD_QL_BATCH(fastcd_ql_mul_2);
        case 4: FASTCD_QL_BATCH(fastcd_ql_mul_4);
        case 8: FASTCD_QL_BATCH(fastcd_ql_mul_8);
#if FASTCD_QL_FULL_LEAF >= 16
        case 16: FASTCD_QL_BATCH(fastcd_ql_mul_16);
#endif
#if FASTCD_QL_FULL_LEAF >= 32
        case 32: FASTCD_QL_BATCH(fastcd_ql_mul_32);
#endif
        default:
            break;
    }
#undef FASTCD_QL_BATCH
    for (size_t i = 0; i < count; i++) {
        fastcd_quasilinear_mul(out + i * out_stride, x + i * x_stride,
                y + i * y_stride, dimension, workspace);
    }
}

// Return the scratch length of one call to the complex kernel
static size_t complex_workspace(size_t dimension) {
    size_t total = 0;

    while (dimension > 8 && dimension > FASTCD_QL_COMPLEX_LEAF) {
        total += 2 * dimension;
        dimension >>= 1;
    }
    return total;
}

#if FASTCD_HAVE_PAIR
// Return the scratch length of the SIMD top call in doubles: an alignment
// word, six pair planes, and the scratch of the paired recursive calls
static size_t simd_complex_workspace(size_t dimension) {
    if (dimension <= 8 || dimension <= FASTCD_QL_COMPLEX_LEAF) return 0;
    return 1 + 6 * dimension + 2 * complex_workspace(dimension >> 1);
}
#endif

// Return the scratch length of the quasilinear and alternating products
size_t fastcd_quasilinear_workspace(size_t dimension) {
    if (dimension <= FASTCD_QL_FULL_LEAF) return 0;
#if FASTCD_HAVE_PAIR
    return simd_complex_workspace(dimension >> 1);
#else
    return complex_workspace(dimension >> 1);
#endif
}
