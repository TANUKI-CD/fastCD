#include <stdint.h>

#include "fastcd_internal.h"
#include "simd.h"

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
 * This file holds the scalar recursion, which every build has. In builds
 * with SIMD kernels, single products and alternating products from
 * dimension FASTCD_SIMD_QL_MIN, and batches from FASTCD_SIMD_BATCH_MIN
 * through FASTCD_SIMD_QL_BATCH_MAX, run the kernels of quasilinear_simd.h,
 * which return the result of the scalar recursion.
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

/* Products through the full leaf run the generated straight-line code
 * without consulting the SIMD dispatch. */
// Evaluate one complete quasilinear product without validation
void fastcd_quasilinear_mul(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace) {
    if (dimension > FASTCD_QL_FULL_LEAF) {
        FastCDSimdProduct* kernel = fastcd_simd_product(FASTCD_SIMD_QL_MUL,
                dimension);

        if (kernel != NULL) {
            kernel(out, x, y, dimension, workspace);
            return;
        }
    }
    fastcd_ql_mul_recursive(out, x, y, dimension, workspace);
}

// Compute one quasilinear alternating product without validation
void fastcd_quasilinear_cross(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace) {
    if (dimension > FASTCD_QL_FULL_LEAF) {
        FastCDSimdProduct* kernel = fastcd_simd_product(FASTCD_SIMD_QL_CROSS,
                dimension);

        if (kernel != NULL) {
            kernel(out, x, y, dimension, workspace);
            return;
        }
    }
    fastcd_ql_cross_recursive(out, x, y, dimension, workspace);
}

/* Products above the full leaf go through fastcd_quasilinear_mul, and so
 * through the single-product SIMD kernel where there is one. In SIMD builds
 * the function is out of line, so that the register allocation of its loops
 * does not depend on the SIMD dispatch in fastcd_quasilinear_mul_batch. */
// Evaluate a validated batch one product at a time
#if FASTCD_HAVE_SIMD
__attribute__((noinline))
#endif
static void ql_scalar_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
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

/* fastcd_simd_batch evaluates the leading products in whole groups of
 * lanes, and ql_scalar_batch the rest, which is the whole batch at a
 * dimension without a batch kernel. */
// Evaluate a validated strided batch of quasilinear products
void fastcd_quasilinear_mul_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    size_t done = fastcd_simd_batch(FASTCD_SIMD_QL_BATCH, out, out_stride, x,
            x_stride, y, y_stride, count, dimension, workspace);

    if (done == count) return;
    ql_scalar_batch(out + done * out_stride, out_stride, x + done * x_stride,
            x_stride, y + done * y_stride, y_stride, count - done, dimension,
            workspace);
}

// Return the scratch length of one call of the kernel C_k
static size_t complex_workspace(size_t dimension) {
    size_t total = 0;

    while (dimension > 8 && dimension > FASTCD_QL_COMPLEX_LEAF) {
        total += 2 * dimension;
        dimension >>= 1;
    }
    return total;
}

/* The scalar recursion needs the scratch of the kernel C_(n-1). A build with
 * SIMD kernels asks for the larger of that and the scratch of the
 * single-product kernel, so that one length serves whichever code runs.
 * The length serves batches too, because the batch kernels take no
 * workspace from the caller. */
// Return the scratch length of the quasilinear and alternating products
size_t fastcd_quasilinear_workspace(size_t dimension) {
    size_t scalar;
    size_t simd;

    if (dimension <= FASTCD_QL_FULL_LEAF) return 0;
    scalar = complex_workspace(dimension >> 1);
    simd = fastcd_simd_product_workspace(FASTCD_SIMD_QL_MUL, dimension);
    return simd > scalar ? simd : scalar;
}
