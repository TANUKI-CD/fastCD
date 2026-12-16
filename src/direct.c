#include "fastcd_internal.h"
#include "simd.h"

/*
 * Direct multiplication of real elements, single and in batches, and its
 * scratch length. Products through FASTCD_DIRECT_LEAF run generated
 * straight-line leaves, and larger ones the recursion of direct_impl.h, in
 * which a level of dimension K uses K scratch coefficients. Because the
 * leaves add the terms of each coordinate in one chain rather than by the
 * recursion, FASTCD_DIRECT_LEAF can change the last bits of a result.
 *
 * This file holds the scalar code, which every build has. In builds with
 * SIMD kernels, batches of two or more products from dimension
 * FASTCD_SIMD_BATCH_MIN, or FASTCD_SIMD_DIRECT_PAIR_MIN where the kernels
 * have 2 lanes, put a different product in each lane of the kernels of
 * direct_simd.h, with the same arithmetic in each lane as a single product.
 */

#ifndef FASTCD_DIRECT_LEAF
#define FASTCD_DIRECT_LEAF 16
#endif
#if FASTCD_DIRECT_LEAF != 8 && FASTCD_DIRECT_LEAF != 16 && FASTCD_DIRECT_LEAF != 32
#error "FASTCD_DIRECT_LEAF must be 8, 16, or 32"
#endif

#define FASTCD_REAL double
#define FASTCD_ZERO 0.0
#define FASTCD_NAME(name) fastcd_##name
#include "generated/direct_kernels.h"
#include "direct_impl.h"
#undef FASTCD_NAME
#undef FASTCD_ZERO
#undef FASTCD_REAL

// Evaluate one direct product after validation
void fastcd_direct_mul(double* restrict out, const double* x, const double* y,
        size_t dimension, double* restrict workspace) {
    fastcd_direct_recursive(out, x, y, dimension, workspace);
}

// Multiply a validated batch with the scalar kernels, out of line in SIMD
// builds so the loop's register allocation stays independent of SIMD dispatch
#if FASTCD_HAVE_SIMD
__attribute__((noinline))
#endif
static void direct_scalar_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
#define FASTCD_DIRECT_BATCH(kernel) \
    for (size_t i = 0; i < count; i++) { \
        kernel(out + i * out_stride, x + i * x_stride, y + i * y_stride); \
    } \
    return
    // Generated leaves through the leaf cutoff
    switch (dimension) {
        case 1: FASTCD_DIRECT_BATCH(fastcd_direct_mul_1);
        case 2: FASTCD_DIRECT_BATCH(fastcd_direct_mul_2);
        case 4: FASTCD_DIRECT_BATCH(fastcd_direct_mul_4);
        case 8: FASTCD_DIRECT_BATCH(fastcd_direct_mul_8);
#if FASTCD_DIRECT_LEAF >= 16
        case 16: FASTCD_DIRECT_BATCH(fastcd_direct_mul_16);
#endif
#if FASTCD_DIRECT_LEAF >= 32
        case 32: FASTCD_DIRECT_BATCH(fastcd_direct_mul_32);
#endif
        default: break;
    }
#undef FASTCD_DIRECT_BATCH
    // Recursive products above the leaf cutoff
    for (size_t i = 0; i < count; i++) {
        fastcd_direct_recursive(out + i * out_stride, x + i * x_stride,
                y + i * y_stride, dimension, workspace);
    }
}

/* The SIMD kernels take the leading products in whole groups, one product
 * per lane, and direct_scalar_batch evaluates whatever they leave, which is
 * the whole batch below their dimensions. */
// Evaluate a validated strided batch of direct products
void fastcd_direct_mul_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    size_t done = fastcd_simd_batch(FASTCD_SIMD_DIRECT_BATCH, out, out_stride,
            x, x_stride, y, y_stride, count, dimension, workspace);

    if (done == count) return;
    direct_scalar_batch(out + done * out_stride, out_stride,
            x + done * x_stride, x_stride, y + done * y_stride, y_stride,
            count - done, dimension, workspace);
}

/* The recursion needs K scratch coefficients at each level of dimension K
 * above the leaves. A build with SIMD kernels asks for the larger of that
 * and the packing storage of a batch kernel that exceeds its stack buffer,
 * so that one length serves single products and batches. */
// Return the scratch length used by the direct product
size_t fastcd_direct_workspace(size_t dimension) {
    size_t simd = fastcd_simd_batch_workspace(FASTCD_SIMD_DIRECT_BATCH,
            dimension);
    size_t total = 0;

    while (dimension > FASTCD_DIRECT_LEAF) {
        total += dimension;
        dimension >>= 1;
    }
    return simd > total ? simd : total;
}
