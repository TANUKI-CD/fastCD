/*
 * Octonion products by the kernel of rank 44 on the lane types. It is
 * included by simd_impl.h, which instantiates the generated kernel at
 * FastCDVec. A batch puts a different product in each lane, so every lane
 * performs the operations of one scalar product. A single product instead
 * runs the kernel of generated/octonion_simd_kernels.h, which puts the
 * output coordinates of one product in the lanes and returns the same bits.
 */

#include "generated/octonion_simd_kernels.h"

// Multiply two octonions, with the signature of a single-product kernel
static void octonion_simd_mul(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace) {
    (void)dimension;
    (void)workspace;
    octonion_simd_single(out, x, y);
}

FASTCD_SIMD_LEAF_BATCH(octonion_simd_batch_8, 8, octonion_mul_8)

/* simd.c calls this kernel only at dimension 8, and gives it no
 * workspace. */
// Evaluate a strided batch of octonion products, one product per lane
static void octonion_simd_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    (void)dimension;
    (void)workspace;
    octonion_simd_batch_8(out, out_stride, x, x_stride, y, y_stride, count);
}
