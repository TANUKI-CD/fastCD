#include "fastcd_internal.h"
#include "simd.h"

/*
 * FASTCD_ALGORITHM_OCTONION_RANK44, the product of two octonions by the
 * generated kernel of generated/octonion_kernels.h, single and in batches.
 * The kernel is a fixed
 * bilinear algorithm of rank 44 with 104 operations, where the direct
 * product has 120, and it adds coordinates of an operand before it
 * multiplies, so its results can differ from those of the direct product in
 * the last bits.
 *
 * This file holds the scalar code, which every build has. In builds with
 * SIMD kernels, batches of two or more products put a different product in
 * each lane of the kernels of octonion_simd.h, with the same arithmetic in
 * each lane as a single product.
 */

#define FASTCD_REAL double
#define FASTCD_ZERO 0.0
#define FASTCD_NAME(name) fastcd_##name
#include "generated/octonion_kernels.h"
#undef FASTCD_NAME
#undef FASTCD_ZERO
#undef FASTCD_REAL

// Evaluate one octonion product after validation
void fastcd_octonion_mul(double* restrict out, const double* x,
        const double* y) {
    FastCDSimdProduct* kernel = fastcd_simd_product(FASTCD_SIMD_OCTONION_MUL, 8);

    if (kernel != NULL) {
        kernel(out, x, y, 8, NULL);
        return;
    }
    fastcd_octonion_mul_8(out, x, y);
}

/* In SIMD builds the function is out of line, so that the register
 * allocation of its loop does not depend on the SIMD dispatch in
 * fastcd_octonion_mul_batch. */
// Evaluate a validated batch one product at a time
#if FASTCD_HAVE_SIMD
__attribute__((noinline))
#endif
static void octonion_scalar_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count) {
    for (size_t i = 0; i < count; i++) {
        fastcd_octonion_mul_8(out + i * out_stride, x + i * x_stride,
                y + i * y_stride);
    }
}

// Evaluate a validated strided batch of octonion products
void fastcd_octonion_mul_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count) {
    size_t done = fastcd_simd_batch(FASTCD_SIMD_OCTONION_BATCH, out,
            out_stride, x, x_stride, y, y_stride, count, 8, NULL);

    if (done == count) return;
    octonion_scalar_batch(out + done * out_stride, out_stride,
            x + done * x_stride, x_stride, y + done * y_stride, y_stride,
            count - done);
}
