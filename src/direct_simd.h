/*
 * Batches of direct products with a different product in each lane. It is
 * included by simd_impl.h, which instantiates the recursion of direct_impl.h
 * and its generated leaves at the lane type, so every lane performs the
 * operations of one scalar product, for the same value of
 * FASTCD_DIRECT_LEAF. The scratch of the recursion is that of the scalar
 * product in vectors, less than 2N of them after the three planes of the
 * operands and the result.
 */

// Evaluate a strided batch of direct products, one product per lane
static void direct_simd_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    simd_plane_batch(out, out_stride, x, x_stride, y, y_stride, count,
            dimension, workspace, FASTCD_VEC(direct_recursive));
}
