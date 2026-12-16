/*
 * Batches of direct products with a different product in each lane. It is
 * included by simd_impl.h, which instantiates the recursion of direct_impl.h
 * and its generated leaves at FastCDVec, so every lane performs the
 * operations of one scalar product with the same FASTCD_DIRECT_LEAF. After
 * the planes of the operands and the result, the recursion takes as many
 * vectors of scratch as a scalar product takes doubles, less than 2N.
 */

// Evaluate a strided batch of direct products, one product per lane
static void direct_simd_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    simd_plane_batch(out, out_stride, x, x_stride, y, y_stride, count,
            dimension, workspace, FASTCD_VEC(direct_recursive));
}
