/*
 * Batches of Cariow-Cariowa products with a different product in each lane.
 * It is included by simd_impl.h, which instantiates the generated
 * straight-line kernels and the table-driven kernel of cariow_cariowa_impl.h
 * at the lane type, so every lane performs the operations of one scalar
 * product, with the same choice between the two kernels at FASTCD_CC_LEAF.
 * Single products stay scalar, for the reason given in cariow_cariowa.c.
 */

// Evaluate a batch of products of dimension 16 through the generated leaf
static FASTCD_NOINLINE FASTCD_SIMD_FLATTEN void cc_simd_batch_16(
        double* restrict out, size_t out_stride, const double* x,
        size_t x_stride, const double* y, size_t y_stride, size_t count) {
    simd_leaf_batch(out, out_stride, x, x_stride, y, y_stride, count, 16,
            FASTCD_VEC(cc_mul_16));
}

// Evaluate a batch of products of dimension 32 through the generated leaf
static FASTCD_NOINLINE FASTCD_SIMD_FLATTEN void cc_simd_batch_32(
        double* restrict out, size_t out_stride, const double* x,
        size_t x_stride, const double* y, size_t y_stride, size_t count) {
    simd_leaf_batch(out, out_stride, x, x_stride, y, y_stride, count, 32,
            FASTCD_VEC(cc_mul_32));
}

/* At dimension 64 the leaf holds several times more values than there are
 * registers, so most of them live in memory wherever the planes are, and the
 * leaf was no faster compiled into the packing loop. It runs out of line on
 * planes in the workspace. */
// Multiply FASTCD_SIMD_LANES pairs of dimension 64, in its own stack frame
static FASTCD_NOINLINE void cc_simd_mul_64(FastCDVec* restrict out,
        const FastCDVec* x, const FastCDVec* y, size_t dimension,
        FastCDVec* restrict scratch) {
    (void)dimension;
    (void)scratch;
    FASTCD_VEC(cc_mul_64)(out, x, y);
}

// Multiply FASTCD_SIMD_LANES pairs of elements with the table-driven kernel
static void cc_simd_table_mul(FastCDVec* restrict out, const FastCDVec* x,
        const FastCDVec* y, size_t dimension, FastCDVec* restrict scratch) {
    FASTCD_VEC(cc_table_mul)(out, x, y, dimension,
            fastcd_cc_mask_table(dimension), scratch);
}

/* Each straight-line dimension has its own copy of the packing loops, whose
 * length the compiler then knows. Only the batch at dimension 64 and the
 * table-driven batches use the workspace. */
// Evaluate a strided batch of Cariow-Cariowa products, one product per lane
static void cc_simd_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    if (dimension > FASTCD_CC_LEAF) {
        simd_plane_batch(out, out_stride, x, x_stride, y, y_stride, count,
                dimension, workspace, cc_simd_table_mul);
        return;
    }
    switch (dimension) {
        case 16:
            cc_simd_batch_16(out, out_stride, x, x_stride, y, y_stride, count);
            return;
        case 32:
            cc_simd_batch_32(out, out_stride, x, x_stride, y, y_stride, count);
            return;
        case 64:
            simd_plane_batch(out, out_stride, x, x_stride, y, y_stride, count,
                    64, workspace, cc_simd_mul_64);
            return;
        default:
            return;
    }
}
