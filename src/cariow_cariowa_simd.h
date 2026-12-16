/*
 * Batches of Cariow-Cariowa products with a different product in each lane.
 * It is included by simd_impl.h, which instantiates the generated
 * straight-line kernels and the table-driven kernel of cariow_cariowa_impl.h
 * at FastCDVec, so every lane performs the operations of one scalar product,
 * with the same choice between the two kernels at FASTCD_CC_LEAF. Single
 * products run the scalar code, for the reason given in cariow_cariowa.c.
 */

// Evaluate a batch of products of dimension 16 with the generated leaf
static FASTCD_NOINLINE FASTCD_SIMD_FLATTEN void cc_simd_batch_16(
        double* restrict out, size_t out_stride, const double* x,
        size_t x_stride, const double* y, size_t y_stride, size_t count) {
    simd_leaf_batch(out, out_stride, x, x_stride, y, y_stride, count, 16,
            FASTCD_VEC(cc_mul_16));
}

// Evaluate a batch of products of dimension 32 with the generated leaf
static FASTCD_NOINLINE FASTCD_SIMD_FLATTEN void cc_simd_batch_32(
        double* restrict out, size_t out_stride, const double* x,
        size_t x_stride, const double* y, size_t y_stride, size_t count) {
    simd_leaf_batch(out, out_stride, x, x_stride, y, y_stride, count, 32,
            FASTCD_VEC(cc_mul_32));
}

/* The leaf of dimension 64 keeps several times more values live than there
 * are registers, so most of them pass through memory wherever its planes
 * are, and compiling it into the packing loop, as the batches above do,
 * measured no faster. It runs out of line, on planes in the packing
 * storage. */
// Multiply FASTCD_SIMD_LANES pairs of dimension-64 elements, out of line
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

/* Each straight-line dimension has its own copy of the packing loops, with
 * a length the compiler knows. The batches at the straight-line dimensions
 * through FASTCD_SIMD_LEAF_MAX keep their planes in their own frames and
 * receive no workspace, as simd_batch_in_frame in simd.c decides; the
 * others keep their planes in the packing storage that simd.c provides. */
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
