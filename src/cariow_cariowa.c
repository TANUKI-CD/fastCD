#include <stdint.h>
#include <string.h>

#include "fastcd_internal.h"
#include "simd.h"
#include "generated/cariow_cariowa_masks.h"

#if defined(__GNUC__) || defined(__clang__)
#define FASTCD_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define FASTCD_NOINLINE __declspec(noinline)
#else
#define FASTCD_NOINLINE
#endif

/*
 * Cariow-Cariowa multiplication of real elements of dimension 1 through 1024,
 * single and in batches, and the choice among its kernels.
 *
 * The method first computes the unsigned XOR convolution
 * c_k = sum_i x_i y_(i xor k) as c = H((Hx) odot (Hy)) / N, where H is the
 * unnormalized Walsh-Hadamard transform, H[r, s] = (-1)^(r . s) with the
 * bitwise dot product taken modulo 2, and odot is the coordinatewise product.
 * Coordinate k of the product is
 * z_k = sum_i sigma_N(i, i xor k) x_i y_(i xor k), so it differs from c_k
 * only in the terms of sign -1. For k > 0 these are the terms with i in
 * M_k = {i : sigma_N(i, i xor k) = -1}, so that z_k = c_k - 2 S_k with
 * S_k = sum_(i in M_k) x_i y_(i xor k). For k = 0 every term except i = 0
 * has sign -1, so the kernels take M_0 = {0} instead and compute
 * z_0 = -(c_0 - 2 S_0), with one correction product in place of N - 1.
 *
 * Through FASTCD_CC_LEAF (64 by default), products run generated
 * straight-line kernels with every M_k fixed in the code. Above it, where
 * unrolled code would grow with N^2, the table-driven kernel of
 * cariow_cariowa_impl.h computes the same stages in loops, reading M_k from
 * generated bit masks and adding the terms of S_k in interleaved chains
 * rather than one, so FASTCD_CC_LEAF can change the last bits of a result.
 *
 * In builds with SIMD kernels, batches of two or more products from
 * dimension 16 put a different product in each lane of the kernels of
 * cariow_cariowa_simd.h, with the same arithmetic in each lane as a single
 * product. They run with as many lanes as the packing storage of
 * fastcd_simd_batch holds, which is 2 at dimension 512 and none at 1024,
 * where the batch is scalar. Single products run a scalar kernel, because
 * the corrections of adjacent outputs use different subsets of the terms
 * and cannot share lanes. The optional build FASTCD_CC_DOUBLING=1 instead
 * evaluates dimensions 16 through 64, single products included, by one
 * doubling step whose four half-dimensional products run two per lane
 * (cc_doubling_mul); it is a different arithmetic schedule from the method
 * above and is off by default.
 */

#if FASTCD_CC_LEAF != 8 && FASTCD_CC_LEAF != 16 && FASTCD_CC_LEAF != 32 \
        && FASTCD_CC_LEAF != 64
#error "FASTCD_CC_LEAF must be 8, 16, 32, or 64"
#endif
#ifndef FASTCD_CC_DOUBLING
#define FASTCD_CC_DOUBLING 0
#endif
#if FASTCD_CC_DOUBLING && !FASTCD_HAVE_SIMD
#error "FASTCD_CC_DOUBLING requires the two-lane SIMD type"
#endif
#if FASTCD_CC_DOUBLING
static void cc_doubling_mul(double* restrict out, const double* x,
        const double* y, size_t dimension);
#endif
static FASTCD_NOINLINE void cc_table_single(double* restrict out,
        const double* x, const double* y, size_t dimension,
        double* restrict workspace);
static FASTCD_NOINLINE void cc_table_batch(double* restrict out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension,
        double* restrict workspace);

// Return the sign-correction table of a dimension from 16 through 1024
const uint64_t* fastcd_cc_mask_table(size_t dimension) {
    // Row k encodes M_k, with basis signs evaluated by the generator
    switch (dimension) {
        case 16: return &fastcd_cc_mask_16[0][0];
        case 32: return &fastcd_cc_mask_32[0][0];
        case 64: return &fastcd_cc_mask_64[0][0];
        case 128: return &fastcd_cc_mask_128[0][0];
        case 256: return &fastcd_cc_mask_256[0][0];
        case 512: return &fastcd_cc_mask_512[0][0];
        case 1024: return &fastcd_cc_mask_1024[0][0];
        default: return NULL;
    }
}

#define FASTCD_REAL double
#define FASTCD_ZERO 0.0
#define FASTCD_NAME(name) fastcd_##name
#include "generated/cariow_cariowa_kernels.h"
#include "cariow_cariowa_impl.h"
#undef FASTCD_NAME
#undef FASTCD_ZERO
#undef FASTCD_REAL

#if FASTCD_CC_DOUBLING
// Two doubles, one per lane, for the two products of a doubling step
typedef double FastCDPair __attribute__((vector_size(16)));

#define FASTCD_REAL FastCDPair
#define FASTCD_ZERO ((FastCDPair){0.0, 0.0})
#define FASTCD_NAME(name) fastcd_pair_##name
#include "generated/cariow_cariowa_kernels.h"
#undef FASTCD_NAME
#undef FASTCD_ZERO
#undef FASTCD_REAL
#endif

// Report whether a Cariow-Cariowa kernel exists for a valid dimension
bool fastcd_cc_supported(size_t dimension) {
    return dimension >= 1 && dimension <= FASTCD_CARIOW_CARIOWA_MAX_DIMENSION;
}

// Evaluate one Cariow-Cariowa product after validation
void fastcd_cc_mul(double* restrict out, const double* x, const double* y,
        size_t dimension, double* restrict workspace) {
#if FASTCD_CC_DOUBLING
    if (dimension >= 16 && dimension <= 64) {
        cc_doubling_mul(out, x, y, dimension);
        return;
    }
#endif
    if (dimension > FASTCD_CC_LEAF) {
        cc_table_single(out, x, y, dimension, workspace);
        return;
    }
    switch (dimension) {
        case 1: fastcd_cc_mul_1(out, x, y); return;
        case 2: fastcd_cc_mul_2(out, x, y); return;
        case 4: fastcd_cc_mul_4(out, x, y); return;
        case 8: fastcd_cc_mul_8(out, x, y); return;
        case 16: fastcd_cc_mul_16(out, x, y); return;
        case 32: fastcd_cc_mul_32(out, x, y); return;
        case 64: fastcd_cc_mul_64(out, x, y); return;
        default: return;
    }
}

#if FASTCD_CC_DOUBLING
// Evaluate two independent products in the lanes of the generated SIMD kernel
static void cc_pair_mul(FastCDPair* restrict out, const FastCDPair* x,
        const FastCDPair* y, size_t dimension) {
    switch (dimension) {
        case 8: fastcd_pair_cc_mul_8(out, x, y); return;
        case 16: fastcd_pair_cc_mul_16(out, x, y); return;
        case 32: fastcd_pair_cc_mul_32(out, x, y); return;
        default: return;
    }
}
#endif

/* The table-driven paths are separate non-inlined functions so that
 * fastcd_cc_mul and fastcd_cc_mul_batch, which inline the straight-line
 * kernels, stay compact. */

// Evaluate one table-driven product above the straight-line dimensions
static FASTCD_NOINLINE void cc_table_single(double* restrict out,
        const double* x, const double* y, size_t dimension,
        double* restrict workspace) {
    fastcd_cc_table_mul(out, x, y, dimension, fastcd_cc_mask_table(dimension),
            workspace);
}

// Evaluate a validated batch of table-driven products
static FASTCD_NOINLINE void cc_table_batch(double* restrict out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension,
        double* restrict workspace) {
    const uint64_t* masks = fastcd_cc_mask_table(dimension);

    for (size_t i = 0; i < count; i++) {
        fastcd_cc_table_mul(out + i * out_stride, x + i * x_stride,
                y + i * y_stride, dimension, masks, workspace);
    }
}

#if FASTCD_CC_DOUBLING
/*
 * The doubling step (a, b)(c, d) = (ac - conjugate(d) b, da + b conjugate(c))
 * needs four half-dimensional products, which two paired calls evaluate, the
 * first with lanes (ac, da) and the second with lanes (conjugate(d) b,
 * b conjugate(c)). The six packed arrays of half pairs take 3N pairs in all,
 * at most 3 KiB at dimension 64.
 */
// Evaluate one product of dimension 16 to 64 through a doubling step
static void cc_doubling_mul(double* restrict out, const double* x,
        const double* y, size_t dimension) {
    FastCDPair storage[3 * 64];
    size_t half = dimension >> 1;
    FastCDPair* left_first = storage;
    FastCDPair* right_first = storage + half;
    FastCDPair* left_second = storage + 2 * half;
    FastCDPair* right_second = storage + 3 * half;
    FastCDPair* first = storage + 4 * half;
    FastCDPair* second = storage + 5 * half;
    const double* a = x;
    const double* b = x + half;
    const double* c = y;
    const double* d = y + half;

    // Pack the scalar coordinates, which conjugation fixes
    left_first[0] = (FastCDPair){a[0], d[0]};
    right_first[0] = (FastCDPair){c[0], a[0]};
    left_second[0] = (FastCDPair){d[0], b[0]};
    right_second[0] = (FastCDPair){b[0], c[0]};
    // Negate the imaginary coordinates of d and c for their conjugates
    for (size_t i = 1; i < half; i++) {
        left_first[i] = (FastCDPair){a[i], d[i]};
        right_first[i] = (FastCDPair){c[i], a[i]};
        left_second[i] = (FastCDPair){-d[i], b[i]};
        right_second[i] = (FastCDPair){b[i], -c[i]};
    }
    // Evaluate the four half-dimensional products in two paired calls
    cc_pair_mul(first, left_first, right_first, half);
    cc_pair_mul(second, left_second, right_second, half);
    // Return (ac - conjugate(d) b, da + b conjugate(c))
    for (size_t i = 0; i < half; i++) {
        out[i] = first[i][0] - second[i][0];
        out[half + i] = first[i][1] + second[i][1];
    }
}
#endif

// Evaluate a validated batch with the scalar kernels, out of line in SIMD
// builds so the loop's register allocation stays independent of SIMD dispatch
#if FASTCD_HAVE_SIMD
__attribute__((noinline))
#endif
static void cc_scalar_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    if (dimension > FASTCD_CC_LEAF) {
        cc_table_batch(out, out_stride, x, x_stride, y, y_stride, count,
                dimension, workspace);
        return;
    }
#define FASTCD_CC_BATCH(kernel) \
    for (size_t i = 0; i < count; i++) { \
        kernel(out + i * out_stride, x + i * x_stride, y + i * y_stride); \
    } \
    return
    switch (dimension) {
        case 1: FASTCD_CC_BATCH(fastcd_cc_mul_1);
        case 2: FASTCD_CC_BATCH(fastcd_cc_mul_2);
        case 4: FASTCD_CC_BATCH(fastcd_cc_mul_4);
        case 8: FASTCD_CC_BATCH(fastcd_cc_mul_8);
        case 16: FASTCD_CC_BATCH(fastcd_cc_mul_16);
        case 32: FASTCD_CC_BATCH(fastcd_cc_mul_32);
        case 64: FASTCD_CC_BATCH(fastcd_cc_mul_64);
        default: return;
    }
#undef FASTCD_CC_BATCH
}

/* Outside the optional doubling build, the SIMD kernels take the leading
 * products in whole groups, one product per lane, and cc_scalar_batch
 * evaluates whatever they leave. */
// Evaluate a validated strided batch of Cariow-Cariowa products
void fastcd_cc_mul_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace) {
    size_t done;

#if FASTCD_CC_DOUBLING
    // Each product follows the single-product schedule, so batches match it
    if (dimension >= 16 && dimension <= 64) {
        for (size_t i = 0; i < count; i++) {
            cc_doubling_mul(out + i * out_stride, x + i * x_stride,
                    y + i * y_stride, dimension);
        }
        return;
    }
#endif
    done = fastcd_simd_batch(FASTCD_SIMD_CC_BATCH, out, out_stride, x, x_stride,
            y, y_stride, count, dimension, workspace);
    if (done == count) return;
    cc_scalar_batch(out + done * out_stride, out_stride, x + done * x_stride,
            x_stride, y + done * y_stride, y_stride, count - done, dimension,
            workspace);
}
