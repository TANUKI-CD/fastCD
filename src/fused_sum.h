#ifndef FASTCD_FUSED_SUM_H
#define FASTCD_FUSED_SUM_H

#include <stdbool.h>
#include <stddef.h>

/*
 * The private interface between fastcd.c and the kernels of the fused sums.
 * A fused sum accumulates the coordinatewise products of a bilinear
 * multiplication algorithm over all elements and applies the algorithm's
 * output map Out once, to the accumulated sums, as docs/mathematics.md
 * describes.
 */

// Elements accumulated before the accumulators are next written to memory
#define FASTCD_FUSED_CHUNK ((size_t)64)

/* The distance in doubles between consecutive rows of an operand block, in
 * which the kernels store each coordinate of up to FASTCD_FUSED_CHUNK elements
 * as one row. The eight spare doubles keep the rows from lying a power of two
 * apart, which would place many of them in the same cache set. */
#define FASTCD_FUSED_PITCH (FASTCD_FUSED_CHUNK + 8)

/* An affine map that the kernels apply to each coordinate of an operand's
 * elements as they read them: coordinate i becomes
 * (((v * pre[i]) - shift[i]) - offset[i]) * scale[i], evaluated in that
 * order, and a step whose array is NULL is skipped. The public sums set shift
 * and scale from FastCDSumMapF64, and fastcd_covariance_f64 sets pre to a
 * power-of-two scaling where a sample needs one, shift and offset to the two
 * parts of the mean, and, for y, scale to the signs of conjugation. */
typedef struct FastCDSumOperandMap {
    const double* pre;
    const double* shift;
    const double* offset;
    const double* scale;
} FastCDSumOperandMap;

/* One validated fused sum. Its operands are stored either as elements, each
 * a run of dimension coefficients with element p of x at x + p * x_stride,
 * or as planes in the layout of fastcd_mul_sum_planes_f64, with rows pitch
 * apart. The operand maps apply only to operands stored as elements, and
 * quasilinear selects the quasilinear schedule instead of the direct one. */
typedef struct FastCDSumJob {
    const double* x;
    const double* y;
    size_t x_stride;
    size_t y_stride;
    size_t pitch;
    size_t count;
    size_t dimension;
    bool planes;
    bool quasilinear;
    FastCDSumOperandMap x_map;
    FastCDSumOperandMap y_map;
} FastCDSumJob;

// Eight-double accumulators of the complex kernel of dimension K
static inline size_t fastcd_sum_node_vectors(size_t K) {
    if (K <= 2) return 0;
    if (K == 4) return 9;
    if (K == 8) return 21;
    return 3 + 6 * (K / 2) + 2 * fastcd_sum_node_vectors(K / 2);
}

// Eight-double accumulators of a whole sum of dimension N
static inline size_t fastcd_sum_vectors(size_t N) {
    return N + fastcd_sum_node_vectors(N / 2);
}

/* Doubles of scratch used by a kernel: the accumulators, one block of 2N
 * operand rows, and 3N eight-double temporaries for the output additions. */
static inline size_t fastcd_sum_kernel_doubles(size_t N) {
    return 8 * fastcd_sum_vectors(N) + 2 * N * FASTCD_FUSED_PITCH + 24 * N;
}

// Return the basis sign sigma_N(i, j) for N = n, recursing with M = N/2
static inline int fastcd_sum_sign(size_t n, size_t i, size_t j) {
    int s = 1;

    while (n > 1) {
        const size_t half = n / 2;
        if (i < half && j < half) {
            // sigma_N(i, j) = sigma_M(i, j)
        } else if (i < half) {
            // sigma_N(i, M + j) = sigma_M(j, i)
            const size_t t = j - half;
            j = i;
            i = t;
        } else if (j < half) {
            // sigma_N(M + i, j) = epsilon(j) sigma_M(i, j)
            i -= half;
            if (j != 0) s = -s;
        } else {
            const size_t t = j - half;
            j = i - half;
            i = t;
            // sigma_N(M + i, M + j) = -epsilon(j) sigma_M(j, i)
            if (i == 0) s = -s;
        }
        n = half;
    }
    return s;
}

/* The kernels, each of which writes the sum of a job to out[0..N) using work,
 * an array of fastcd_sum_kernel_doubles(N) doubles aligned to 64 bytes. All
 * of them perform the same operations in the same order, so they return the
 * same bits wherever the portable kernel fuses its multiply-adds (see
 * fused_sum.c). */
void fastcd_fused_sum_portable(double* restrict out, const FastCDSumJob* job,
        double* restrict work);
#if defined(FASTCD_SUM_SIMD)
void fastcd_fused_sum_avx2(double* restrict out, const FastCDSumJob* job,
        double* restrict work);
void fastcd_fused_sum_avx512(double* restrict out, const FastCDSumJob* job,
        double* restrict work);
#endif

#endif
