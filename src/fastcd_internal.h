#ifndef FASTCD_INTERNAL_H
#define FASTCD_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "fastcd/fastcd.h"
#include "simd.h"

/*
 * Private kernel interfaces shared by the fastCD translation units. Every
 * function here assumes the caller has validated dimensions, pointers,
 * overlap, and workspace lengths. Nothing in this header is part of the
 * installed C API.
 */

/* ---------- Quasilinear multiplication ---------- */

// Return the scratch length of the quasilinear and alternating products
size_t fastcd_quasilinear_workspace(size_t dimension);

// Evaluate one quasilinear product after validation
void fastcd_quasilinear_mul(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace);

// Evaluate a validated strided batch of quasilinear products
void fastcd_quasilinear_mul_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace);

// Evaluate the imaginary alternating product with the quasilinear recursion
void fastcd_quasilinear_cross(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace);

/* ---------- Cariow-Cariowa multiplication ---------- */

/* Largest dimension with a generated straight-line Cariow-Cariowa kernel,
 * which needs no workspace. It is defined here rather than in
 * cariow_cariowa.c so that fastcd_cc_workspace stays inline on the validation
 * path of every product. */
#ifndef FASTCD_CC_LEAF
#define FASTCD_CC_LEAF 64
#endif

// Report whether a Cariow-Cariowa kernel exists for a valid dimension
bool fastcd_cc_supported(size_t dimension);

// Return the sign-correction table of a dimension from 16 through 1024
const uint64_t* fastcd_cc_mask_table(size_t dimension);

// Return the scratch length used by the Cariow-Cariowa product
static inline size_t fastcd_cc_workspace(size_t dimension) {
    return dimension > FASTCD_CC_LEAF ? 2 * dimension : 0;
}

// Evaluate one Cariow-Cariowa product after validation
void fastcd_cc_mul(double* restrict out, const double* x, const double* y,
        size_t dimension, double* restrict workspace);

// Evaluate a validated strided batch of Cariow-Cariowa products
void fastcd_cc_mul_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace);

/* ---------- Direct (defining recursion) multiplication ---------- */

// Return the scratch length used by the direct product
size_t fastcd_direct_workspace(size_t dimension);

// Evaluate one direct product after validation
void fastcd_direct_mul(double* restrict out, const double* x, const double* y,
        size_t dimension, double* restrict workspace);

// Evaluate a validated strided batch of direct products
void fastcd_direct_mul_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace);

/* ---------- Octonion multiplication of rank 44 ---------- */

// Evaluate one octonion product after validation
void fastcd_octonion_mul(double* restrict out, const double* x,
        const double* y);

// Evaluate a validated strided batch of octonion products
void fastcd_octonion_mul_batch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count);

/* ---------- Fused sums of products ---------- */

struct FastCDSumJob;

// Return the scratch length of a fused sum with either algorithm
size_t fastcd_fused_sum_workspace(size_t dimension);

// Evaluate one validated fused sum with the fastest kernel of this processor
void fastcd_fused_sum(double* restrict out, const struct FastCDSumJob* job,
        double* restrict workspace);

// Return the best kernel available: 1 portable, 2 AVX2 and FMA, 3 AVX-512
int fastcd_fused_sum_kernels(void);

// Return the static lowercase name of the kernel that fastcd_fused_sum runs
const char* fastcd_fused_sum_kernel_name(void);

#endif
