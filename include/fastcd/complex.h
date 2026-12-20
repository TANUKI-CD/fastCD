#ifndef FASTCD_COMPLEX_H
#define FASTCD_COMPLEX_H
#include "arithmetic.h"
#include "fastcd.h"
#ifdef __cplusplus
extern "C" {
#endif
/*
 * Cayley-Dickson arithmetic with complex coefficients. An element is an array
 * of N FastCDComplexF64 coefficients in the standard coordinates. Its
 * Cayley-Dickson conjugate negates coordinates 1 through N - 1 without
 * conjugating any complex coefficient, so the inner product sum_i x_i y_i and
 * Q(x) are bilinear, not Hermitian. Dimensions and strides count complex
 * coefficients, while workspaces are FastCDWorkspaceF64 descriptors whose
 * lengths count doubles. Otherwise the calling contract of fastcd.h applies,
 * and arithmetic.h gives the operand rules of fastcd_apply_c128.
 */

// One complex coefficient as two doubles, real part first, not C99 _Complex
typedef struct FastCDComplexF64 {
    double real, imag;
} FastCDComplexF64;

// Query scratch for one operation, returning its length in doubles
FASTCD_API FastCDStatus fastcd_workspace_size_c128(
        size_t dimension, FastCDOperation operation, size_t* length);
// Apply one FastCDOperation to elements with complex coefficients
FASTCD_API FastCDStatus fastcd_apply_c128(FastCDComplexF64* out,
        const FastCDComplexF64* x, const FastCDComplexF64* y, const FastCDComplexF64* z,
        size_t dimension, FastCDOperation operation, size_t basis_index,
        FastCDAlgorithm algorithm, const FastCDWorkspaceF64* workspace);

/* At dimension 8 the function also accepts OCTONION_RANK44, the specialized
 * octonion kernel of fastcd.h. */
// Multiply using AUTO, DIRECT, or QUASILINEAR; other algorithms are rejected
FASTCD_API FastCDStatus fastcd_mul_with_algorithm_c128(FastCDComplexF64* out,
        const FastCDComplexF64* x, const FastCDComplexF64* y, size_t dimension,
        FastCDAlgorithm algorithm, const FastCDWorkspaceF64* workspace);

// Multiply using the complex default, independently of the real AUTO tables
FASTCD_API FastCDStatus fastcd_mul_c128(FastCDComplexF64* out,
        const FastCDComplexF64* x, const FastCDComplexF64* y, size_t dimension,
        const FastCDWorkspaceF64* workspace);

// Multiply count pairs of elements, strided as in fastcd_mul_batch_f64
FASTCD_API FastCDStatus fastcd_mul_batch_c128(FastCDComplexF64* out, size_t out_stride,
        const FastCDComplexF64* x, size_t x_stride, const FastCDComplexF64* y,
        size_t y_stride, size_t count, size_t dimension, FastCDAlgorithm algorithm,
        const FastCDWorkspaceF64* workspace);

// Return Q(x) = sum_i x_i^2, with no complex conjugation
FASTCD_API FastCDStatus fastcd_quadratic_norm_c128(
        FastCDComplexF64* value, const FastCDComplexF64* x, size_t dimension);
#ifdef __cplusplus
}
#endif
#endif
