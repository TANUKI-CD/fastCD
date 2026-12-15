#ifndef FASTCD_FF_H
#define FASTCD_FF_H

#include "arithmetic.h"
#include "fastcd.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Cayley-Dickson algebras over the finite fields F_(p^d) of odd
 * characteristic. A field context (FastCDField) describes F_(p^d), and a plan
 * (FastCDPlanFF) fixes a level n >= 0 over it, so that an element has
 * N = 2^n coefficients. Each coefficient occupies d consecutive canonical
 * uint32_t residues, lowest polynomial power first, and lengths, strides, and
 * workspaces count these words, never bytes.
 *
 * The calling contract of fastcd.h applies, with words in place of doubles
 * and FASTCD_FF_ statuses in place of FASTCD_ ones, and writable storage must
 * also be disjoint from every context and plan that a call reads. Contexts
 * and plans are caller-owned values that no arithmetic call modifies, so
 * concurrent calls may share them as long as each has its own output and
 * workspace. The scalar functions that return a value or nothing check
 * nothing and support only the aliases they state. No function checks that
 * contexts and plans are initialized and unmodified or that residues are
 * canonical.
 */

/* ---------- Definitions of enums and structs ---------- */

typedef enum {
    FASTCD_FF_SUCCESS = 0,
    FASTCD_FF_INVALID_LEVEL,
    FASTCD_FF_INVALID_FIELD,
    FASTCD_FF_CHARACTERISTIC_TWO,
    FASTCD_FF_INSUFFICIENT_WORKSPACE,
    FASTCD_FF_OVERLAPPING_BUFFERS,
    FASTCD_FF_SIZE_OVERFLOW,
    FASTCD_FF_NULL_POINTER,
    FASTCD_FF_UNSUPPORTED_ALGORITHM,
    FASTCD_FF_ZERO_NORM,
    FASTCD_FF_INVALID_BASIS_INDEX,
    FASTCD_FF_INVALID_STRIDE
} FastCDFFStatus;

// Largest extension degree d of a field context
#define FASTCD_FF_MAX_DEGREE 12
// Lets clients test for the inline scalar functions declared below
#define FASTCD_FF_HAVE_INLINE_FIELD_API 1

// The field F_(p^d): prime, degree, and modulus, then reduction constants
typedef struct FastCDField {
    uint32_t prime;
    uint32_t degree;
    uint32_t modulus[FASTCD_FF_MAX_DEGREE + 1];
    uint32_t negative[FASTCD_FF_MAX_DEGREE];
    uint64_t reciprocal;
} FastCDField;

// A Cayley-Dickson level over one field, with sizes and inverses of 2 and N
typedef struct FastCDPlanFF {
    FastCDField field;
    size_t level;
    size_t dimension;
    size_t words; // CD element: dimension * degree
    size_t workspace_words;
    uint32_t inverse_two;
    uint32_t inverse_dimension;
} FastCDPlanFF;

/* ---------- Field construction and scalar arithmetic ---------- */

/* prime lies in 2..INT32_MAX and degree in 1..FASTCD_FF_MAX_DEGREE. modulus
 * holds degree + 1 canonical residues, constant term first, with leading
 * coefficient one, and may be NULL only at degree one, where it selects the
 * modulus t. A prime of 2 is accepted here, but plans reject it. */
// Initialize a field, testing that prime is prime and modulus irreducible
FASTCD_API FastCDFFStatus fastcd_ff_field_init(
        FastCDField* field, uint32_t prime, uint32_t degree, const uint32_t* modulus);

/* Only for parameters whose primality and irreducibility the caller has
 * already established, since this function makes the range and shape checks
 * of fastcd_ff_field_init but skips those two tests. */
// Initialize a field without testing primality or irreducibility
FASTCD_API FastCDFFStatus fastcd_ff_field_init_trusted(
        FastCDField* field, uint32_t prime, uint32_t degree, const uint32_t* modulus);

/* out may equal x or y exactly. No other overlap is supported, and nothing is
 * checked at run time. */
// Add or subtract scalars of exactly degree canonical words
FASTCD_API void fastcd_ff_field_add(
        uint32_t* out, const uint32_t* x, const uint32_t* y, const FastCDField* field);
FASTCD_API void fastcd_ff_field_sub(
        uint32_t* out, const uint32_t* x, const uint32_t* y, const FastCDField* field);

/* Applications call fastcd_ff_field_mul instead, which handles degree one
 * inline and calls this function for degrees 2 through FASTCD_FF_MAX_DEGREE,
 * the only degrees this function supports. out may equal x or y, as for
 * fastcd_ff_field_add. */
// Multiply extension-field scalars for the inline fastcd_ff_field_mul
FASTCD_API void fastcd_ff_field_mul_extension(
        uint32_t* out, const uint32_t* x, const uint32_t* y, const FastCDField* field);

/*
 * fastcd_ff_field_reduce64, fastcd_ff_prime_mul, and fastcd_ff_field_mul are
 * inline functions in ordinary clients. For degree d > 1, fastcd_ff_field_mul
 * calls the out-of-line fastcd_ff_field_mul_extension, so that its larger
 * stack frame does not burden a prime product. The library also exports the
 * three functions as symbols, and a client that defines
 * FASTCD_FF_FIELD_EXTERN_ONLY before including this header calls those
 * instead. FASTCD_FF_FIELD_INLINES_C is defined only by the library source
 * that emits the exported symbols.
 */
#if defined(FASTCD_FF_FIELD_EXTERN_ONLY)
FASTCD_API uint32_t fastcd_ff_field_reduce64(uint64_t x, const FastCDField* field);
FASTCD_API uint32_t fastcd_ff_prime_mul(
        uint32_t a, uint32_t b, const FastCDField* field);
FASTCD_API void fastcd_ff_field_mul(
        uint32_t* out, const uint32_t* x, const uint32_t* y, const FastCDField* field);
#else
#if defined(FASTCD_FF_FIELD_INLINES_C)
#define FASTCD_FF_FIELD_INLINE FASTCD_API
#else
#define FASTCD_FF_FIELD_INLINE static inline
#endif

/* The reduction behind the three inline functions below. The library calls
 * it directly rather than through the exported fastcd_ff_field_reduce64,
 * which in a shared library would be one call through the procedure linkage
 * table per coefficient. With field->reciprocal = floor((2^64 - 1) / p), the
 * estimated quotient q is floor(x / p) or one less, so one conditional
 * subtraction gives the canonical residue. */
// Reduce a 64-bit value modulo the prime
static inline uint32_t fastcd_ff_detail_reduce64(uint64_t x, const FastCDField* field) {
#if defined(__SIZEOF_INT128__)
    uint64_t q = (uint64_t)((__uint128_t)x * field->reciprocal >> 64);
#else
    const uint64_t mask = UINT64_C(0xffffffff);
    uint64_t a = x >> 32, b = x & mask;
    uint64_t c = field->reciprocal >> 32, d = field->reciprocal & mask;
    uint64_t t = b * d, u = a * d + (t >> 32), v = b * c + (u & mask);
    uint64_t q = a * c + (u >> 32) + (v >> 32);
#endif
    uint64_t r = x - q * field->prime;
    return (uint32_t)(r >= field->prime ? r - field->prime : r);
}

// Return canonical x modulo field->prime for every uint64_t x
FASTCD_FF_FIELD_INLINE uint32_t fastcd_ff_field_reduce64(
        uint64_t x, const FastCDField* field) {
    return fastcd_ff_detail_reduce64(x, field);
}

/* Only field->prime is used, so an extension context may be passed, but the
 * result is then a product in F_p, not of extension elements. */
// Multiply canonical prime residues and return the result by value
FASTCD_FF_FIELD_INLINE uint32_t fastcd_ff_prime_mul(
        uint32_t a, uint32_t b, const FastCDField* field) {
    return fastcd_ff_detail_reduce64((uint64_t)a * b, field);
}

// Multiply complete field scalars, with exact in-place aliases supported
FASTCD_FF_FIELD_INLINE void fastcd_ff_field_mul(
        uint32_t* out, const uint32_t* x, const uint32_t* y, const FastCDField* field) {
    if (field->degree == 1) {
        out[0] = fastcd_ff_detail_reduce64((uint64_t)x[0] * y[0], field);
        return;
    }
    fastcd_ff_field_mul_extension(out, x, y, field);
}

#undef FASTCD_FF_FIELD_INLINE
#endif

/* ---------- Finite-field plans and products ---------- */

/* A plan accepts any level whose sizes fit size_t, including level zero, whose
 * algebra is the coefficient field itself, and rejects characteristic 2 with
 * FASTCD_FF_CHARACTERISTIC_TWO. */
// Precompute the sizes, the workspace length, and the inverses of 2 and N
FASTCD_API FastCDFFStatus fastcd_ff_plan_init(
        FastCDPlanFF* plan, const FastCDField* field, size_t level);

// Query caller-provided scratch in uint32_t words, covering both algorithms
FASTCD_API FastCDFFStatus fastcd_ff_cd_workspace_size(
        const FastCDPlanFF* plan, size_t* words);

// Multiply two elements with the quasilinear algorithm, whatever AUTO selects
FASTCD_API FastCDFFStatus fastcd_ff_cd_mul(uint32_t* out, const uint32_t* x,
        const uint32_t* y, const FastCDPlanFF* plan, uint32_t* workspace,
        size_t workspace_words);

// Return a static status description
FASTCD_API const char* fastcd_ff_status_string(FastCDFFStatus status);

/* ---------- General coefficient and CD operations ---------- */

/* Unlike fastcd_ff_field_init, this function rejects p = 2 with
 * FASTCD_FF_CHARACTERISTIC_TWO, and for degree > 1 a NULL modulus makes it
 * choose a deterministic monic irreducible modulus, recorded in
 * field->modulus. */
// Initialize a field from an odd prime and a given or chosen modulus
FASTCD_API FastCDFFStatus fastcd_field_init(
        FastCDField* field, uint32_t prime, uint32_t degree, const uint32_t* modulus);

/* fastcd_field_inv computes x^(p^d - 2) and returns FASTCD_FF_ZERO_NORM for
 * x = 0. Like the scalar functions without a status, it checks no overlap. */
// Invert or negate one degree-word scalar, with exact out == x aliases safe
FASTCD_API FastCDFFStatus fastcd_field_inv(
        uint32_t* out, const uint32_t* x, const FastCDField* field);
FASTCD_API void fastcd_field_neg(
        uint32_t* out, const uint32_t* x, const FastCDField* field);

// Multiply two elements of N*d words using AUTO, DIRECT, or QUASILINEAR
FASTCD_API FastCDFFStatus fastcd_mul_with_algorithm_ff(uint32_t* out, const uint32_t* x,
        const uint32_t* y, const FastCDPlanFF* plan, FastCDAlgorithm algorithm,
        uint32_t* workspace, size_t workspace_words);

// Multiply using the finite default, independently of the real AUTO tables
FASTCD_API FastCDFFStatus fastcd_mul_ff(uint32_t* out, const uint32_t* x,
        const uint32_t* y, const FastCDPlanFF* plan, uint32_t* workspace,
        size_t workspace_words);

// Query the workspace of one fastcd_apply_ff operation, in uint32_t words
FASTCD_API FastCDFFStatus fastcd_apply_workspace_size_ff(
        const FastCDPlanFF* plan, FastCDOperation operation, size_t* workspace_words);

// Apply one FastCDOperation to elements over the plan's field
FASTCD_API FastCDFFStatus fastcd_apply_ff(uint32_t* out, const uint32_t* x,
        const uint32_t* y, const uint32_t* z, const FastCDPlanFF* plan,
        FastCDOperation operation, size_t basis_index, FastCDAlgorithm algorithm,
        uint32_t* workspace, size_t workspace_words);

// Return Q(x) = sum_i x_i^2 in the same field, not the relative norm to F_p
FASTCD_API FastCDFFStatus fastcd_quadratic_norm_ff(
        uint32_t* value, const uint32_t* x, const FastCDPlanFF* plan);

/* Element k of x starts at x + k * x_stride, and likewise for y and out; a
 * zero input stride repeats one element. The rules for count, strides, and
 * spans are those of fastcd_mul_batch_f64, with plan->words in place of
 * dimension, except that plan must not be NULL even when count is zero. */
// Multiply count pairs of elements, with strides in uint32_t words
FASTCD_API FastCDFFStatus fastcd_mul_batch_ff(uint32_t* out, size_t out_stride,
        const uint32_t* x, size_t x_stride, const uint32_t* y, size_t y_stride,
        size_t count, const FastCDPlanFF* plan, FastCDAlgorithm algorithm,
        uint32_t* workspace, size_t workspace_words);

#ifdef __cplusplus
}
#endif
#endif
