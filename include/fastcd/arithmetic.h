#ifndef FASTCD_ARITHMETIC_H
#define FASTCD_ARITHMETIC_H
#include "fastcd.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * This header declares the operation selector FastCDOperation, which the
 * complex-coefficient interface in complex.h and the finite-field interface
 * in finite.h share, and the real function fastcd_quadratic_norm_f64. Both
 * interfaces call Q(x) = sum_i x_i^2 the quadratic norm, since over C
 * "norm squared" would suggest the Hermitian sum of |x_i|^2, and
 * fastcd_quadratic_norm_f64 gives R a function of the same name, returning
 * the same value as fastcd_norm_squared_f64.
 */

/*
 * The operation that fastcd_apply_c128 and fastcd_apply_ff perform. Each
 * computes the formula of the corresponding real function, such as
 * fastcd_associator_f64 for ASSOCIATOR, with x, y, and z as that function's
 * operands in order. DIVIDE, which has no real counterpart, multiplies x by
 * the inverse of the coefficient y, and RECIPROCAL computes
 * conjugate(x) / Q(x). The output and every operand used are elements of N
 * coefficients, except that INNER and QUADRATIC_NORM write one coefficient
 * and SCALE and DIVIDE read one coefficient from y, while BASIS_LEFT and
 * BASIS_RIGHT read the index of their basis element from basis_index.
 * Operands that an operation does not use are not read and may be NULL.
 * DIVIDE by zero, and RECIPROCAL of an x with Q(x) = 0, which over C and
 * finite fields includes nonzero elements, return FASTCD_ZERO_NORM or
 * FASTCD_FF_ZERO_NORM.
 *
 * The operation also decides where out may lie. ADD and SUBTRACT allow
 * out == x or out == y, and NEGATE, SCALE, DIVIDE, CONJUGATE, IMAG_PART,
 * RECIPROCAL, and SQUARE allow out == x; apart from these exact aliases, out
 * must be disjoint from every operand the operation uses. The operands are
 * only read, and any two of them that are elements must be the same element
 * or disjoint, while the coefficient y of SCALE and DIVIDE may overlap x in
 * any way. Both functions reject a partial overlap of x and y with
 * FASTCD_OVERLAPPING_BUFFERS or FASTCD_FF_OVERLAPPING_BUFFERS, but they check
 * z differently: fastcd_apply_c128 does not check it against x or y, while
 * fastcd_apply_ff rejects a partial overlap of z with y in ASSOCIATOR and
 * with x or y in the two operator commutators. The required prefix of the
 * workspace, defined in fastcd.h, must be disjoint from out and from every
 * operand used.
 */
typedef enum {
    FASTCD_OP_MULTIPLY = 0,
    FASTCD_OP_ADD,
    FASTCD_OP_SUBTRACT,
    FASTCD_OP_NEGATE,
    FASTCD_OP_SCALE,
    FASTCD_OP_DIVIDE,
    FASTCD_OP_CONJUGATE,
    FASTCD_OP_IMAG_PART,
    FASTCD_OP_INNER,
    FASTCD_OP_QUADRATIC_NORM,
    FASTCD_OP_RECIPROCAL,
    FASTCD_OP_SQUARE,
    FASTCD_OP_IMAG_CROSS,
    FASTCD_OP_COMMUTATOR,
    FASTCD_OP_ANTICOMMUTATOR,
    FASTCD_OP_ASSOCIATOR,
    FASTCD_OP_BASIS_LEFT,
    FASTCD_OP_BASIS_RIGHT,
    FASTCD_OP_LEFT_OPERATOR_COMMUTATOR,
    FASTCD_OP_RIGHT_OPERATOR_COMMUTATOR
} FastCDOperation;

// Write the quadratic norm Q(x) of a real element
FASTCD_API FastCDStatus fastcd_quadratic_norm_f64(
        double* value, const double* x, size_t dimension);

#ifdef __cplusplus
}
#endif

#endif
