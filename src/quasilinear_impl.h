/* The quasilinear recursion of docs/mathematics.md, in its notation: the
 * kernel C_k (complex_cross), the alternating product X cross Y of two real
 * elements by the one-call root (ql_cross_recursive), and the complete
 * product (ql_mul_recursive). The kernel stores each coefficient a + iota b
 * of an operand as a in a real plane and b in an imaginary plane. The file
 * is included once for each instantiation, after the generated leaves, with
 * FASTCD_REAL, FASTCD_ZERO, and FASTCD_NAME selecting the coefficient type
 * and the prefix of the names: quasilinear.c instantiates it for doubles and
 * for FastCDPair, whose two lanes belong to two independent products, and
 * complex.c for doubles, to run the kernel on complex coefficients with iota
 * taken as i. */

#include "balanced_sum.h"

typedef struct FASTCD_NAME(FastCDComplex) {
    FASTCD_REAL real;
    FASTCD_REAL imag;
} FASTCD_NAME(FastCDComplex);

// Add two complex coefficients
static inline FASTCD_NAME(FastCDComplex) FASTCD_NAME(complex_add)(
        FASTCD_NAME(FastCDComplex) x, FASTCD_NAME(FastCDComplex) y) {
    FASTCD_NAME(FastCDComplex) result = {x.real + y.real, x.imag + y.imag};
    return result;
}

// Subtract two complex coefficients
static inline FASTCD_NAME(FastCDComplex) FASTCD_NAME(complex_sub)(
        FASTCD_NAME(FastCDComplex) x, FASTCD_NAME(FastCDComplex) y) {
    FASTCD_NAME(FastCDComplex) result = {x.real - y.real, x.imag - y.imag};
    return result;
}

// Reconstruct one complex output of the three real nonrecursive-map evaluations
static inline FASTCD_NAME(FastCDComplex) FASTCD_NAME(complex_recover)(
        FASTCD_REAL p, FASTCD_REAL q, FASTCD_REAL w) {
    FASTCD_NAME(FastCDComplex) result = {p - q, (w - p) - q};
    return result;
}

typedef struct FASTCD_NAME(FastCDNonrecursive) {
    FASTCD_REAL first;
    FASTCD_REAL scalar;
    FASTCD_REAL second;
} FASTCD_NAME(FastCDNonrecursive);

// One coordinate of B_k: (gamma t - delta s, s v - t u, delta u - gamma v)
static inline FASTCD_NAME(FastCDNonrecursive) FASTCD_NAME(nonrecursive_bilinear)(
        FASTCD_REAL u, FASTCD_REAL v, FASTCD_REAL s, FASTCD_REAL t,
        FASTCD_REAL gamma, FASTCD_REAL delta) {
    FASTCD_NAME(FastCDNonrecursive) result = {gamma * t - delta * s,
        s * v - t * u, delta * u - gamma * v};
    return result;
}

// Halve both planes of a complex coefficient
static inline FASTCD_NAME(FastCDComplex) FASTCD_NAME(complex_half)(
        FASTCD_NAME(FastCDComplex) x) {
    FASTCD_NAME(FastCDComplex) result = {x.real * 0.5, x.imag * 0.5};
    return result;
}

/*
 * The kernel C_k, with K = 2^k, ignores coordinate 0 of every input plane,
 * which lets ql_cross_recursive pass the halves of a real element as the
 * planes. Above the leaves a call uses 2K scratch coefficients for the
 * operands of its two recursive calls, which run one after the other and
 * share the scratch that follows.
 */
// Compute the complex alternating product of dimension K without validation
static void FASTCD_NAME(complex_cross)(FASTCD_REAL* restrict out_real,
        FASTCD_REAL* restrict out_imag,
        const FASTCD_REAL* x_real, const FASTCD_REAL* x_imag,
        const FASTCD_REAL* y_real, const FASTCD_REAL* y_imag, size_t dimension,
        FASTCD_REAL* restrict workspace);

// Compute one call of the kernel above the leaves, in its own stack frame
static FASTCD_NOINLINE void FASTCD_NAME(complex_cross_node)(FASTCD_REAL* restrict out_real,
        FASTCD_REAL* restrict out_imag,
        const FASTCD_REAL* x_real, const FASTCD_REAL* x_imag,
        const FASTCD_REAL* y_real, const FASTCD_REAL* y_imag, size_t dimension,
        FASTCD_REAL* restrict workspace) {
    size_t half;
    FASTCD_REAL* transformed_x_real;
    FASTCD_REAL* transformed_x_imag;
    FASTCD_REAL* transformed_y_real;
    FASTCD_REAL* transformed_y_imag;
    FASTCD_REAL* child_workspace;
    FASTCD_NAME(FastCDComplex) gamma;
    FASTCD_NAME(FastCDComplex) delta;
    FASTCD_REAL gamma_sum;
    FASTCD_REAL delta_sum;

    // Reserve four half-dimensional operand planes and scratch for C_(k-1)
    half = dimension >> 1;
    transformed_x_real = workspace;
    transformed_x_imag = workspace + half;
    transformed_y_real = workspace + dimension;
    transformed_y_imag = workspace + dimension + half;
    child_workspace = workspace + 2 * dimension;
    /* Split X = (u, gamma + s) and Y = (v, delta + t) in each plane: u and v
     * are coordinates 1 to half - 1, gamma and delta coordinate half, and s
     * and t coordinates half + 1 to dimension - 1. */
    gamma.real = x_real[half];
    gamma.imag = x_imag[half];
    delta.real = y_real[half];
    delta.imag = y_imag[half];
    gamma_sum = gamma.real + gamma.imag;
    delta_sum = delta.real + delta.imag;

    // The operands of C_(k-1) are imaginary: their scalar coordinate is 0
    transformed_x_real[0] = FASTCD_ZERO;
    transformed_x_imag[0] = FASTCD_ZERO;
    transformed_y_real[0] = FASTCD_ZERO;
    transformed_y_imag[0] = FASTCD_ZERO;
    // Form u + iota s and v + iota t in separate real and imaginary planes
    for (size_t i = 1; i < half; i++) {
        transformed_x_real[i] = x_real[i] - x_imag[half + i];
        transformed_x_imag[i] = x_imag[i] + x_real[half + i];
        transformed_y_real[i] = y_real[i] - y_imag[half + i];
        transformed_y_imag[i] = y_imag[i] + y_real[half + i];
    }
    // Z_+ = C_(k-1)(u + iota s, v + iota t), in the lower halves of out
    FASTCD_NAME(complex_cross)(out_real, out_imag, transformed_x_real,
            transformed_x_imag, transformed_y_real, transformed_y_imag, half,
            child_workspace);

    // Reuse the input planes for u - iota s and v - iota t; index 0 stays zero
    for (size_t i = 1; i < half; i++) {
        transformed_x_real[i] = x_real[i] + x_imag[half + i];
        transformed_x_imag[i] = x_imag[i] - x_real[half + i];
        transformed_y_real[i] = y_real[i] + y_imag[half + i];
        transformed_y_imag[i] = y_imag[i] - y_real[half + i];
    }
    // Z_- = C_(k-1)(u - iota s, v - iota t), in the upper halves of out
    FASTCD_NAME(complex_cross)(out_real + half, out_imag + half, transformed_x_real,
            transformed_x_imag, transformed_y_real, transformed_y_imag, half,
            child_workspace);

    // Assemble the halves (F, G) of C_k(X, Y) apart from their coordinate 0
    for (size_t i = 1; i < half; i++) {
        // Read coordinate i of u, v, s, and t and of the results Z_+ and Z_-
        FASTCD_NAME(FastCDComplex) u = {x_real[i], x_imag[i]};
        FASTCD_NAME(FastCDComplex) v = {y_real[i], y_imag[i]};
        FASTCD_NAME(FastCDComplex) s = {x_real[half + i], x_imag[half + i]};
        FASTCD_NAME(FastCDComplex) t = {y_real[half + i], y_imag[half + i]};
        FASTCD_NAME(FastCDComplex) plus = {out_real[i], out_imag[i]};
        FASTCD_NAME(FastCDComplex) minus = {out_real[half + i], out_imag[half + i]};
        // Evaluate B_k as a whole on the real parts, imaginary parts, and sums
        FASTCD_NAME(FastCDNonrecursive) p = FASTCD_NAME(nonrecursive_bilinear)(
                u.real, v.real, s.real, t.real, gamma.real, delta.real);
        FASTCD_NAME(FastCDNonrecursive) q = FASTCD_NAME(nonrecursive_bilinear)(
                u.imag, v.imag, s.imag, t.imag, gamma.imag, delta.imag);
        FASTCD_NAME(FastCDNonrecursive) w = FASTCD_NAME(nonrecursive_bilinear)(
                u.real + u.imag, v.real + v.imag, s.real + s.imag,
                t.real + t.imag, gamma_sum, delta_sum);
        FASTCD_NAME(FastCDComplex) first = FASTCD_NAME(complex_recover)(
                p.first, q.first, w.first);
        FASTCD_NAME(FastCDComplex) second = FASTCD_NAME(complex_recover)(
                p.second, q.second, w.second);
        // mixed = iota (Z_+ - Z_-)/2; iota(a + iota b) = -b + iota a
        FASTCD_NAME(FastCDComplex) difference = FASTCD_NAME(complex_half)(
                FASTCD_NAME(complex_sub)(plus, minus));
        FASTCD_NAME(FastCDComplex) mixed = {-difference.imag, difference.real};
        // Keep the terms of lambda from Delta, Omega, and W for one sum below
        transformed_x_real[i] = p.scalar;
        transformed_x_imag[i] = q.scalar;
        transformed_y_real[i] = w.scalar;
        first = FASTCD_NAME(complex_add)(FASTCD_NAME(complex_half)(
                    FASTCD_NAME(complex_add)(plus, minus)), first);
        second = FASTCD_NAME(complex_add)(second, mixed);
        // Replace Z_+ and Z_- with coordinate i of F and G
        out_real[i] = first.real;
        out_imag[i] = first.imag;
        out_real[half + i] = second.real;
        out_imag[half + i] = second.imag;
    }
    // Sum the three arrays of lambda terms, held in the dead operand planes
    FASTCD_NAME(Sum3) scalars = FASTCD_NAME(sum3_arrays)(
            transformed_x_real + 1, transformed_x_imag + 1,
            transformed_y_real + 1, half - 1);
    // F has scalar coordinate 0 and G has scalar coordinate lambda
    out_real[0] = FASTCD_ZERO;
    out_imag[0] = FASTCD_ZERO;
    FASTCD_NAME(FastCDComplex) scalar = FASTCD_NAME(complex_recover)(
            scalars.first, scalars.second, scalars.third);
    out_real[half] = scalar.real;
    out_imag[half] = scalar.imag;
}

// Send small calls of the kernel to the leaves and larger ones to the recursion
static void FASTCD_NAME(complex_cross)(FASTCD_REAL* restrict out_real,
        FASTCD_REAL* restrict out_imag,
        const FASTCD_REAL* x_real, const FASTCD_REAL* x_imag,
        const FASTCD_REAL* y_real, const FASTCD_REAL* y_imag, size_t dimension,
        FASTCD_REAL* restrict workspace) {
    /* The kernel is zero at dimensions 1 and 2, the nonrecursive map alone at
     * dimension 4, and the octonion leaf at dimension 8. Dimension 16 is
     * unrolled when FASTCD_QL_COMPLEX_LEAF is 16. */
    switch (dimension) {
        case 1:
            out_real[0] = FASTCD_ZERO;
            out_imag[0] = FASTCD_ZERO;
            return;
        case 2:
            FASTCD_NAME(ql_complex_cross_2)(out_real, out_imag, x_real, x_imag,
                    y_real, y_imag);
            return;
        case 4:
            FASTCD_NAME(ql_complex_cross_4)(out_real, out_imag, x_real, x_imag,
                    y_real, y_imag);
            return;
        case 8:
            FASTCD_NAME(ql_complex_cross_8)(out_real, out_imag, x_real, x_imag,
                    y_real, y_imag);
            return;
#if FASTCD_QL_COMPLEX_LEAF >= 16
        case 16:
            FASTCD_NAME(ql_complex_cross_16)(out_real, out_imag, x_real, x_imag,
                    y_real, y_imag);
            return;
#endif
        default:
            break;
    }

    FASTCD_NAME(complex_cross_node)(out_real, out_imag, x_real, x_imag,
            y_real, y_imag, dimension, workspace);
}

// Compute the alternating product by the one-call root, without validation
static void FASTCD_NAME(ql_cross_recursive)(FASTCD_REAL* restrict out,
        const FASTCD_REAL* x, const FASTCD_REAL* y, size_t dimension,
        FASTCD_REAL* restrict workspace) {
    size_t half;
    FASTCD_REAL gamma;
    FASTCD_REAL delta;
    FASTCD_NAME(BalancedSum) scalar;

    switch (dimension) {
        case 1:
            out[0] = FASTCD_ZERO;
            return;
        case 2:
            out[0] = FASTCD_ZERO;
            out[1] = FASTCD_ZERO;
            return;
        case 4:
            FASTCD_NAME(ql_cross_4)(out, x, y);
            return;
        case 8:
            FASTCD_NAME(ql_cross_8)(out, x, y);
            return;
#if FASTCD_QL_FULL_LEAF >= 16
        case 16:
            FASTCD_NAME(ql_cross_16)(out, x, y);
            return;
#endif
#if FASTCD_QL_FULL_LEAF >= 32
        case 32:
            FASTCD_NAME(ql_cross_32)(out, x, y);
            return;
#endif
        default:
            break;
    }

    // Write X = (u, gamma + s) and Y = (v, delta + t)
    half = dimension >> 1;
    gamma = x[half];
    delta = y[half];
    /* The one-call root: Z = C_(n-1)(u + iota s, v + iota t) is one call of
     * the kernel whose real planes are the lower halves of x and y and whose
     * imaginary planes are the upper halves, since the kernel ignores
     * coordinate 0 of each, which holds x[0], gamma, y[0], or delta. Re_C Z
     * goes to the lower half of out and Im_C Z to the upper half. */
    FASTCD_NAME(complex_cross)(out, out + half, x, x + half, y, y + half, half,
            workspace);
    FASTCD_NAME(sum_init)(&scalar);
    /* Complete the halves (F, G) = (Re_C Z + f, lambda + g - Im_C Z) of the
     * result in place, where (f, lambda, g) is the nonrecursive map
     * B_n((u, gamma, s), (v, delta, t)) of docs/mathematics.md. Each pair of
     * coordinates i and half + i is finished in one pass, and the terms of
     * lambda = <s, v> - <t, u> are added in blocks of FASTCD_SUM_BLOCK, which
     * the balanced sum of balanced_sum.h combines. */
    for (size_t base = 1; base < half; base += FASTCD_SUM_BLOCK) {
        size_t count = half - base < FASTCD_SUM_BLOCK ? half - base : FASTCD_SUM_BLOCK;
        FASTCD_REAL total = FASTCD_ZERO;
        for (size_t i = base; i < base + count; i++) {
            FASTCD_REAL pair = x[half + i] * y[i] - y[half + i] * x[i];
            FASTCD_REAL first = out[i] + gamma * y[half + i];
            FASTCD_REAL second = delta * x[i] - gamma * y[i];

            total = i == base ? pair : total + pair;
            first = first - delta * x[half + i];
            second = second - out[half + i];
            out[i] = first;
            out[half + i] = second;
        }
        if (count == FASTCD_SUM_BLOCK) FASTCD_NAME(sum_block)(&scalar, total);
        else {
            scalar.block = total;
            scalar.used = (unsigned)count;
        }
    }
    // F has scalar coordinate 0 and G has scalar coordinate lambda
    out[0] = FASTCD_ZERO;
    out[half] = FASTCD_NAME(sum_finish)(&scalar);
}

// Return the pairing <X, Y> of the imaginary parts by the balanced sum
static inline FASTCD_REAL FASTCD_NAME(imaginary_dot)(const FASTCD_REAL* x,
        const FASTCD_REAL* y, size_t dimension) {
    FASTCD_NAME(BalancedSum) dot;

    FASTCD_NAME(sum_init)(&dot);
    for (size_t base = 1; base < dimension; base += FASTCD_SUM_BLOCK) {
        size_t count = dimension - base < FASTCD_SUM_BLOCK ? dimension - base : FASTCD_SUM_BLOCK;
        FASTCD_REAL total = x[base] * y[base];
        for (size_t i = base + 1; i < base + count; i++) total = total + x[i] * y[i];
        if (count == FASTCD_SUM_BLOCK) FASTCD_NAME(sum_block)(&dot, total);
        else {
            dot.block = total;
            dot.used = (unsigned)count;
        }
    }
    return FASTCD_NAME(sum_finish)(&dot);
}

// Add the scalar and imaginary terms to a completed alternating product
static void FASTCD_NAME(reconstruct)(FASTCD_REAL* restrict out,
        const FASTCD_REAL* x, const FASTCD_REAL* y, size_t dimension) {
    /* With x = alpha + X and y = beta + Y, the product is
     * (alpha beta - <X, Y>) + alpha Y + beta X + X cross Y, and out already
     * holds X cross Y, whose scalar coordinate is zero. */
    FASTCD_REAL alpha = x[0];
    FASTCD_REAL beta = y[0];
    out[0] = alpha * beta - FASTCD_NAME(imaginary_dot)(x, y, dimension);
    // Complete the imaginary part X cross Y + alpha Y + beta X
    for (size_t i = 1; i < dimension; i++) {
        out[i] = out[i] + (alpha * y[i] + beta * x[i]);
    }
}

// Evaluate one complete quasilinear product without validation
static void FASTCD_NAME(ql_mul_recursive)(FASTCD_REAL* restrict out,
        const FASTCD_REAL* x, const FASTCD_REAL* y, size_t dimension,
        FASTCD_REAL* restrict workspace) {
    switch (dimension) {
        case 1:
            FASTCD_NAME(ql_mul_1)(out, x, y);
            return;
        case 2:
            FASTCD_NAME(ql_mul_2)(out, x, y);
            return;
        case 4:
            FASTCD_NAME(ql_mul_4)(out, x, y);
            return;
        case 8:
            FASTCD_NAME(ql_mul_8)(out, x, y);
            return;
#if FASTCD_QL_FULL_LEAF >= 16
        case 16:
            FASTCD_NAME(ql_mul_16)(out, x, y);
            return;
#endif
#if FASTCD_QL_FULL_LEAF >= 32
        case 32:
            FASTCD_NAME(ql_mul_32)(out, x, y);
            return;
#endif
        default:
            break;
    }
    // out = X cross Y; the alternating product ignores x[0] and y[0]
    FASTCD_NAME(ql_cross_recursive)(out, x, y, dimension, workspace);
    // Add alpha beta - <X, Y> and alpha Y + beta X to X cross Y
    FASTCD_NAME(reconstruct)(out, x, y, dimension);
}
