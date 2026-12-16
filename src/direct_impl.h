/* The direct recursion, which evaluates the doubling formula
 * (a, b)(c, d) = (ac - conjugate(d) b, da + b conjugate(c)) with four
 * half-dimensional products per level, down to the generated leaves. It is
 * included after the generated leaves, with FASTCD_REAL, FASTCD_ZERO, and
 * FASTCD_NAME selecting scalar coefficients in direct.c or a lane type in
 * simd_impl.h, whose lanes then hold independent products. */

// Copy the conjugate of a half-dimensional operand
static inline void FASTCD_NAME(direct_conjugate)(FASTCD_REAL* restrict out,
        const FASTCD_REAL* x, size_t dimension) {
    // Conjugation fixes the scalar coordinate and negates the others
    out[0] = x[0];
    for (size_t i = 1; i < dimension; i++) out[i] = -x[i];
}

// Multiply by the doubling formula, recursing down to the generated leaves
static void FASTCD_NAME(direct_recursive)(FASTCD_REAL* restrict out,
        const FASTCD_REAL* x, const FASTCD_REAL* y, size_t dimension,
        FASTCD_REAL* restrict scratch) {
    size_t half;
    FASTCD_REAL* temporary_input;
    FASTCD_REAL* temporary_product;
    FASTCD_REAL* child_scratch;

    switch (dimension) {
        case 1: FASTCD_NAME(direct_mul_1)(out, x, y); return;
        case 2: FASTCD_NAME(direct_mul_2)(out, x, y); return;
        case 4: FASTCD_NAME(direct_mul_4)(out, x, y); return;
        case 8: FASTCD_NAME(direct_mul_8)(out, x, y); return;
#if FASTCD_DIRECT_LEAF >= 16
        case 16: FASTCD_NAME(direct_mul_16)(out, x, y); return;
#endif
#if FASTCD_DIRECT_LEAF >= 32
        case 32: FASTCD_NAME(direct_mul_32)(out, x, y); return;
#endif
        default: break;
    }

    /* Split x = (a,b), y = (c,d): x and y start a and c; x + half and y + half
     * start b and d. */
    half = dimension >> 1;
    /* The scratch of this level holds a conjugated half of an operand and a
     * half-dimensional product, half coefficients each, and the four
     * recursive calls reuse the scratch after them in turn. */
    temporary_input = scratch;
    temporary_product = scratch + half;
    child_scratch = scratch + dimension;

    // Start the lower output half with ac
    FASTCD_NAME(direct_recursive)(out, x, y, half, child_scratch);
    // Form conjugate(d), then evaluate conjugate(d) b in temporary_product
    FASTCD_NAME(direct_conjugate)(temporary_input, y + half, half);
    FASTCD_NAME(direct_recursive)(temporary_product, temporary_input, x + half,
            half, child_scratch);
    // Complete the lower half: ac - conjugate(d) b, coefficient by coefficient
    for (size_t i = 0; i < half; i++) out[i] -= temporary_product[i];

    // Start the upper output half with da
    FASTCD_NAME(direct_recursive)(out + half, y + half, x, half, child_scratch);
    // Reuse the temporaries for conjugate(c) and then b conjugate(c)
    FASTCD_NAME(direct_conjugate)(temporary_input, y, half);
    FASTCD_NAME(direct_recursive)(temporary_product, x + half, temporary_input,
            half, child_scratch);
    // Complete the upper half: da + b conjugate(c)
    for (size_t i = 0; i < half; i++) out[half + i] += temporary_product[i];
}
