/* The table-driven Cariow-Cariowa kernel, which evaluates the products above
 * the straight-line dimensions in the notation of cariow_cariowa.c. It is
 * included after the generated straight-line kernels, with FASTCD_REAL,
 * FASTCD_ZERO, and FASTCD_NAME selecting scalar coefficients or the lanes of
 * a SIMD type, and every instantiation performs the same arithmetic in each
 * lane.
 *
 * A product forms c in 2N scratch coefficients by the stages of the
 * straight-line kernels, then reads M_k from row k of a generated mask
 * table, whose bit i is set when i is in M_k, and gathers the terms of S_k
 * by index. Adding them in one chain would make the depth of the sum grow
 * with N, so within each group of FASTCD_CC_WORD_BLOCK mask words the terms
 * are dealt in turn to FASTCD_CC_TABLE_CHAINS chains, each word's leftover
 * terms going to the first, and a balanced tree combines the totals of the
 * groups. Dimensions whose rows fit one group, up to
 * 64 * FASTCD_CC_WORD_BLOCK, use cc_table_mul_short, which omits the
 * tree. */

#ifndef FASTCD_CC_TABLE_CHAINS
#define FASTCD_CC_TABLE_CHAINS 4
#endif
#if FASTCD_CC_TABLE_CHAINS != 4 && FASTCD_CC_TABLE_CHAINS != 8
#error "FASTCD_CC_TABLE_CHAINS must be 4 or 8"
#endif

#ifndef FASTCD_CC_WORD_BLOCK
#define FASTCD_CC_WORD_BLOCK 4
#endif
#if FASTCD_CC_WORD_BLOCK != 1 && FASTCD_CC_WORD_BLOCK != 2 && FASTCD_CC_WORD_BLOCK != 4
#error "FASTCD_CC_WORD_BLOCK must be 1, 2, or 4"
#endif

/* The expansion of a mask word does not depend on the coefficient type, so
 * a translation unit that includes this file more than once compiles it
 * once. */
#ifndef FASTCD_CC_EXPAND_WORD
#define FASTCD_CC_EXPAND_WORD

#include <stdint.h>
#include <string.h>

#include "generated/cariow_cariowa_masks.h"

// Expand one row word into the positions of its set bits without branches
static inline size_t cc_expand_word(uint64_t bits, uint8_t* positions) {
    size_t count = 0;

    /* For each byte, copy all eight table entries and advance by the byte's
     * population count, so that the next byte overwrites the unused ones. */
    for (size_t b = 0; b < 8; b++) {
        uint8_t byte = (uint8_t)(bits >> (8 * b));

        memcpy(positions + count, fastcd_cc_byte_positions[b][byte], 8);
        count += fastcd_cc_byte_popcount[byte];
    }
    return count;
}

#endif

// Apply the unnormalized Walsh-Hadamard transform in place
static void FASTCD_NAME(cc_wht)(FASTCD_REAL* restrict a, size_t dimension) {
    // Apply H in log2(N) stages, one binary index bit per stage; H^2 = N I
    for (size_t length = 1; length < dimension; length <<= 1) {
        // Partition into blocks whose two halves differ in the current bit
        for (size_t base = 0; base < dimension; base += 2 * length) {
            // Each H_2 butterfly sends (left,right) to (left+right,left-right)
            for (size_t offset = 0; offset < length; offset++) {
                FASTCD_REAL left = a[base + offset];
                FASTCD_REAL right = a[base + offset + length];

                a[base + offset] = left + right;
                a[base + offset + length] = left - right;
            }
        }
    }
}

/* The ^ operator is bitwise XOR, selecting the unique j with i xor j = k. */
// Accumulate x_i y_(i xor k) for i = base + positions[t] in M_k
#define FASTCD_CC_TERM(partial, t) \
    do { \
        size_t index = base + positions[t]; \
        partial = partial + x[index] * y[index ^ k]; \
    } while (0)

// Evaluate one product whose mask rows fit one group of words
static FASTCD_NOINLINE void FASTCD_NAME(cc_table_mul_short)(FASTCD_REAL* restrict out,
        const FASTCD_REAL* x, const FASTCD_REAL* y, size_t dimension,
        const uint64_t* masks, FASTCD_REAL* restrict scratch) {
    // Reserve N coefficients for each transform, keeping x and y for S_k
    FASTCD_REAL* transformed_x = scratch;
    FASTCD_REAL* transformed_y = scratch + dimension;
    const size_t words = dimension > 64 ? dimension / 64 : 1;
    const double inverse = 1.0 / (double)dimension;
    uint8_t positions[64 + 8];

    // Copy the coefficient vectors before applying H in place
    for (size_t i = 0; i < dimension; i++) {
        transformed_x[i] = x[i];
        transformed_y[i] = y[i];
    }
    // First two transforms: Hx and Hy
    FASTCD_NAME(cc_wht)(transformed_x, dimension);
    FASTCD_NAME(cc_wht)(transformed_y, dimension);
    // Hc = (Hx) odot (Hy): N coordinatewise products
    for (size_t i = 0; i < dimension; i++) {
        transformed_x[i] = transformed_x[i] * transformed_y[i];
    }
    // Third transform and H^(-1) = H/N recover c_k = sum_i x_i y_(i xor k)
    FASTCD_NAME(cc_wht)(transformed_x, dimension);
    for (size_t i = 0; i < dimension; i++) {
        transformed_x[i] = transformed_x[i] * inverse;
    }

    // Recover z_k from c_k using the correction set M_k encoded in row k
    for (size_t k = 0; k < dimension; k++) {
        const uint64_t* row = masks + k * words;
        // Independent partial sums of S_k
        FASTCD_REAL p0 = FASTCD_ZERO;
        FASTCD_REAL p1 = FASTCD_ZERO;
        FASTCD_REAL p2 = FASTCD_ZERO;
        FASTCD_REAL p3 = FASTCD_ZERO;
#if FASTCD_CC_TABLE_CHAINS == 8
        FASTCD_REAL p4 = FASTCD_ZERO;
        FASTCD_REAL p5 = FASTCD_ZERO;
        FASTCD_REAL p6 = FASTCD_ZERO;
        FASTCD_REAL p7 = FASTCD_ZERO;
#endif
        FASTCD_REAL correction;
        FASTCD_REAL result;

        // Decode M_k one 64-index block at a time; positions are word-local
        for (size_t w = 0; w < words; w++) {
            size_t base = 64 * w;
            size_t count = cc_expand_word(row[w], positions);
            size_t t = 0;

            // Deal the terms of S_k in turn to the chains
            for (; t + FASTCD_CC_TABLE_CHAINS <= count;
                    t += FASTCD_CC_TABLE_CHAINS) {
                FASTCD_CC_TERM(p0, t);
                FASTCD_CC_TERM(p1, t + 1);
                FASTCD_CC_TERM(p2, t + 2);
                FASTCD_CC_TERM(p3, t + 3);
#if FASTCD_CC_TABLE_CHAINS == 8
                FASTCD_CC_TERM(p4, t + 4);
                FASTCD_CC_TERM(p5, t + 5);
                FASTCD_CC_TERM(p6, t + 6);
                FASTCD_CC_TERM(p7, t + 7);
#endif
            }
            // Add this word's remaining selected terms to the first chain
            for (; t < count; t++) FASTCD_CC_TERM(p0, t);
        }
        // Combine the chains into S_k
#if FASTCD_CC_TABLE_CHAINS == 8
        correction = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
#else
        correction = (p0 + p1) + (p2 + p3);
#endif
        /* Subtracting 2 S_k flips the sign of each selected term, since
         * t - 2t = -t, and negating coordinate 0 gives z_0 = -(c_0 - 2 S_0). */
        result = transformed_x[k] - correction * 2.0;
        out[k] = k == 0 ? -result : result;
    }
}

// Evaluate one product from its sign-correction table without validation
static void FASTCD_NAME(cc_table_mul)(FASTCD_REAL* restrict out,
        const FASTCD_REAL* x, const FASTCD_REAL* y, size_t dimension,
        const uint64_t* masks, FASTCD_REAL* restrict scratch) {
    if (dimension <= 64 * FASTCD_CC_WORD_BLOCK) {
        FASTCD_NAME(cc_table_mul_short)(out, x, y, dimension, masks, scratch);
        return;
    }

    // Reserve N coefficients for each transform, keeping x and y for S_k
    FASTCD_REAL* transformed_x = scratch;
    FASTCD_REAL* transformed_y = scratch + dimension;
    const size_t words = dimension > 64 ? dimension / 64 : 1;
    const double inverse = 1.0 / (double)dimension;
    uint8_t positions[64 + 8];

    // Copy the coefficient vectors before applying H in place
    for (size_t i = 0; i < dimension; i++) {
        transformed_x[i] = x[i];
        transformed_y[i] = y[i];
    }
    // First two transforms: Hx and Hy
    FASTCD_NAME(cc_wht)(transformed_x, dimension);
    FASTCD_NAME(cc_wht)(transformed_y, dimension);
    // Hc = (Hx) odot (Hy): N coordinatewise products
    for (size_t i = 0; i < dimension; i++) {
        transformed_x[i] = transformed_x[i] * transformed_y[i];
    }
    // Third transform and H^(-1) = H/N recover c_k = sum_i x_i y_(i xor k)
    FASTCD_NAME(cc_wht)(transformed_x, dimension);
    for (size_t i = 0; i < dimension; i++) {
        transformed_x[i] = transformed_x[i] * inverse;
    }

    // Recover z_k from c_k using the correction set M_k encoded in row k
    for (size_t k = 0; k < dimension; k++) {
        const uint64_t* row = masks + k * words;
        size_t totals = 0;
        FASTCD_REAL correction;
        FASTCD_REAL result;

        for (size_t group = 0; group < words; group += FASTCD_CC_WORD_BLOCK) {
            size_t group_words = words - group < FASTCD_CC_WORD_BLOCK
                ? words - group : FASTCD_CC_WORD_BLOCK;
            size_t terms = 0;
            // Independent partial sums of this group's terms of S_k
            FASTCD_REAL p0 = FASTCD_ZERO;
            FASTCD_REAL p1 = FASTCD_ZERO;
            FASTCD_REAL p2 = FASTCD_ZERO;
            FASTCD_REAL p3 = FASTCD_ZERO;
#if FASTCD_CC_TABLE_CHAINS == 8
            FASTCD_REAL p4 = FASTCD_ZERO;
            FASTCD_REAL p5 = FASTCD_ZERO;
            FASTCD_REAL p6 = FASTCD_ZERO;
            FASTCD_REAL p7 = FASTCD_ZERO;
#endif

            // Decode M_k one 64-index block at a time; positions are word-local
            for (size_t w = group; w < group + group_words; w++) {
                size_t base = 64 * w;
                size_t count = cc_expand_word(row[w], positions);
                size_t t = 0;
                terms += count;

                // Deal the terms of S_k in turn to the chains
                for (; t + FASTCD_CC_TABLE_CHAINS <= count;
                        t += FASTCD_CC_TABLE_CHAINS) {
                    FASTCD_CC_TERM(p0, t);
                    FASTCD_CC_TERM(p1, t + 1);
                    FASTCD_CC_TERM(p2, t + 2);
                    FASTCD_CC_TERM(p3, t + 3);
#if FASTCD_CC_TABLE_CHAINS == 8
                    FASTCD_CC_TERM(p4, t + 4);
                    FASTCD_CC_TERM(p5, t + 5);
                    FASTCD_CC_TERM(p6, t + 6);
                    FASTCD_CC_TERM(p7, t + 7);
#endif
                }
                // Add this word's remaining selected terms to the first chain
                for (; t < count; t++) FASTCD_CC_TERM(p0, t);
            }
            if (terms == 0) continue;
            // Combine the chains into the group's total
#if FASTCD_CC_TABLE_CHAINS == 8
            correction = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
#else
            correction = (p0 + p1) + (p2 + p3);
#endif
            transformed_y[totals++] = correction;
        }
        // The second transform plane is dead; combine adjacent group totals
        for (size_t step = 1; step < totals; step <<= 1) {
            for (size_t i = 0; i + step < totals; i += 2 * step) {
                transformed_y[i] = transformed_y[i] + transformed_y[i + step];
            }
        }
        correction = totals == 0 ? FASTCD_ZERO : transformed_y[0];
        /* Subtracting 2 S_k flips the sign of each selected term, since
         * t - 2t = -t, and negating coordinate 0 gives z_0 = -(c_0 - 2 S_0). */
        result = transformed_x[k] - correction * 2.0;
        out[k] = k == 0 ? -result : result;
    }
}

#undef FASTCD_CC_TERM
