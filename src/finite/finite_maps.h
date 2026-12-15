/* The constant CRT (Chinese remainder theorem) tables of
 * generated/finite_maps.c, which depend only on p and d, never on the field
 * polynomial, and a helper that reduces powers of t by that polynomial when a
 * call adapts the tables to its field. fastcd_ff_small_maps is indexed by the
 * position of p among 3, 5, and 7, and by d - 1. */

#ifndef FASTCD_FF_FINITE_MAPS_H
#define FASTCD_FF_FINITE_MAPS_H
#include <string.h>
#include "finite_backend.h"

/* The CRT tensor for p = 3, 5, or 7 and one degree d, before reduction by the
 * field polynomial. input[j] holds the value of t^j in each of the rank
 * channels, and output[k] the weight of each channel in the coefficient of
 * t^k of a product, for k < total. rank, total, and reserved fill 64 bytes,
 * and each row is padded with zeros to 64 bytes, so that a row can be read as
 * one 64-byte load or two 32-byte loads without masking. */
typedef struct {
    uint8_t rank, total, reserved[62];
    uint8_t input[12][64];
    uint8_t output[25][64];
} FastCDFFSmallMap;

// Map tables generated into finite_maps.c
FASTCD_FF_PRIVATE extern const FastCDFFSmallMap fastcd_ff_small_maps[3][12];
FASTCD_FF_PRIVATE extern const size_t fastcd_ff_linear_offset[12];
FASTCD_FF_PRIVATE extern const uint64_t fastcd_ff_linear_low[2300];
FASTCD_FF_PRIVATE extern const uint16_t fastcd_ff_linear_high[2300];

// Compute t^k modulo the field polynomial to project the universal CRT maps
static inline __attribute__((unused)) void fastcd_ff_small_remainders(
        uint32_t r[25][12], const FastCDField* f, size_t total, uint32_t prime) {
    memset(r, 0, 25 * 12 * sizeof(uint32_t));
    size_t d = f->degree;
    for (size_t k = 0; k < d; k++) r[k][k] = 1;
    for (size_t k = d; k < total; k++) {
        uint32_t carry = r[k - 1][d - 1];
        for (size_t j = 0; j < d; j++)
            r[k][j] = ((j ? r[k - 1][j - 1] : 0) + carry * f->negative[j]) % prime;
    }
}
#endif
