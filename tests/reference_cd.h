#ifndef REFERENCE_CD_H
#define REFERENCE_CD_H

#include <stddef.h>

#include "fastcd/fastcd.h"

/*
 * Independent oracles for Cayley-Dickson products, used by the tests and by
 * the verification in benchmark.c. They share no code with the library:
 * dimension validation, conjugation, and basis signs are derived here, and
 * both oracles favor clarity over speed.
 */

// Compute the sign in e_left * e_right = sign * e_(left XOR right)
FastCDStatus reference_cd_basis_sign(size_t dimension, size_t left_index,
        size_t right_index, int* sign);

// Set out = xy by the defining doubling recursion; out must not alias inputs
FastCDStatus reference_cd_mul_f64(double* out, const double* x,
        const double* y, size_t dimension);

/*
 * This oracle computes each coordinate out[k] as the signed sum over i of
 * x[i] y[i XOR k], accumulated in long double with Neumaier compensation,
 * with the signs of reference_cd_basis_sign. Because those signs and
 * reference_cd_mul_f64 transcribe the doubling formula separately, a
 * transcription error cannot be common to both oracles. It costs
 * O(N^2 log N) and is meant for dimensions up to 1024.
 */
// Set out = xy as a compensated signed sum over the basis multiplication table
FastCDStatus reference_cd_mul_signed_f64(double* out, const double* x,
        const double* y, size_t dimension);

#endif
