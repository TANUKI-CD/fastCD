/*
 * The SIMD kernels of real and complex multiplication with 4 lanes, for AVX2.
 * The file is compiled with -mavx2, so simd.c calls its kernels only on
 * processors that have AVX2.
 */

#define FASTCD_SIMD_LANES 4
#include "simd_impl.h"
