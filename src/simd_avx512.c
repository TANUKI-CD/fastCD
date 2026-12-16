/*
 * The SIMD kernels of real and complex multiplication with 8 lanes, for
 * AVX-512F. The file is compiled with -mavx512f, so simd.c calls its kernels
 * only on processors that have AVX-512F.
 */

#define FASTCD_SIMD_LANES 8
#include "simd_impl.h"
