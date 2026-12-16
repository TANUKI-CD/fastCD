/*
 * The SIMD kernels of real and complex multiplication with 8 lanes. The file
 * is compiled with -mavx512f and is called only on processors that simd.c
 * finds to have AVX-512F.
 */

#define FASTCD_SIMD_LANES 8
#include "simd_impl.h"
