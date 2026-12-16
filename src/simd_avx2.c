/*
 * The SIMD kernels of real and complex multiplication with 4 lanes. The file
 * is compiled with -mavx2 and is called only on processors that simd.c finds
 * to have AVX2.
 */

#define FASTCD_SIMD_LANES 4
#include "simd_impl.h"
