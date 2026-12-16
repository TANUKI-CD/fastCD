/*
 * The SIMD kernels of real and complex multiplication with 2 lanes, for SSE2
 * or AArch64 SIMD. Every processor of a target on which the compiler enables
 * these instructions has them, so the file needs no flags of its own and
 * simd.c selects its kernels without a test at run time.
 */

#define FASTCD_SIMD_LANES 2
#include "simd_impl.h"
