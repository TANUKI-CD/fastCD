/*
 * The SIMD kernels of real and complex multiplication with 2 lanes, for
 * SSE2 and AArch64 SIMD, which every processor of those targets has, so the
 * file is compiled without instruction-set flags.
 */

#define FASTCD_SIMD_LANES 2
#include "simd_impl.h"
