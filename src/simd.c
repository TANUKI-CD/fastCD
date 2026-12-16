#include <stdint.h>

#include "fastcd_internal.h"
#include "simd.h"

/*
 * The selection among the SIMD kernels of real and complex multiplication,
 * and the public functions that report it.
 *
 * The 2-lane kernels need only instructions that every processor of their
 * target has, so a build that has them can always use them. On x86 the
 * 4-lane and 8-lane kernels need AVX2 and AVX-512F, which each selection
 * tests with __builtin_cpu_supports. That test reads a word that the
 * compiler's runtime library fills at startup, so the selection needs no
 * initialization or cache of its own. Because every lane count returns the
 * same result, the selection may differ between calls, between the products
 * of one batch, and between processors without changing any value computed.
 */

#if FASTCD_HAVE_SIMD
extern const FastCDSimdKernels fastcd_simd_kernels_2;
#if defined(FASTCD_SIMD_X86)
extern const FastCDSimdKernels fastcd_simd_kernels_4;
extern const FastCDSimdKernels fastcd_simd_kernels_8;
#endif
#endif

_Static_assert(FASTCD_SIMD_MAX_LANES == 1
        || (5 * FASTCD_SIMD_MAX_LANES * FASTCD_SIMD_QL_BATCH_MAX
                <= FASTCD_SIMD_STACK_DOUBLES
            && 10 * FASTCD_SIMD_MAX_LANES * FASTCD_SIMD_C128_BATCH_MAX
                <= FASTCD_SIMD_STACK_DOUBLES),
        "the quasilinear batches must fit FASTCD_SIMD_STACK_DOUBLES");

/* FASTCD_SIMD_LANE_LIMIT, a tuning definition for measurements (see
 * FASTCD_TUNING_DEFINITIONS in CMakeLists.txt), bounds the lane count of
 * every selection: 4 keeps the 8-lane kernels from being selected, and 2
 * leaves only the 2-lane kernels. Workspace lengths do not depend on it;
 * FASTCD_SIMD_MAX_LANES sets them. */
#ifndef FASTCD_SIMD_LANE_LIMIT
#define FASTCD_SIMD_LANE_LIMIT SIZE_MAX
#endif

// The limit that fastcd_simd_set_limit sets, SIZE_MAX for none
static size_t simd_limit = SIZE_MAX;

// Set the largest lane count that a selection may return
void fastcd_simd_set_limit(size_t lanes) {
    simd_limit = lanes;
}

// Return the widest kernels in use with at most lanes lanes, or NULL
const FastCDSimdKernels* fastcd_simd_kernels(size_t lanes) {
#if FASTCD_HAVE_SIMD
    if (lanes > simd_limit) lanes = simd_limit;
    if (lanes > FASTCD_SIMD_LANE_LIMIT) lanes = FASTCD_SIMD_LANE_LIMIT;
#if defined(FASTCD_SIMD_X86)
    if (lanes >= 8 && __builtin_cpu_supports("avx512f")) {
        return &fastcd_simd_kernels_8;
    }
    if (lanes >= 4 && __builtin_cpu_supports("avx2")) {
        return &fastcd_simd_kernels_4;
    }
#endif
    if (lanes >= 2) return &fastcd_simd_kernels_2;
#else
    (void)lanes;
    (void)simd_limit;
#endif
    return NULL;
}

// Return the kernel for one product of a dimension, or NULL for the scalar code
FastCDSimdProduct* fastcd_simd_product(FastCDSimdProductKind kind,
        size_t dimension) {
    const FastCDSimdKernels* kernels;
    size_t lanes = 8;

    if (kind == FASTCD_SIMD_C128_MUL) {
        if (dimension < FASTCD_SIMD_C128_MIN) return NULL;
    } else {
        if (dimension < FASTCD_SIMD_QL_MIN) return NULL;
        if (dimension < FASTCD_SIMD_QL_WIDE_MIN) lanes = 4;
    }
    kernels = fastcd_simd_kernels(lanes);
    return kernels != NULL ? kernels->product[kind] : NULL;
}

#if FASTCD_HAVE_SIMD
// Run whole groups of a batch on the kernels of at most limit lanes
static size_t simd_batch_groups(FastCDSimdBatchKind kind, double* restrict out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension, size_t limit,
        double* restrict workspace) {
    // Doubles per coefficient, which scale the strides of the arrays
    const size_t width = kind == FASTCD_SIMD_C128_BATCH ? 2 : 1;
    size_t done = 0;

    while (count - done >= 2) {
        size_t lanes = count - done < limit ? count - done : limit;
        const FastCDSimdKernels* kernels = fastcd_simd_kernels(lanes);
        size_t whole;

        if (kernels == NULL || kernels->batch[kind] == NULL) break;
        if (kind == FASTCD_SIMD_DIRECT_BATCH && kernels->lanes == 2
                && dimension < FASTCD_SIMD_DIRECT_PAIR_MIN) {
            break;
        }
        whole = (count - done) - (count - done) % kernels->lanes;
        kernels->batch[kind](out + done * out_stride * width, out_stride,
                x + done * x_stride * width, x_stride,
                y + done * y_stride * width, y_stride, whole, dimension,
                workspace);
        done += whole;
    }
    return done;
}

// Return whether the batch kernel of a dimension keeps its planes in its frame
static int simd_batch_in_frame(FastCDSimdBatchKind kind, size_t dimension) {
    if (kind == FASTCD_SIMD_QL_BATCH) return dimension == 16;
    if (kind == FASTCD_SIMD_CC_BATCH) {
        return dimension <= FASTCD_CC_LEAF && dimension <= FASTCD_SIMD_LEAF_MAX;
    }
    return 0;
}

/* The function is out of line so that its array stays out of the frame of
 * fastcd_simd_batch, and batches that take their storage from the caller,
 * or need none, do not reserve it. */
// Run a batch with its packing storage in a stack array
static __attribute__((noinline)) size_t simd_batch_on_stack(FastCDSimdBatchKind kind,
        double* restrict out, size_t out_stride, const double* x,
        size_t x_stride, const double* y, size_t y_stride, size_t count,
        size_t dimension, size_t limit) {
    _Alignas(64) double storage[FASTCD_SIMD_STACK_DOUBLES];

    return simd_batch_groups(kind, out, out_stride, x, x_stride, y, y_stride,
            count, dimension, limit, storage);
}
#endif

/* A batch whose kernel keeps its planes in its own frame is given no packing
 * storage. Any other batch takes it from the caller's workspace when
 * fastcd_simd_batch_workspace asks for it, and otherwise from the stack array
 * of simd_batch_on_stack, with as many lanes as the array holds, which leaves
 * the batch to the scalar code when that is fewer than 2. */
// Evaluate the leading products of a validated batch and return their number
size_t fastcd_simd_batch(FastCDSimdBatchKind kind, double* restrict out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension,
        double* restrict workspace) {
#if FASTCD_HAVE_SIMD
    size_t vectors = fastcd_simd_batch_vectors(kind, dimension);
    size_t limit;

    if (vectors == 0 || count < 2) return 0;
    if (simd_batch_in_frame(kind, dimension)) {
        return simd_batch_groups(kind, out, out_stride, x, x_stride, y,
                y_stride, count, dimension, SIZE_MAX, NULL);
    }
    if (fastcd_simd_batch_workspace(kind, dimension) != 0) {
        return simd_batch_groups(kind, out, out_stride, x, x_stride, y,
                y_stride, count, dimension, SIZE_MAX, workspace);
    }
    limit = FASTCD_SIMD_STACK_DOUBLES / vectors;
    if (limit < 2) return 0;
    return simd_batch_on_stack(kind, out, out_stride, x, x_stride, y, y_stride,
            count, dimension, limit);
#else
    (void)kind;
    (void)out;
    (void)out_stride;
    (void)x;
    (void)x_stride;
    (void)y;
    (void)y_stride;
    (void)count;
    (void)dimension;
    (void)workspace;
    return 0;
#endif
}

/* ---------- Public queries ---------- */

// Return the lane count of the widest kernels that a selection may return
int fastcd_simd_lanes(void) {
    const FastCDSimdKernels* kernels = fastcd_simd_kernels(SIZE_MAX);

    return kernels != NULL ? (int)kernels->lanes : 1;
}

// Return the instruction set of the widest kernels a selection may return
const char* fastcd_simd_name(void) {
    const FastCDSimdKernels* kernels = fastcd_simd_kernels(SIZE_MAX);

    return kernels != NULL ? kernels->name : "scalar";
}

// Return the name of the kernel that the fused sums run
const char* fastcd_sum_simd_name(void) {
    return fastcd_fused_sum_kernel_name();
}
