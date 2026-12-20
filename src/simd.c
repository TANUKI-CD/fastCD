#include <string.h>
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
#if FASTCD_HAVE_SIMD
    fastcd_direct_reset();
#endif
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

    if (kind == FASTCD_SIMD_OCTONION_MUL) {
        if (dimension != 8) return NULL;
    } else if (kind == FASTCD_SIMD_DIRECT_MUL) {
        if (dimension < FASTCD_SIMD_DIRECT_MUL_MIN) return NULL;
    } else if (kind == FASTCD_SIMD_C128_MUL) {
        if (dimension < FASTCD_SIMD_C128_MIN) return NULL;
    } else {
        if (dimension < FASTCD_SIMD_QL_MIN) return NULL;
        if (dimension < FASTCD_SIMD_QL_WIDE_MIN) lanes = 4;
    }
    kernels = fastcd_simd_kernels(lanes);
    return kernels != NULL ? kernels->product[kind] : NULL;
}

#if FASTCD_HAVE_SIMD
// Return the doubles per coefficient of the arrays of a batch
static size_t simd_batch_width(FastCDSimdBatchKind kind) {
    return kind == FASTCD_SIMD_C128_BATCH
        || kind == FASTCD_SIMD_C128_DIRECT_BATCH
        || kind == FASTCD_SIMD_C128_OCTONION_BATCH ? 2 : 1;
}

/*
 * After the whole groups of a kernel, fewer products than its lanes remain,
 * and they would run in narrower groups and then in the scalar code. A group
 * costs about the same at every lane count, so simd_batch_groups instead
 * runs the kernel once more on the last elements of the batch when the
 * remainder would cost more than that one group. The repeated group computes
 * some products a second time and stores the same results again. The
 * function below gives the smallest remainder for which it does so. More
 * than half the lanes always qualify, since a narrower group and the scalar
 * products after it cost more than one group. From dimension 16, where a
 * scalar product costs several times a product of a group, the quasilinear
 * and Cariow-Cariowa batches repeat a group for smaller remainders, which
 * benchmarks/benchmark.py measures in batch mode with such counts. A direct
 * batch from dimension 16 has a fast scalar product, so on 4 lanes its
 * remainder stays with the scalar code.
 */
// Return the smallest remainder that runs as one more group of lanes products
static size_t simd_repeat_min(FastCDSimdBatchKind kind, size_t dimension,
        size_t lanes) {
    size_t minimum = lanes / 2 + 1;
    size_t measured;

    if (dimension < 16 || dimension > 64) return minimum;
    if (kind == FASTCD_SIMD_DIRECT_BATCH) return lanes > 4 ? minimum : lanes;
    measured = dimension == 16 ? 2 : 3;
    return measured < minimum ? measured : minimum;
}

/* A batch of fewer products than a kernel has lanes can still run as one
 * group: simd_batch_padded copies its elements into adjacent storage,
 * repeats the last one in the lanes left over, and copies the products back.
 * The storage is in its frame, so the function is out of line and takes only
 * batches whose padded arrays fit FASTCD_SIMD_PAD_DOUBLES each. The copies
 * cost more than the group saves below dimension 16, and five products of
 * elements of 64 doubles or more cost less as a group of four and one scalar
 * product than as a padded group of eight. */
#define FASTCD_SIMD_PAD_DOUBLES ((size_t)512)

// Return the smallest count that runs as one padded group of lanes products
static size_t simd_pad_min(FastCDSimdBatchKind kind, size_t dimension,
        size_t lanes) {
    if (dimension < 16) return lanes;
    // The cost follows the doubles of an element, two per coefficient over C
    if (lanes == 8 && dimension * simd_batch_width(kind) >= 64) return 6;
    return simd_repeat_min(kind, dimension, lanes);
}

// Run count products as one group of lanes products on copies of the elements
static __attribute__((noinline)) void simd_batch_padded(FastCDSimdBatch* kernel,
        size_t width, double* restrict out, size_t out_stride, const double* x,
        size_t x_stride, const double* y, size_t y_stride, size_t count,
        size_t dimension, size_t lanes, double* restrict workspace) {
    _Alignas(64) double storage[3 * FASTCD_SIMD_PAD_DOUBLES];
    // Doubles and bytes of one element
    const size_t length = dimension * width;
    const size_t bytes = length * sizeof(double);
    double* padded_x = storage;
    double* padded_y = padded_x + lanes * length;
    double* padded_out = padded_y + lanes * length;

    for (size_t lane = 0; lane < lanes; lane++) {
        size_t element = lane < count ? lane : count - 1;

        memcpy(padded_x + lane * length, x + element * x_stride * width, bytes);
        memcpy(padded_y + lane * length, y + element * y_stride * width, bytes);
    }
    kernel(padded_out, dimension, padded_x, dimension, padded_y, dimension,
            lanes, dimension, workspace);
    for (size_t element = 0; element < count; element++) {
        memcpy(out + element * out_stride * width, padded_out + element * length,
                bytes);
    }
}

/* A batch smaller than the next lane count above it runs as one padded
 * group when simd_pad_min allows, and storage_limit is the largest lane
 * count whose planes fit the packing storage. Any other batch gives whole
 * groups to the widest kernels first. */
// Run a batch on the kernels of at most limit lanes and return the products done
static size_t simd_batch_groups(FastCDSimdBatchKind kind, double* restrict out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension, size_t limit,
        size_t storage_limit, double* restrict workspace) {
    // Doubles per coefficient, which scale the strides of the arrays
    const size_t width = simd_batch_width(kind);
    size_t done = 0;

    if (count > 2 && count < 8 && (count & (count - 1)) != 0) {
        size_t lanes = count < 4 ? 4 : 8;
        const FastCDSimdKernels* kernels = fastcd_simd_kernels(lanes);

        if (kernels != NULL && kernels->lanes == lanes
                && kernels->batch[kind] != NULL && lanes <= storage_limit
                && lanes * dimension * width <= FASTCD_SIMD_PAD_DOUBLES
                && count >= simd_pad_min(kind, dimension, lanes)) {
            simd_batch_padded(kernels->batch[kind], width, out, out_stride, x,
                    x_stride, y, y_stride, count, dimension, lanes, workspace);
            return count;
        }
    }
    while (count - done >= 2) {
        size_t lanes = count - done < limit ? count - done : limit;
        const FastCDSimdKernels* kernels = fastcd_simd_kernels(lanes);
        size_t whole;

        if (kernels == NULL || kernels->batch[kind] == NULL) break;
        if (kernels->lanes == 2
                && dimension < (kind == FASTCD_SIMD_DIRECT_BATCH
                    ? FASTCD_SIMD_DIRECT_PAIR_MIN : FASTCD_SIMD_PAIR_MIN)) {
            break;
        }
        // The lane counts are powers of two
        whole = (count - done) & ~(kernels->lanes - 1);
        kernels->batch[kind](out + done * out_stride * width, out_stride,
                x + done * x_stride * width, x_stride,
                y + done * y_stride * width, y_stride, whole, dimension,
                workspace);
        done += whole;
        if (count - done >= simd_repeat_min(kind, dimension, kernels->lanes)) {
            // The last lanes elements, of which the first were done above
            done = count - kernels->lanes;
            kernels->batch[kind](out + done * out_stride * width, out_stride,
                    x + done * x_stride * width, x_stride,
                    y + done * y_stride * width, y_stride, kernels->lanes,
                    dimension, workspace);
            return count;
        }
    }
    return done;
}

// Return whether the batch kernel of a dimension keeps its planes in its frame
static int simd_batch_in_frame(FastCDSimdBatchKind kind, size_t dimension) {
    if (dimension < 16) return dimension >= FASTCD_SIMD_BATCH_MIN;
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
            count, dimension, limit, limit, storage);
}
#endif

/* A batch whose kernel keeps its planes in its own frame is given no packing
 * storage. Below dimension 16 such a kernel with more lanes than an element
 * has doubles reads adjacent elements, so a batch with any other stride runs
 * on at most as many lanes as an element has doubles. Any other batch takes its
 * storage from the caller's workspace when fastcd_simd_batch_workspace asks
 * for it, and otherwise from the stack array of simd_batch_on_stack, with as
 * many lanes as the array holds, which leaves the batch to the scalar code
 * when that is fewer than 2. */
// Evaluate the leading products of a validated batch and return their number
size_t fastcd_simd_batch(FastCDSimdBatchKind kind, double* restrict out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension,
        double* restrict workspace) {
#if FASTCD_HAVE_SIMD
    size_t vectors = fastcd_simd_batch_vectors(kind, dimension);
    size_t limit;

    if (count < 2) return 0;
    if (simd_batch_in_frame(kind, dimension)) {
        limit = out_stride == dimension && x_stride == dimension
            && y_stride == dimension ? SIZE_MAX
            : simd_batch_width(kind) * dimension;
        return simd_batch_groups(kind, out, out_stride, x, x_stride, y,
                y_stride, count, dimension, limit, SIZE_MAX, NULL);
    }
    if (vectors == 0) return 0;
    if (fastcd_simd_batch_workspace(kind, dimension) != 0) {
        return simd_batch_groups(kind, out, out_stride, x, x_stride, y,
                y_stride, count, dimension, SIZE_MAX, SIZE_MAX, workspace);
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
