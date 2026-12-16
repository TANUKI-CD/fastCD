#ifndef FASTCD_SIMD_H
#define FASTCD_SIMD_H

#include <stddef.h>

/*
 * The SIMD kernels of real and complex multiplication: which builds have
 * them, the entry points that one lane count provides, the dimensions at
 * which they run, and the scratch they need.
 *
 * A kernel with L lanes carries L independent computations through every
 * instruction, either L products of a batch or L recursive calls of one
 * quasilinear product, and each lane performs the operations of the scalar
 * code in the same order. The lane count therefore changes the speed of a
 * product and never its result, so the scalar code, which every build keeps,
 * and the kernels of any lane count can serve the same call.
 *
 * GCC and Clang compile kernels with 2 lanes for every target with SSE2 or
 * AArch64 SIMD, unless FASTCD_DISABLE_SIMD is defined. On x86, builds that
 * define FASTCD_SIMD_X86 also compile kernels with 4 and 8 lanes, for AVX2
 * and AVX-512, and simd.c chooses among the three when a product runs. In
 * every other build FASTCD_HAVE_SIMD is 0 and every product runs the scalar
 * code.
 */
#if !defined(FASTCD_DISABLE_SIMD) && (defined(__GNUC__) || defined(__clang__)) \
        && (defined(__SSE2__) || defined(__aarch64__))
#define FASTCD_HAVE_SIMD 1
#else
#define FASTCD_HAVE_SIMD 0
#endif

/* The largest lane count this build can select. It sizes the scratch, which
 * must serve whichever kernel a processor selects, so the scratch of a
 * dimension is the same on every processor that runs one build. */
#if !FASTCD_HAVE_SIMD
#define FASTCD_SIMD_MAX_LANES 1
#elif defined(FASTCD_SIMD_X86)
#define FASTCD_SIMD_MAX_LANES 8
#else
#define FASTCD_SIMD_MAX_LANES 2
#endif

/* The quasilinear kernels add the terms of each long sum in blocks of eight,
 * as the scalar recursion does when FASTCD_SUM_BLOCK has its default value.
 * A build that changes the block length keeps the scalar quasilinear code,
 * whose results the kernels would no longer match. */
#if FASTCD_HAVE_SIMD && (!defined(FASTCD_SUM_BLOCK) || FASTCD_SUM_BLOCK == 8)
#define FASTCD_HAVE_SIMD_QL 1
#else
#define FASTCD_HAVE_SIMD_QL 0
#endif

/*
 * The kernels run at the dimensions below, which are measured choices, like
 * the tables of FASTCD_ALGORITHM_AUTO in fastcd.c, and may be retuned freely
 * because none of them changes a result.
 *
 * Batches put one product in each lane from dimension FASTCD_SIMD_BATCH_MIN.
 * A quasilinear batch above FASTCD_SIMD_QL_BATCH_MAX instead evaluates its
 * products one at a time with the single-product kernel, which is faster
 * there, and the same holds over C above FASTCD_SIMD_C128_BATCH_MAX. A
 * single quasilinear product uses a kernel from FASTCD_SIMD_QL_MIN over R
 * and FASTCD_SIMD_C128_MIN over C, and over R the 8-lane kernel only from
 * FASTCD_SIMD_QL_WIDE_MIN, below which the 4-lane kernel is faster. A direct
 * batch with 2 lanes starts at FASTCD_SIMD_DIRECT_PAIR_MIN, which is higher
 * on x86, where the compiler vectorizes the scalar leaves within one product
 * and they are faster than two products in the lanes up to dimension 32.
 */
#define FASTCD_SIMD_BATCH_MIN ((size_t)16)
#if defined(__aarch64__)
#define FASTCD_SIMD_DIRECT_PAIR_MIN ((size_t)16)
#else
#define FASTCD_SIMD_DIRECT_PAIR_MIN ((size_t)64)
#endif
#define FASTCD_SIMD_QL_BATCH_MAX ((size_t)128)
#define FASTCD_SIMD_QL_MIN ((size_t)32)
#define FASTCD_SIMD_QL_WIDE_MIN ((size_t)128)
#define FASTCD_SIMD_C128_MIN ((size_t)16)
#define FASTCD_SIMD_C128_BATCH_MAX ((size_t)64)

/* The doubles of packing storage that a batch may take from the stack, 40
 * KiB, which a fixed array can hold on small thread stacks. A batch that
 * needs no more keeps its planes there and asks nothing of the caller, so
 * the products that need no workspace in scalar code, which include every
 * product through dimension 16, need none in a batch either. Both
 * quasilinear batches stay within it at every dimension they run, at any
 * lane count. */
#define FASTCD_SIMD_STACK_DOUBLES ((size_t)5120)

/* The largest dimension at which a batch evaluates one generated leaf on
 * planes in the frame of its kernel, as simd_leaf_batch in simd_impl.h
 * explains. Such a batch takes no packing storage at all. It is a
 * quasilinear batch at dimension 16, or a Cariow-Cariowa batch of a
 * straight-line dimension through this one. */
#define FASTCD_SIMD_LEAF_MAX ((size_t)32)

/* One product of validated elements. Over R the arrays hold dimension
 * doubles, and over C they hold the real and imaginary part of each of
 * dimension coefficients in turn. */
typedef void FastCDSimdProduct(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace);

/* A validated strided batch whose count is a multiple of the lane count.
 * Strides count coefficients, which are doubles over R and pairs of doubles
 * over C, and an input stride of 0 repeats one element. */
typedef void FastCDSimdBatch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace);

typedef enum FastCDSimdProductKind {
    FASTCD_SIMD_QL_MUL,     // quasilinear product over R
    FASTCD_SIMD_QL_CROSS,   // alternating product over R
    FASTCD_SIMD_C128_MUL,   // quasilinear product over C
    FASTCD_SIMD_PRODUCT_KINDS
} FastCDSimdProductKind;

typedef enum FastCDSimdBatchKind {
    FASTCD_SIMD_QL_BATCH,       // quasilinear products over R
    FASTCD_SIMD_DIRECT_BATCH,   // direct products over R
    FASTCD_SIMD_CC_BATCH,       // Cariow-Cariowa products over R
    FASTCD_SIMD_C128_BATCH,     // quasilinear products over C
    FASTCD_SIMD_BATCH_KINDS
} FastCDSimdBatchKind;

/* The entry points of the kernels of one lane count, with a null pointer for
 * an operation that the build does not provide at that lane count. */
typedef struct FastCDSimdKernels {
    size_t lanes;
    const char* name;   // instruction set, as fastcd_simd_name reports it
    FastCDSimdProduct* product[FASTCD_SIMD_PRODUCT_KINDS];
    FastCDSimdBatch* batch[FASTCD_SIMD_BATCH_KINDS];
} FastCDSimdKernels;

// Return the widest kernels this processor runs with at most lanes lanes
const FastCDSimdKernels* fastcd_simd_kernels(size_t lanes);

// Return the kernel for one product of a dimension, or NULL for the scalar code
FastCDSimdProduct* fastcd_simd_product(FastCDSimdProductKind kind,
        size_t dimension);

/* The kernels take whole groups of products, the widest lane count first and
 * each narrower one on what the last left over, so that fewer products remain
 * than the narrowest kernel has lanes. The caller evaluates those with its
 * scalar code, and all of the batch when the return value is 0. */
// Evaluate the leading products of a validated batch and return their number
size_t fastcd_simd_batch(FastCDSimdBatchKind kind, double* restrict out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension,
        double* restrict workspace);

/* Tests lower the limit to run every lane count on one processor, and 1
 * selects the scalar code. The limit is not synchronized, so it must not
 * change while another thread multiplies. */
// Use kernels with at most lanes lanes from now on
void fastcd_simd_set_limit(size_t lanes);

// Return floor(log2(lanes)) for a lane count of 1, 2, 4, or 8
static inline size_t fastcd_simd_levels(size_t lanes) {
    return lanes >= 8 ? 3 : lanes >= 4 ? 2 : lanes >= 2 ? 1 : 0;
}

/*
 * A batch kernel packs its operands and its results into planes with one
 * vector per coordinate. Over R it needs at most five planes of dimension
 * vectors, three for the operands and the result and two of scratch, and
 * over C, where every coefficient has two parts, twice as many.
 */
// Return the vectors of packing storage of a batch kernel, or 0 where none runs
static inline size_t fastcd_simd_batch_vectors(FastCDSimdBatchKind kind,
        size_t dimension) {
#if FASTCD_HAVE_SIMD
    if (dimension < FASTCD_SIMD_BATCH_MIN) return 0;
    switch (kind) {
#if FASTCD_HAVE_SIMD_QL
        case FASTCD_SIMD_QL_BATCH:
            return dimension > FASTCD_SIMD_QL_BATCH_MAX ? 0 : 5 * dimension;
        case FASTCD_SIMD_C128_BATCH:
            return dimension > FASTCD_SIMD_C128_BATCH_MAX ? 0 : 10 * dimension;
#else
        case FASTCD_SIMD_QL_BATCH:
        case FASTCD_SIMD_C128_BATCH:
            return 0;
#endif
        case FASTCD_SIMD_DIRECT_BATCH:
        case FASTCD_SIMD_CC_BATCH:
        case FASTCD_SIMD_BATCH_KINDS:
        default:
            return 5 * dimension;
    }
#else
    (void)kind;
    (void)dimension;
    return 0;
#endif
}

/*
 * Only direct batches take packing storage from the workspace of the
 * caller, when the storage of the largest lane count of the build exceeds
 * FASTCD_SIMD_STACK_DOUBLES, with seven more doubles that let the kernel
 * align its planes to 64 bytes. The length is the same whichever kernel a
 * processor selects. The other batches always use the stack: the
 * quasilinear ones fit it, and a Cariow-Cariowa batch narrows its lane
 * count until its planes do, so that its workspace is that of the scalar
 * product.
 */
// Return the scratch length that a batch kernel needs from its caller
static inline size_t fastcd_simd_batch_workspace(FastCDSimdBatchKind kind,
        size_t dimension) {
    size_t doubles = FASTCD_SIMD_MAX_LANES
        * fastcd_simd_batch_vectors(kind, dimension);

    if (kind != FASTCD_SIMD_DIRECT_BATCH) return 0;
    return doubles <= FASTCD_SIMD_STACK_DOUBLES ? 0 : doubles + 7;
}

/*
 * A single-product kernel calls the kernel C_k on planes of doubles, of
 * dimension N / 2 over R and N over C. Each level that doubles the lanes
 * holds six planes of that many doubles, and the kernel at the full lane
 * count needs four more, which is 3N doubles per level and 2N over R and
 * twice both over C. A product over C first splits its operands and its
 * result into six planes of N doubles. Seven more doubles let the kernel
 * align its planes to 64 bytes.
 */
// Return the scratch length of a single-product kernel, or 0 where none runs
static inline size_t fastcd_simd_product_workspace(FastCDSimdProductKind kind,
        size_t dimension) {
#if FASTCD_HAVE_SIMD_QL
    size_t levels = fastcd_simd_levels(FASTCD_SIMD_MAX_LANES);

    if (kind == FASTCD_SIMD_C128_MUL) {
        if (dimension < FASTCD_SIMD_C128_MIN) return 0;
        return (6 * levels + 10) * dimension + 7;
    }
    if (dimension < FASTCD_SIMD_QL_MIN) return 0;
    return (3 * levels + 2) * dimension + 7;
#else
    (void)kind;
    (void)dimension;
    return 0;
#endif
}

#endif
