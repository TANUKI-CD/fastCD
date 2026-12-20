#ifndef FASTCD_SIMD_H
#define FASTCD_SIMD_H

#include <stddef.h>

/*
 * The interface between the scalar code of real and complex multiplication
 * and its SIMD kernels: which builds have the kernels, the dimensions at
 * which they run, their entry points, and the workspace they need.
 *
 * A vector of L doubles has L lanes, and a kernel with L lanes carries L
 * independent computations through each instruction, either L products of
 * a batch or L recursive calls of one quasilinear product. Every lane
 * performs the operations of the scalar code in the same order, so the
 * kernels of every lane count return the result of the scalar code, which
 * every build has and which evaluates the products the kernels do not take.
 *
 * The kernels keep operands, results, and scratch in planes, arrays that
 * hold one coordinate after another with one double at each coordinate for
 * each computation running side by side, so that with the lanes full each
 * coordinate of a plane is one vector. A batch kernel packs L elements into
 * planes, element l into lane l, and unpacks its results the same way. Its
 * packing storage, the storage it is given for its planes and scratch, is a
 * stack array or the caller's workspace, and a single-product kernel takes
 * its scratch from the workspace. A leaf is a generated straight-line
 * function of one dimension, from the headers in generated/, which
 * simd_impl.h compiles with vectors in place of doubles.
 *
 * GCC and Clang compile kernels with 2 lanes for every target with SSE2 or
 * AArch64 SIMD, unless FASTCD_DISABLE_SIMD is defined. On x86, builds that
 * define FASTCD_SIMD_X86 also compile kernels with 4 and 8 lanes, for AVX2
 * and AVX-512, and simd.c chooses among them when a product runs. In every
 * other build FASTCD_HAVE_SIMD is 0 and every product runs the scalar code.
 */
#if !defined(FASTCD_DISABLE_SIMD) && (defined(__GNUC__) || defined(__clang__)) \
        && (defined(__SSE2__) || defined(__aarch64__))
#define FASTCD_HAVE_SIMD 1
#else
#define FASTCD_HAVE_SIMD 0
#endif

/* The largest lane count that this build can select. The workspace lengths
 * below are computed for it, so that one length serves whichever kernels a
 * processor selects and is the same on every processor that runs the build. */
#if !FASTCD_HAVE_SIMD
#define FASTCD_SIMD_MAX_LANES 1
#elif defined(FASTCD_SIMD_X86)
#define FASTCD_SIMD_MAX_LANES 8
#else
#define FASTCD_SIMD_MAX_LANES 2
#endif

/* The quasilinear kernels add the terms of each long sum in blocks of eight,
 * as the scalar recursion does when FASTCD_SUM_BLOCK has its default value.
 * Their results would differ from the scalar code at any other block length,
 * so a build that sets one runs its quasilinear products, real and complex,
 * in scalar code. */
#if FASTCD_HAVE_SIMD && (!defined(FASTCD_SUM_BLOCK) || FASTCD_SUM_BLOCK == 8)
#define FASTCD_HAVE_SIMD_QL 1
#else
#define FASTCD_HAVE_SIMD_QL 0
#endif

/*
 * The dimensions at which the kernels run. They are measured choices, like
 * the tables of FASTCD_ALGORITHM_AUTO in fastcd.c, and none of them changes
 * a result, but they cannot go below the smallest dimensions that the
 * kernels handle: 2 for FASTCD_SIMD_BATCH_MIN, 16 for FASTCD_SIMD_C128_MIN,
 * and 32 for FASTCD_SIMD_QL_MIN.
 *
 * A batch over R puts one product in each lane from dimension
 * FASTCD_SIMD_BATCH_MIN, except that the 2-lane kernels start at
 * FASTCD_SIMD_PAIR_MIN, and for a direct batch at
 * FASTCD_SIMD_DIRECT_PAIR_MIN. Both are higher on x86, where the compilers
 * vectorize the scalar leaves within one product, which then match or beat
 * two products in the lanes below dimension 16, and for the direct leaves
 * through dimension 32. A quasilinear batch above
 * FASTCD_SIMD_QL_BATCH_MAX over R, or FASTCD_SIMD_C128_BATCH_MAX over C,
 * instead runs its products one at a time on the single-product kernel, which
 * is faster there. A single quasilinear product uses a kernel from
 * FASTCD_SIMD_QL_MIN over R and FASTCD_SIMD_C128_MIN over C, and over R the
 * 8-lane kernels only from FASTCD_SIMD_QL_WIDE_MIN, below which the 4-lane
 * kernels are faster.
 */
#define FASTCD_SIMD_BATCH_MIN ((size_t)2)
#if defined(__aarch64__)
#define FASTCD_SIMD_PAIR_MIN ((size_t)2)
#define FASTCD_SIMD_DIRECT_PAIR_MIN ((size_t)2)
#else
#define FASTCD_SIMD_PAIR_MIN ((size_t)16)
#define FASTCD_SIMD_DIRECT_PAIR_MIN ((size_t)64)
#endif

// The dimension from which one direct product runs the scalar code that is
// compiled for AVX2 or AVX-512
#ifndef FASTCD_SIMD_DIRECT_MUL_MIN
#define FASTCD_SIMD_DIRECT_MUL_MIN ((size_t)8)
#endif
#define FASTCD_SIMD_QL_BATCH_MAX ((size_t)128)
#define FASTCD_SIMD_QL_MIN ((size_t)32)
#define FASTCD_SIMD_QL_WIDE_MIN ((size_t)128)
#define FASTCD_SIMD_C128_MIN ((size_t)16)
#define FASTCD_SIMD_C128_BATCH_MAX ((size_t)64)

/* The length in doubles of the stack array that holds the packing storage
 * of a batch when it fits, 40 KiB in all, which small thread stacks can
 * spare. It is large enough that a batch needs no workspace wherever the
 * scalar product needs none, which includes every product through dimension
 * 16, and that the quasilinear batches, real and complex, fit it at every
 * dimension and lane count at which they run, as simd.c checks. */
#define FASTCD_SIMD_STACK_DOUBLES ((size_t)5120)

/* The largest dimension of a batch that runs one leaf on planes in the frame
 * of its kernel, as simd_leaf_batch in simd_impl.h explains, and so takes no
 * packing storage: any batch over R below dimension 16, a quasilinear batch
 * at dimension 16, or a Cariow-Cariowa batch at a dimension through this one
 * that has a straight-line kernel. The
 * constant also sizes the array of those planes, so it must equal 32, the
 * largest dimension at which a kernel calls simd_leaf_batch. */
#define FASTCD_SIMD_LEAF_MAX ((size_t)32)

/* A single-product kernel, for validated elements and a workspace of
 * fastcd_simd_product_workspace doubles. Over R the arrays hold dimension
 * doubles, and over C the real and imaginary parts of each of dimension
 * coefficients in turn. */
typedef void FastCDSimdProduct(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace);

/* A batch kernel, for a validated strided batch whose count is a multiple of
 * its lane count. Strides count coefficients, which are doubles over R and
 * pairs of doubles over C, and an input stride of 0 repeats one element. The
 * workspace is the packing storage, which need not be aligned, or NULL for
 * a kernel that keeps its planes in its own frame. */
typedef void FastCDSimdBatch(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, double* restrict workspace);

typedef enum FastCDSimdProductKind {
    FASTCD_SIMD_QL_MUL,     // quasilinear product over R
    FASTCD_SIMD_QL_CROSS,   // alternating product over R
    FASTCD_SIMD_C128_MUL,   // quasilinear product over C
    FASTCD_SIMD_OCTONION_MUL,   // octonion product of rank 44, dimension 8
    FASTCD_SIMD_DIRECT_MUL, // direct product over R in the scalar code
    FASTCD_SIMD_PRODUCT_KINDS
} FastCDSimdProductKind;

typedef enum FastCDSimdBatchKind {
    FASTCD_SIMD_QL_BATCH,       // quasilinear products over R
    FASTCD_SIMD_DIRECT_BATCH,   // direct products over R
    FASTCD_SIMD_CC_BATCH,       // Cariow-Cariowa products over R
    FASTCD_SIMD_C128_BATCH,     // quasilinear products over C
    FASTCD_SIMD_C128_DIRECT_BATCH,  // direct products over C, below dimension 16
    FASTCD_SIMD_OCTONION_BATCH, // octonion products of rank 44, dimension 8
    FASTCD_SIMD_C128_OCTONION_BATCH,    // the same over C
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

// Return the widest kernels in use with at most lanes lanes, or NULL
const FastCDSimdKernels* fastcd_simd_kernels(size_t lanes);

// Drop the code that direct.c selected for single products, after a new limit
void fastcd_direct_reset(void);

// Return the kernel for one product of a dimension, or NULL for the scalar code
FastCDSimdProduct* fastcd_simd_product(FastCDSimdProductKind kind,
        size_t dimension);

/* The kernels take whole groups of products, the widest kernels first and
 * each narrower one on what the last left over. The caller evaluates the
 * products that remain with its scalar code, all of them when the return
 * value is 0. */
// Evaluate the leading products of a validated batch and return their number
size_t fastcd_simd_batch(FastCDSimdBatchKind kind, double* restrict out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension,
        double* restrict workspace);

/* The limit caps the lane count of every later selection, including what
 * fastcd_simd_lanes and fastcd_simd_name report, and a limit of 1 selects
 * the scalar code. Tests and benchmarks lower it to run each lane count on
 * one processor. The limit is not synchronized, so it must not change while
 * another thread multiplies. */
// Set the largest lane count that a selection may return
void fastcd_simd_set_limit(size_t lanes);

// Return log2(lanes) for a lane count of 1, 2, 4, or 8
static inline size_t fastcd_simd_levels(size_t lanes) {
    return lanes >= 8 ? 3 : lanes >= 4 ? 2 : lanes >= 2 ? 1 : 0;
}

/*
 * The packing storage of a batch kernel is at most five planes of dimension
 * vectors over R, three for the operands and the result and two of scratch,
 * and twice as much over C, where every coefficient has two parts.
 */
// Return the vectors of packing storage of a batch kernel, or 0 where none runs
static inline size_t fastcd_simd_batch_vectors(FastCDSimdBatchKind kind,
        size_t dimension) {
#if FASTCD_HAVE_SIMD
    // The batches below dimension 16 keep their planes in their own frames
    if (dimension < 16) return 0;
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
        case FASTCD_SIMD_C128_DIRECT_BATCH:
        case FASTCD_SIMD_OCTONION_BATCH:
        case FASTCD_SIMD_C128_OCTONION_BATCH:
            return 0;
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
 * Only direct batches take their packing storage from the caller's
 * workspace, when the storage at the largest lane count of the build exceeds
 * FASTCD_SIMD_STACK_DOUBLES, with seven more doubles that let the kernel
 * align its planes to 64 bytes. A Cariow-Cariowa batch instead narrows its
 * lane count until its storage fits the stack array, so that its workspace
 * is that of the scalar product, and the quasilinear batches always fit.
 */
// Return the workspace length that a batch kernel needs from its caller
static inline size_t fastcd_simd_batch_workspace(FastCDSimdBatchKind kind,
        size_t dimension) {
    size_t doubles = FASTCD_SIMD_MAX_LANES
        * fastcd_simd_batch_vectors(kind, dimension);

    if (kind != FASTCD_SIMD_DIRECT_BATCH) return 0;
    return doubles <= FASTCD_SIMD_STACK_DOUBLES ? 0 : doubles + 7;
}

/*
 * A single-product kernel runs the kernel C_k on planes of N / 2 doubles over
 * R and N doubles over C, a length that every level of its recursion keeps,
 * because a level that doubles the lanes halves the dimension. Each such
 * level, one per doubling up to FASTCD_SIMD_MAX_LANES, holds six planes, the
 * operands and the result of its wider call, and the recursion at the full
 * lane count needs four more as scratch. Over R that is 3N doubles per level
 * plus 2N, and over C twice both, plus six planes of N doubles into which
 * the product first splits its operands and its result. Seven more doubles
 * let the kernel align its planes to 64 bytes.
 */
// Return the workspace length of a single-product kernel, or 0 where none runs
static inline size_t fastcd_simd_product_workspace(FastCDSimdProductKind kind,
        size_t dimension) {
#if FASTCD_HAVE_SIMD_QL
    size_t levels = fastcd_simd_levels(FASTCD_SIMD_MAX_LANES);

    if (kind == FASTCD_SIMD_DIRECT_MUL) return 0;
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
