/*
 * The SIMD kernels of one lane count, FASTCD_SIMD_LANES, which simd_base.c,
 * simd_avx2.c, and simd_avx512.c each include once and compile for their
 * instruction set. The file defines the lane types and the packing of
 * elements into planes, instantiates the scalar templates and the leaves at
 * the lane types, includes the kernels of each algorithm, and collects their
 * entry points in the table that simd.c selects from.
 *
 * A lane type is a vector of 2, 4, or 8 doubles, and FastCDVec is the one
 * with FASTCD_SIMD_LANES lanes. Arithmetic on a vector acts on each lane
 * separately, so a template instantiated with FASTCD_REAL naming a lane type
 * performs its scalar operations in every lane at once. The kernels use the
 * vector extensions of GCC and Clang and no instruction-set intrinsics, so
 * the same source serves SSE2, AVX2, AVX-512, and AArch64 SIMD. AVX-512F and
 * AArch64 SIMD have fused multiply-add instructions, so equality with the
 * scalar code also relies on the -ffp-contract=off of CMakeLists.txt, which
 * keeps the compiler from fusing a multiplication with an addition.
 */

#include <stddef.h>
#include <stdint.h>

#include "fastcd_internal.h"
#include "simd.h"

#if FASTCD_HAVE_SIMD

#if FASTCD_SIMD_LANES != 2 && FASTCD_SIMD_LANES != 4 && FASTCD_SIMD_LANES != 8
#error "FASTCD_SIMD_LANES must be 2, 4, or 8"
#endif

#define FASTCD_SIMD_PASTE_TOKENS(a, b) a##b
#define FASTCD_SIMD_PASTE(a, b) FASTCD_SIMD_PASTE_TOKENS(a, b)
#define FASTCD_SIMD_INLINE static inline __attribute__((always_inline))
#ifndef FASTCD_NOINLINE
#define FASTCD_NOINLINE __attribute__((noinline))
#endif
// Compile every function that the marked function calls into its body
#define FASTCD_SIMD_FLATTEN __attribute__((flatten))

/* ---------- Lane types ---------- */

typedef double FastCDLanes2 __attribute__((vector_size(16)));
#if FASTCD_SIMD_LANES >= 4
typedef double FastCDLanes4 __attribute__((vector_size(32)));
#endif
#if FASTCD_SIMD_LANES == 8
typedef double FastCDLanes8 __attribute__((vector_size(64)));
#endif
typedef FASTCD_SIMD_PASTE(FastCDLanes, FASTCD_SIMD_LANES) FastCDVec;

/* The same vector read from or written to any array of doubles, whatever
 * its alignment. */
typedef double FastCDVecUnaligned
        __attribute__((vector_size(8 * FASTCD_SIMD_LANES), aligned(8), may_alias));

// Name a function of the instantiation at FastCDVec
#define FASTCD_VEC(name) \
    FASTCD_SIMD_PASTE(FASTCD_SIMD_PASTE(fastcd_lanes, FASTCD_SIMD_LANES), _##name)

// Load FASTCD_SIMD_LANES adjacent doubles
FASTCD_SIMD_INLINE FastCDVec simd_load(const double* p) {
    return *(const FastCDVecUnaligned*)p;
}

// Store FASTCD_SIMD_LANES adjacent doubles
FASTCD_SIMD_INLINE void simd_store(double* p, FastCDVec v) {
    *(FastCDVecUnaligned*)p = v;
}

// Broadcast one double to every lane
FASTCD_SIMD_INLINE FastCDVec simd_broadcast(double value) {
    FastCDVec v;

    for (size_t l = 0; l < FASTCD_SIMD_LANES; l++) v[l] = value;
    return v;
}

// Return the first 64-byte boundary inside a workspace of doubles
FASTCD_SIMD_INLINE double* simd_align(double* workspace) {
    return workspace + (-(uintptr_t)workspace & 63) / sizeof(double);
}

/* ---------- Rearranging lanes ---------- */

/* FASTCD_SIMD_PICK selects FASTCD_SIMD_LANES lanes, by constant index, from
 * the 2 * FASTCD_SIMD_LANES lanes of a followed by b. GCC before version 12
 * has no __builtin_shufflevector and takes the indices as a vector. */
#if defined(__clang__) || __GNUC__ >= 12
#define FASTCD_SIMD_PICK(a, b, ...) __builtin_shufflevector(a, b, __VA_ARGS__)
#else
typedef long long FastCDVecIndex __attribute__((vector_size(8 * FASTCD_SIMD_LANES)));
#define FASTCD_SIMD_PICK(a, b, ...) \
    __builtin_shuffle(a, b, (FastCDVecIndex){__VA_ARGS__})
#endif

// Select lane index(k, group) of a followed by b for every lane k
#if FASTCD_SIMD_LANES == 2
#define FASTCD_SIMD_SELECT(a, b, index, group) \
    FASTCD_SIMD_PICK(a, b, index(0, group), index(1, group))
#elif FASTCD_SIMD_LANES == 4
#define FASTCD_SIMD_SELECT(a, b, index, group) \
    FASTCD_SIMD_PICK(a, b, index(0, group), index(1, group), index(2, group), \
            index(3, group))
#else
#define FASTCD_SIMD_SELECT(a, b, index, group) \
    FASTCD_SIMD_PICK(a, b, index(0, group), index(1, group), index(2, group), \
            index(3, group), index(4, group), index(5, group), \
            index(6, group), index(7, group))
#endif

/*
 * The lane indices of four rearrangements of two vectors a and b, each
 * divided into runs of group adjacent lanes. Interleaving the runs gives
 * a0 b0 a1 b1 ..., twice FASTCD_SIMD_LANES lanes, of which INTERLEAVE_LOW
 * indexes the first half and INTERLEAVE_HIGH the second. In the other
 * direction, EVEN_RUNS indexes the runs at even positions of a followed by
 * b, and ODD_RUNS those at odd positions, which undoes the interleaving.
 */
#define FASTCD_SIMD_INTERLEAVE_LOW(k, group) \
    ((((k) / (group)) % 2) * FASTCD_SIMD_LANES \
            + (((k) / (group)) / 2) * (group) + (k) % (group))
#define FASTCD_SIMD_INTERLEAVE_HIGH(k, group) \
    (FASTCD_SIMD_INTERLEAVE_LOW(k, group) + FASTCD_SIMD_LANES / 2)
#define FASTCD_SIMD_EVEN_RUNS(k, group) \
    (2 * ((k) / (group)) * (group) + (k) % (group))
#define FASTCD_SIMD_ODD_RUNS(k, group) \
    (FASTCD_SIMD_EVEN_RUNS(k, group) + (group))

// Apply one rearrangement, branching on group so that each index is constant
#if FASTCD_SIMD_LANES == 2
#define FASTCD_SIMD_BY_GROUP(a, b, index, group) \
    return FASTCD_SIMD_SELECT(a, b, index, 1)
#elif FASTCD_SIMD_LANES == 4
#define FASTCD_SIMD_BY_GROUP(a, b, index, group) \
    if ((group) == 2) return FASTCD_SIMD_SELECT(a, b, index, 2); \
    return FASTCD_SIMD_SELECT(a, b, index, 1)
#else
#define FASTCD_SIMD_BY_GROUP(a, b, index, group) \
    if ((group) == 4) return FASTCD_SIMD_SELECT(a, b, index, 4); \
    if ((group) == 2) return FASTCD_SIMD_SELECT(a, b, index, 2); \
    return FASTCD_SIMD_SELECT(a, b, index, 1)
#endif

// Return the first half of the interleaved runs of a and b
FASTCD_SIMD_INLINE FastCDVec simd_interleave_low(FastCDVec a, FastCDVec b,
        size_t group) {
    (void)group;
    FASTCD_SIMD_BY_GROUP(a, b, FASTCD_SIMD_INTERLEAVE_LOW, group);
}

// Return the second half of the interleaved runs of a and b
FASTCD_SIMD_INLINE FastCDVec simd_interleave_high(FastCDVec a, FastCDVec b,
        size_t group) {
    (void)group;
    FASTCD_SIMD_BY_GROUP(a, b, FASTCD_SIMD_INTERLEAVE_HIGH, group);
}

// Return the runs at even positions of a followed by b
FASTCD_SIMD_INLINE FastCDVec simd_even_runs(FastCDVec a, FastCDVec b,
        size_t group) {
    (void)group;
    FASTCD_SIMD_BY_GROUP(a, b, FASTCD_SIMD_EVEN_RUNS, group);
}

// Return the runs at odd positions of a followed by b
FASTCD_SIMD_INLINE FastCDVec simd_odd_runs(FastCDVec a, FastCDVec b,
        size_t group) {
    (void)group;
    FASTCD_SIMD_BY_GROUP(a, b, FASTCD_SIMD_ODD_RUNS, group);
}

/* On entry v[r] holds row r of a square of FASTCD_SIMD_LANES by
 * FASTCD_SIMD_LANES doubles, and on return it holds column r. */
// Transpose a square of doubles held as FASTCD_SIMD_LANES vectors
FASTCD_SIMD_INLINE void simd_transpose(FastCDVec* v) {
#if FASTCD_SIMD_LANES == 2
    FastCDVec a = v[0];
    FastCDVec b = v[1];

    v[0] = FASTCD_SIMD_PICK(a, b, 0, 2);
    v[1] = FASTCD_SIMD_PICK(a, b, 1, 3);
#elif FASTCD_SIMD_LANES == 4
    // Pair the rows, then pair the pairs
    FastCDVec a0 = FASTCD_SIMD_PICK(v[0], v[1], 0, 4, 2, 6);
    FastCDVec a1 = FASTCD_SIMD_PICK(v[0], v[1], 1, 5, 3, 7);
    FastCDVec b0 = FASTCD_SIMD_PICK(v[2], v[3], 0, 4, 2, 6);
    FastCDVec b1 = FASTCD_SIMD_PICK(v[2], v[3], 1, 5, 3, 7);

    v[0] = FASTCD_SIMD_PICK(a0, b0, 0, 1, 4, 5);
    v[1] = FASTCD_SIMD_PICK(a1, b1, 0, 1, 4, 5);
    v[2] = FASTCD_SIMD_PICK(a0, b0, 2, 3, 6, 7);
    v[3] = FASTCD_SIMD_PICK(a1, b1, 2, 3, 6, 7);
#else
    // Pair the rows, then the pairs, then the quadruples
    FastCDVec a0 = FASTCD_SIMD_PICK(v[0], v[1], 0, 8, 2, 10, 4, 12, 6, 14);
    FastCDVec a1 = FASTCD_SIMD_PICK(v[0], v[1], 1, 9, 3, 11, 5, 13, 7, 15);
    FastCDVec b0 = FASTCD_SIMD_PICK(v[2], v[3], 0, 8, 2, 10, 4, 12, 6, 14);
    FastCDVec b1 = FASTCD_SIMD_PICK(v[2], v[3], 1, 9, 3, 11, 5, 13, 7, 15);
    FastCDVec c0 = FASTCD_SIMD_PICK(v[4], v[5], 0, 8, 2, 10, 4, 12, 6, 14);
    FastCDVec c1 = FASTCD_SIMD_PICK(v[4], v[5], 1, 9, 3, 11, 5, 13, 7, 15);
    FastCDVec d0 = FASTCD_SIMD_PICK(v[6], v[7], 0, 8, 2, 10, 4, 12, 6, 14);
    FastCDVec d1 = FASTCD_SIMD_PICK(v[6], v[7], 1, 9, 3, 11, 5, 13, 7, 15);
    FastCDVec e0 = FASTCD_SIMD_PICK(a0, b0, 0, 1, 4, 5, 8, 9, 12, 13);
    FastCDVec e1 = FASTCD_SIMD_PICK(a1, b1, 0, 1, 4, 5, 8, 9, 12, 13);
    FastCDVec e2 = FASTCD_SIMD_PICK(a0, b0, 2, 3, 6, 7, 10, 11, 14, 15);
    FastCDVec e3 = FASTCD_SIMD_PICK(a1, b1, 2, 3, 6, 7, 10, 11, 14, 15);
    FastCDVec f0 = FASTCD_SIMD_PICK(c0, d0, 0, 1, 4, 5, 8, 9, 12, 13);
    FastCDVec f1 = FASTCD_SIMD_PICK(c1, d1, 0, 1, 4, 5, 8, 9, 12, 13);
    FastCDVec f2 = FASTCD_SIMD_PICK(c0, d0, 2, 3, 6, 7, 10, 11, 14, 15);
    FastCDVec f3 = FASTCD_SIMD_PICK(c1, d1, 2, 3, 6, 7, 10, 11, 14, 15);

    v[0] = FASTCD_SIMD_PICK(e0, f0, 0, 1, 4, 5, 8, 9, 12, 13);
    v[1] = FASTCD_SIMD_PICK(e1, f1, 0, 1, 4, 5, 8, 9, 12, 13);
    v[2] = FASTCD_SIMD_PICK(e2, f2, 0, 1, 4, 5, 8, 9, 12, 13);
    v[3] = FASTCD_SIMD_PICK(e3, f3, 0, 1, 4, 5, 8, 9, 12, 13);
    v[4] = FASTCD_SIMD_PICK(e0, f0, 2, 3, 6, 7, 10, 11, 14, 15);
    v[5] = FASTCD_SIMD_PICK(e1, f1, 2, 3, 6, 7, 10, 11, 14, 15);
    v[6] = FASTCD_SIMD_PICK(e2, f2, 2, 3, 6, 7, 10, 11, 14, 15);
    v[7] = FASTCD_SIMD_PICK(e3, f3, 2, 3, 6, 7, 10, 11, 14, 15);
#endif
}

/* ---------- Packing elements into planes ---------- */

/*
 * simd_pack copies count coordinates of FASTCD_SIMD_LANES elements, stride
 * doubles apart, into vectors with element l in lane l, and writes the vector
 * of coordinate j to planes[j * step]: a step of 1 fills one plane, and a
 * larger step interleaves several. simd_unpack is its inverse. Both
 * transpose FASTCD_SIMD_LANES coordinates at a time, so count must be a
 * multiple of FASTCD_SIMD_LANES. The elements need no particular alignment.
 *
 * With 2 lanes the transposition is one interleaving, which both functions
 * write out without the array v of the general case. simd_leaf_batch needs
 * the compiler to unroll these loops completely, and Clang counts the copies
 * through v against the size it allows an unrolled loop, so it would not
 * unroll the 16 iterations that 2 lanes take at dimension 32.
 */
// Pack count coordinates of FASTCD_SIMD_LANES strided elements into vectors
FASTCD_SIMD_INLINE void simd_pack(FastCDVec* restrict planes, size_t step,
        const double* elements, size_t stride, size_t count) {
#if FASTCD_SIMD_LANES == 2
    for (size_t j = 0; j < count; j += 2) {
        FastCDVec a = simd_load(elements + j);
        FastCDVec b = simd_load(elements + stride + j);

        planes[j * step] = simd_interleave_low(a, b, 1);
        planes[(j + 1) * step] = simd_interleave_high(a, b, 1);
    }
#else
    for (size_t j = 0; j < count; j += FASTCD_SIMD_LANES) {
        FastCDVec v[FASTCD_SIMD_LANES];

        for (size_t l = 0; l < FASTCD_SIMD_LANES; l++) {
            v[l] = simd_load(elements + l * stride + j);
        }
        simd_transpose(v);
        for (size_t c = 0; c < FASTCD_SIMD_LANES; c++) {
            planes[(j + c) * step] = v[c];
        }
    }
#endif
}

// Unpack count coordinates of vectors into FASTCD_SIMD_LANES strided elements
FASTCD_SIMD_INLINE void simd_unpack(double* restrict elements, size_t stride,
        const FastCDVec* planes, size_t step, size_t count) {
#if FASTCD_SIMD_LANES == 2
    for (size_t j = 0; j < count; j += 2) {
        FastCDVec a = planes[j * step];
        FastCDVec b = planes[(j + 1) * step];

        simd_store(elements + j, simd_interleave_low(a, b, 1));
        simd_store(elements + stride + j, simd_interleave_high(a, b, 1));
    }
#else
    for (size_t j = 0; j < count; j += FASTCD_SIMD_LANES) {
        FastCDVec v[FASTCD_SIMD_LANES];

        for (size_t c = 0; c < FASTCD_SIMD_LANES; c++) {
            v[c] = planes[(j + c) * step];
        }
        simd_transpose(v);
        for (size_t l = 0; l < FASTCD_SIMD_LANES; l++) {
            simd_store(elements + l * stride + j, v[l]);
        }
    }
#endif
}

// A product of FASTCD_SIMD_LANES elements packed into planes
typedef void FastCDSimdPlaneKernel(FastCDVec* restrict out, const FastCDVec* x,
        const FastCDVec* y, size_t dimension, FastCDVec* restrict scratch);

/* The workspace holds three planes of dimension vectors, for both operands
 * and the result, and then the scratch of the kernel. */
// Evaluate a batch through a kernel on planes, one element per lane
FASTCD_SIMD_INLINE void simd_plane_batch(double* restrict out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension,
        double* restrict workspace, FastCDSimdPlaneKernel* kernel) {
    FastCDVec* x_plane = (FastCDVec*)(void*)simd_align(workspace);
    FastCDVec* y_plane = x_plane + dimension;
    FastCDVec* out_plane = y_plane + dimension;
    FastCDVec* scratch = out_plane + dimension;

    for (size_t i = 0; i < count; i += FASTCD_SIMD_LANES) {
        simd_pack(x_plane, 1, x + i * x_stride, x_stride, dimension);
        simd_pack(y_plane, 1, y + i * y_stride, y_stride, dimension);
        kernel(out_plane, x_plane, y_plane, dimension, scratch);
        simd_unpack(out + i * out_stride, out_stride, out_plane, 1, dimension);
    }
}

// A generated straight-line product of FASTCD_SIMD_LANES elements in planes
typedef void FastCDSimdLeaf(FastCDVec* restrict out, const FastCDVec* x,
        const FastCDVec* y);

/*
 * A batch whose product is one leaf, of dimension 16 through
 * FASTCD_SIMD_LEAF_MAX, keeps its three planes in an array of its own frame,
 * at most 6 KiB, and the function that calls simd_leaf_batch is marked
 * FASTCD_SIMD_FLATTEN, which compiles the leaf and the packing loops into
 * one body. The compiler then sees every access to the planes and can carry
 * the packed operands into the leaf, and its results out to the elements, in
 * registers. Planes in a workspace, which other pointers might reach, or a
 * leaf out of line would send every coordinate through memory on the way in
 * and on the way out, which measured slower at these dimensions.
 */
// Evaluate a batch through a generated leaf compiled into the loop
FASTCD_SIMD_INLINE void simd_leaf_batch(double* restrict out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension, FastCDSimdLeaf* leaf) {
    FastCDVec planes[3 * FASTCD_SIMD_LEAF_MAX];
    FastCDVec* x_plane = planes;
    FastCDVec* y_plane = planes + dimension;
    FastCDVec* out_plane = planes + 2 * dimension;

    for (size_t i = 0; i < count; i += FASTCD_SIMD_LANES) {
        simd_pack(x_plane, 1, x + i * x_stride, x_stride, dimension);
        simd_pack(y_plane, 1, y + i * y_stride, y_stride, dimension);
        leaf(out_plane, x_plane, y_plane);
        simd_unpack(out + i * out_stride, out_stride, out_plane, 1, dimension);
    }
}

/* ---------- Instantiations at the lane types ---------- */

#ifndef FASTCD_DIRECT_LEAF
#define FASTCD_DIRECT_LEAF 16
#endif

/* The levels of a single quasilinear product that double the lanes run calls
 * on fewer than FASTCD_SIMD_LANES lanes, which need the octonion leaf and the
 * balanced sums at the narrower lane types. */
#if FASTCD_HAVE_SIMD_QL && FASTCD_SIMD_LANES >= 4
#define FASTCD_REAL FastCDLanes2
#define FASTCD_ZERO ((FastCDLanes2){0.0, 0.0})
#define FASTCD_NAME(name) fastcd_lanes2_##name
#include "generated/quasilinear_kernels.h"
#include "balanced_sum.h"
#undef FASTCD_NAME
#undef FASTCD_ZERO
#undef FASTCD_REAL
#endif

#if FASTCD_HAVE_SIMD_QL && FASTCD_SIMD_LANES == 8
#define FASTCD_REAL FastCDLanes4
#define FASTCD_ZERO ((FastCDLanes4){0.0, 0.0, 0.0, 0.0})
#define FASTCD_NAME(name) fastcd_lanes4_##name
#include "generated/quasilinear_kernels.h"
#include "balanced_sum.h"
#undef FASTCD_NAME
#undef FASTCD_ZERO
#undef FASTCD_REAL
#endif

#define FASTCD_REAL FastCDVec
#if FASTCD_SIMD_LANES == 2
#define FASTCD_ZERO ((FastCDVec){0.0, 0.0})
#elif FASTCD_SIMD_LANES == 4
#define FASTCD_ZERO ((FastCDVec){0.0, 0.0, 0.0, 0.0})
#else
#define FASTCD_ZERO ((FastCDVec){0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0})
#endif
#define FASTCD_NAME(name) FASTCD_VEC(name)
#define FASTCD_QL_ADJACENT_LEAF
#include "generated/quasilinear_kernels.h"
#undef FASTCD_QL_ADJACENT_LEAF
#include "balanced_sum.h"
#include "generated/direct_kernels.h"
#include "direct_impl.h"
#define FASTCD_CC_BYTE_TABLES_ONLY
#include "generated/cariow_cariowa_kernels.h"
#include "cariow_cariowa_impl.h"
#undef FASTCD_NAME
#undef FASTCD_ZERO
#undef FASTCD_REAL

/* ---------- Kernels and their table ---------- */

#if FASTCD_HAVE_SIMD_QL
#include "quasilinear_simd.h"
#include "complex_simd.h"
#endif
#include "direct_simd.h"
#include "cariow_cariowa_simd.h"

#if FASTCD_SIMD_LANES == 8
#define FASTCD_SIMD_NAME "avx512"
#elif FASTCD_SIMD_LANES == 4
#define FASTCD_SIMD_NAME "avx2"
#elif defined(__aarch64__)
#define FASTCD_SIMD_NAME "neon"
#else
#define FASTCD_SIMD_NAME "sse2"
#endif

const FastCDSimdKernels FASTCD_SIMD_PASTE(fastcd_simd_kernels_, FASTCD_SIMD_LANES) = {
    FASTCD_SIMD_LANES,
    FASTCD_SIMD_NAME,
    {
#if FASTCD_HAVE_SIMD_QL
        [FASTCD_SIMD_QL_MUL] = ql_simd_mul,
        [FASTCD_SIMD_QL_CROSS] = ql_simd_cross,
        [FASTCD_SIMD_C128_MUL] = c128_simd_mul,
#else
        [FASTCD_SIMD_QL_MUL] = NULL,
#endif
    },
    {
#if FASTCD_HAVE_SIMD_QL
        [FASTCD_SIMD_QL_BATCH] = ql_simd_batch,
        [FASTCD_SIMD_C128_BATCH] = c128_simd_batch,
#endif
        [FASTCD_SIMD_DIRECT_BATCH] = direct_simd_batch,
        [FASTCD_SIMD_CC_BATCH] = cc_simd_batch,
    },
};

#else

// ISO C forbids an empty translation unit, which a scalar build would give
typedef int fastcd_simd_unused;

#endif
