#ifndef FASTCD_PAIR_H
#define FASTCD_PAIR_H

#include <stddef.h>

/* FastCDPair holds two doubles, one per SIMD lane, so that one instruction
 * advances two independent computations: two products of a batch, or the two
 * top-level recursive calls of a single quasilinear product. It exists with
 * GCC or Clang on targets with SSE2 or AArch64 SIMD unless
 * FASTCD_DISABLE_SIMD is defined; elsewhere FASTCD_HAVE_PAIR is 0. Operands
 * are copied into pair storage first, so caller data needs no extra
 * alignment. */
#if !defined(FASTCD_DISABLE_SIMD) && (defined(__GNUC__) || defined(__clang__)) \
        && (defined(__SSE2__) || defined(__aarch64__))
#define FASTCD_HAVE_PAIR 1
typedef double FastCDPair __attribute__((vector_size(16)));

typedef void (*FastCDPairKernel)(FastCDPair* restrict, const FastCDPair*,
        const FastCDPair*, size_t, FastCDPair* restrict);

/* Largest dimension at which batches run the paired kernels. It bounds the
 * packing storage of fastcd_pair_batch, 5 * FASTCD_PAIR_MAX_DIMENSION pairs or
 * 40 KiB, which a fixed array can hold on small thread stacks without
 * variable-length arrays. Batches of larger dimension compute one product at
 * a time with the caller's workspace. */
#define FASTCD_PAIR_MAX_DIMENSION ((size_t)512)

/* Forced inline: with its fixed 40 KiB array, the compiler would otherwise
 * outline this helper and call the kernel through a function pointer for
 * every pair. */
// Pack and evaluate the even prefix of a validated batch at a bounded dimension
static inline __attribute__((always_inline)) size_t fastcd_pair_batch(
        double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, FastCDPairKernel kernel) {
    FastCDPair storage[5 * FASTCD_PAIR_MAX_DIMENSION];
    FastCDPair* a = storage;
    FastCDPair* b = storage + dimension;
    FastCDPair* c = storage + 2 * dimension;
    FastCDPair* scratch = storage + 3 * dimension;
    size_t paired = count & ~(size_t)1;

    for (size_t i = 0; i < paired; i += 2) {
        for (size_t k = 0; k < dimension; k++) {
            a[k] = (FastCDPair){x[i * x_stride + k],
                x[(i + 1) * x_stride + k]};
            b[k] = (FastCDPair){y[i * y_stride + k],
                y[(i + 1) * y_stride + k]};
        }
        kernel(c, a, b, dimension, scratch);
        for (size_t k = 0; k < dimension; k++) {
            out[i * out_stride + k] = c[k][0];
            out[(i + 1) * out_stride + k] = c[k][1];
        }
    }
    return paired;
}
#else
#define FASTCD_HAVE_PAIR 0
/* Without FastCDPair, every batch computes one product at a time. */
#define FASTCD_PAIR_MAX_DIMENSION ((size_t)0)
#endif

#endif
