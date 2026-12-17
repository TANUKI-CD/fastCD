#ifndef FASTCD_H
#define FASTCD_H

#include <stdbool.h>
#include <stddef.h>

/*
 * The real-coefficient interface of fastCD, which multiplies and otherwise
 * operates on elements of the standard real Cayley-Dickson tower
 *
 *     A_0 = R,     A_n = A_(n-1) x A_(n-1)   (ordered pairs),
 *     (a, b)(c, d) = (ac - conjugate(d) b,  d a + b conjugate(c)).
 *
 * An element of A_n is an array of N = 2^n doubles, its standard coordinates,
 * with the scalar coordinate at index zero. The functions take N as
 * `dimension`, which must be a nonzero power of two.
 */

/*
 * When fastCD is built as a shared library, its CMake target defines
 * FASTCD_SHARED for itself and for every target that links it, and
 * FASTCD_BUILDING_LIBRARY only while compiling the library. Users of the
 * static library need no import or export annotation.
 */
#if defined(FASTCD_SHARED)
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(FASTCD_BUILDING_LIBRARY)
#      define FASTCD_API __declspec(dllexport)
#    else
#      define FASTCD_API __declspec(dllimport)
#    endif
#  elif defined(__GNUC__) || defined(__clang__)
#    define FASTCD_API __attribute__((visibility("default")))
#  else
#    define FASTCD_API
#  endif
#else
#  define FASTCD_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Every function below follows one calling contract unless its declaration
 * says otherwise. All storage belongs to the caller: no function allocates
 * memory or keeps a pointer after it returns. Lengths and strides count
 * doubles, not bytes, and every array must be as long as the dimension,
 * count, and strides of the call require, which cannot be checked. A
 * function that needs temporary storage takes a workspace at least as long as
 * the length L that its query reports, and uses only the first L doubles, the
 * required prefix. When L is zero the workspace may be NULL; otherwise a NULL
 * descriptor or data pointer returns FASTCD_NULL_POINTER, and a shorter
 * workspace returns FASTCD_INSUFFICIENT_WORKSPACE. The FastCDWorkspaceF64
 * object itself must not overlap any array, which is not checked.
 *
 * Outputs and the required prefix must be disjoint from every other array,
 * except for the exact aliases out == x or out == y that a declaration
 * permits. Two read-only operands must be the same complete element or
 * disjoint, while the inputs of a batch may share storage when every pair of
 * same-index elements is identical or disjoint. Violations are rejected with
 * FASTCD_OVERLAPPING_BUFFERS, and a call that returns an error leaves every
 * output unchanged. Concurrent calls may share inputs but need their own
 * outputs and workspaces.
 */

/* ---------- Definitions of enums and structs ---------- */

typedef enum {
    FASTCD_SUCCESS = 0,
    FASTCD_INVALID_DIMENSION,
    FASTCD_INVALID_LEVEL,
    FASTCD_INVALID_BASIS_INDEX,
    FASTCD_INSUFFICIENT_WORKSPACE,
    FASTCD_ZERO_NORM,
    FASTCD_OVERLAPPING_BUFFERS,
    FASTCD_INVALID_STRIDE,
    FASTCD_SIZE_OVERFLOW,
    FASTCD_NULL_POINTER,
    FASTCD_UNSUPPORTED_ALGORITHM,
    FASTCD_INVALID_COUNT
} FastCDStatus;

/*
 * Multiplication algorithms. DIRECT evaluates the doubling formula
 * recursively, with N^2 real multiplications. CARIOW_CARIOWA computes the XOR
 * convolution of the coordinates with Walsh-Hadamard transforms and corrects
 * its signs with sparse sums, using N(N-1)/2 + 2 multiplications, through
 * dimension 1024 (FASTCD_CARIOW_CARIOWA_MAX_DIMENSION below); above dimension
 * 64 it runs a slower table-driven kernel and is not recommended. QUASILINEAR
 * uses O(N log N) real arithmetic at every dimension. AUTO chooses by
 * dimension and kind of call, and fastcd_default_algorithm,
 * fastcd_default_batch_algorithm, and fastcd_default_sum_algorithm report its
 * choice for single products, batches, and fused sums.
 *
 * These three are the algorithms of the library, each defined at every level
 * of the Cayley-Dickson tower. A further value of the type selects a
 * specialized kernel, a fixed circuit for one algebra: OCTONION_RANK44
 * multiplies octonions, over R or C, with 44 multiplications and 60
 * additions where DIRECT uses 64 and 56, and its results can differ from
 * those of DIRECT in the last bits. It is supported at dimension 8 only, and
 * AUTO does not select it.
 */
typedef enum {
    FASTCD_ALGORITHM_AUTO = 0,
    FASTCD_ALGORITHM_DIRECT,
    FASTCD_ALGORITHM_CARIOW_CARIOWA,
    FASTCD_ALGORITHM_QUASILINEAR,
    FASTCD_ALGORITHM_OCTONION_RANK44
} FastCDAlgorithm;

#define FASTCD_CARIOW_CARIOWA_MAX_DIMENSION ((size_t)1024)

typedef struct FastCDWorkspaceF64 {
    double* data;
    size_t length; // number of available doubles
} FastCDWorkspaceF64;

/*
 * Optional affine maps of the operands of fastcd_mul_sum_f64 and
 * fastcd_mul_sum_with_algorithm_f64. Coordinate i of every element of x is
 * read as (value - x_shift[i]) * x_scale[i], and likewise for y. Each member is
 * NULL or an array of `dimension` doubles, a NULL member skips its subtraction
 * or multiplication, and a NULL map reads both operands unchanged.
 */
typedef struct FastCDSumMapF64 {
    const double* x_shift;
    const double* x_scale;
    const double* y_shift;
    const double* y_scale;
} FastCDSumMapF64;

typedef struct FastCDBasisProduct {
    size_t index;
    int sign; // either +1 or -1
} FastCDBasisProduct;

/* ---------- Library information and errors ---------- */

// Return the semantic version of the linked fastCD library
FASTCD_API const char* fastcd_version_string(void);

// Return a static description of a FastCDStatus value
FASTCD_API const char* fastcd_status_string(FastCDStatus status);

// Return the static lowercase name of a FastCDAlgorithm value
FASTCD_API const char* fastcd_algorithm_string(FastCDAlgorithm algorithm);

/*
 * GCC and Clang builds for targets with SSE2 or AArch64 SIMD have SIMD
 * kernels of real and complex multiplication, which carry several
 * independent computations in the lanes of each instruction: 2 with SSE2 or
 * AArch64 SIMD and, in x86 builds with FASTCD_ENABLE_MUL_SIMD on (the
 * default), 4 with AVX2 and 8 with AVX-512. Every lane count returns the
 * result of the scalar code, so the two functions below describe the speed
 * of a product and never its value. They report the lane count and the
 * instruction set of the widest kernels that the processor runs, the name
 * being one of "sse2", "neon", "avx2", and "avx512", or 1 and "scalar" when
 * the build has no SIMD kernels. The fused sums and the finite-field kernels
 * select their instruction sets separately.
 */
// Return the lane count of the widest kernels that this processor runs
FASTCD_API int fastcd_simd_lanes(void);

// Return the static lowercase name of their instruction set
FASTCD_API const char* fastcd_simd_name(void);

/*
 * The fused sums have kernels of their own, of which the library runs the
 * best that the processor supports: "avx512", "avx2", which also needs the
 * fused multiply-add instructions of the processor, or "portable", which is
 * the only kernel of a build for another target or without
 * FASTCD_ENABLE_SUM_SIMD.
 */
// Return the static lowercase name of the kernel that the fused sums run
FASTCD_API const char* fastcd_sum_simd_name(void);

/* ---------- Dimension utilities ---------- */

// Check whether dimension is a nonzero power of two
FASTCD_API bool fastcd_valid_dimension(size_t dimension);

// Compute dimension = 2^level with overflow checking
FASTCD_API FastCDStatus fastcd_dimension(size_t level, size_t* dimension);

// Compute the unique level satisfying dimension = 2^level
FASTCD_API FastCDStatus fastcd_level(size_t dimension, size_t* level);

/* ---------- Algorithm selection ---------- */

// Write the algorithm that FASTCD_ALGORITHM_AUTO selects for one product
FASTCD_API FastCDStatus fastcd_default_algorithm(size_t dimension,
        FastCDAlgorithm* algorithm);

/* fastcd_mul_batch_f64 uses this choice for two or more products and the
 * single-product choice for one. The two can differ only in builds with SIMD
 * kernels, and only below dimension 32. */
// Write the algorithm that FASTCD_ALGORITHM_AUTO selects for a batch
FASTCD_API FastCDStatus fastcd_default_batch_algorithm(size_t dimension,
        FastCDAlgorithm* algorithm);

/* With AUTO, the fused sums run the direct algorithm through dimension 8 and
 * the quasilinear algorithm above, and so does fastcd_covariance_f64. */
// Write the algorithm that FASTCD_ALGORITHM_AUTO selects for a fused sum
FASTCD_API FastCDStatus fastcd_default_sum_algorithm(size_t dimension,
        FastCDAlgorithm* algorithm);

// Check whether an algorithm can multiply elements of this dimension
FASTCD_API bool fastcd_algorithm_supports_dimension(FastCDAlgorithm algorithm,
        size_t dimension);

/* ---------- Workspace queries ---------- */

// Return the workspace length of AUTO products, single or batched
FASTCD_API FastCDStatus fastcd_mul_workspace_size(size_t dimension,
        size_t* length);

// Return the workspace length required by the explicit-algorithm products
FASTCD_API FastCDStatus fastcd_mul_algorithm_workspace_size(size_t dimension,
        FastCDAlgorithm algorithm, size_t* length);

/* One length serves every fused sum of a dimension, whether the elements are
 * strided or stored as coordinate planes and with either algorithm. It grows
 * like N log N and does not depend on count. */
// Return the workspace length required by the fastcd_mul_sum functions
FASTCD_API FastCDStatus fastcd_mul_sum_workspace_size(size_t dimension,
        size_t* length);

// Return the workspace length required by fastcd_covariance_f64
FASTCD_API FastCDStatus fastcd_covariance_workspace_size(size_t dimension,
        size_t* length);

// Return the workspace length required by fastcd_imag_cross_f64 and
// fastcd_commutator_f64
FASTCD_API FastCDStatus fastcd_imag_cross_workspace_size(size_t dimension,
        size_t* length);

// Return the workspace length required by fastcd_associator_f64
FASTCD_API FastCDStatus fastcd_associator_workspace_size(size_t dimension,
        size_t* length);

// Return the workspace length required by fastcd_lop_commutator_apply_f64
FASTCD_API FastCDStatus fastcd_lop_commutator_workspace_size(size_t dimension,
        size_t* length);

// Return the workspace length required by fastcd_rop_commutator_apply_f64
FASTCD_API FastCDStatus fastcd_rop_commutator_workspace_size(size_t dimension,
        size_t* length);

/* ---------- Element construction ---------- */

// Set out to the scalar element value * 1
FASTCD_API FastCDStatus fastcd_scalar_f64(double* out, size_t dimension,
        double value);

// Set out to the standard basis element e_index
FASTCD_API FastCDStatus fastcd_basis_f64(double* out, size_t dimension,
        size_t index);

/* ---------- Coordinate arithmetic ---------- */

// Set out = x + y; out may equal x or y exactly
FASTCD_API FastCDStatus fastcd_add_f64(double* out, const double* x,
        const double* y, size_t dimension);

// Set out = x - y; out may equal x or y exactly
FASTCD_API FastCDStatus fastcd_sub_f64(double* out, const double* x,
        const double* y, size_t dimension);

// Set out = -x; out may equal x exactly
FASTCD_API FastCDStatus fastcd_neg_f64(double* out, const double* x,
        size_t dimension);

// Set out = scalar * x; out may equal x exactly
FASTCD_API FastCDStatus fastcd_scale_f64(double* out, const double* x,
        double scalar, size_t dimension);

/* ---------- Structural operations ---------- */

// Set out to the standard Cayley-Dickson conjugate of x; out may equal x
FASTCD_API FastCDStatus fastcd_conjugate_f64(double* out, const double* x,
        size_t dimension);

// Set out to the imaginary part of x; out may equal x exactly
FASTCD_API FastCDStatus fastcd_imag_part_f64(double* out, const double* x,
        size_t dimension);

// Compute the Euclidean inner product using sequential double accumulation
FASTCD_API FastCDStatus fastcd_inner_f64(double* value, const double* x,
        const double* y, size_t dimension);

/*
 * The norm functions, normalize, and reciprocal accept NaN and infinite
 * coordinates: the norm is then NaN if any coordinate is NaN and infinite
 * otherwise, and normalize and reciprocal divide by the norm or its square in
 * one plain division. Only an x whose coordinates are all zero makes
 * normalize and reciprocal return FASTCD_ZERO_NORM.
 */
// Compute x conjugate(x) = sum_i x_i^2 with scaled accumulation
FASTCD_API FastCDStatus fastcd_norm_squared_f64(double* value,
        const double* x, size_t dimension);

// Compute the Euclidean norm of x using scaled accumulation
FASTCD_API FastCDStatus fastcd_norm_f64(double* value, const double* x,
        size_t dimension);

// Set out = x / norm(x); out may equal x exactly
FASTCD_API FastCDStatus fastcd_normalize_f64(double* out, const double* x,
        size_t dimension);

// Set out = conjugate(x) / norm_squared(x); out may equal x exactly
FASTCD_API FastCDStatus fastcd_reciprocal_f64(double* out, const double* x,
        size_t dimension);

/* ---------- Cayley-Dickson multiplication ---------- */

/*
 * In the products of this section other than fastcd_square_f64, a NaN
 * coordinate in either operand makes every output coordinate NaN, and an
 * infinite coordinate makes every output coordinate NaN or infinite, the
 * algorithm deciding which.
 */
// Set out = xy with the automatically selected algorithm
FASTCD_API FastCDStatus fastcd_mul_f64(double* out, const double* x,
        const double* y, size_t dimension,
        const FastCDWorkspaceF64* workspace);

// Set out = xy with an explicitly selected algorithm
FASTCD_API FastCDStatus fastcd_mul_with_algorithm_f64(double* out,
        const double* x, const double* y, size_t dimension,
        FastCDAlgorithm algorithm, const FastCDWorkspaceF64* workspace);

// Set out = x^2 using the linear-time quadratic identity; out may equal x
FASTCD_API FastCDStatus fastcd_square_f64(double* out, const double* x,
        size_t dimension);

/*
 * Element p of x starts at x + p * x_stride, and likewise for y and out; an
 * input stride of zero repeats one element for every product. For count of
 * two or more, out_stride and every nonzero input stride must be at least
 * dimension. A count of one ignores the strides, and a count of zero
 * validates only dimension and algorithm, so every pointer may then be NULL.
 * Each array spans from the start of its first element to the end of its
 * last, gaps included, and the output's span must be disjoint from both input
 * spans, while the inputs may share storage under the batch rule of the
 * calling contract, as when one input repeats an element of the other. The
 * workspace length does not depend on count.
 */
// Multiply count pairs of contiguous elements
FASTCD_API FastCDStatus fastcd_mul_batch_f64(double* out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, const FastCDWorkspaceF64* workspace);

// Multiply a batch with an explicitly selected algorithm
FASTCD_API FastCDStatus fastcd_mul_batch_with_algorithm_f64(double* out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension,
        FastCDAlgorithm algorithm, const FastCDWorkspaceF64* workspace);

/* ---------- Fused sums of products ---------- */

/*
 * A fused sum is out = x_0 y_0 + ... + x_(count-1) y_(count-1), computed
 * without forming the products: every multiplication of the algorithm is
 * accumulated over the elements, and the algorithm's output additions are
 * applied once to the accumulated values. It therefore rounds differently
 * from a batch of products followed by a sum. The quasilinear and direct
 * algorithms are available, and Cariow-Cariowa returns
 * FASTCD_UNSUPPORTED_ALGORITHM.
 *
 * Unlike the inputs of a product, the inputs of a fused sum may overlap each
 * other in any way. A sum of zero elements is the zero element and reads no
 * input or workspace, so those pointers may then be NULL. If a coordinate
 * read is NaN or infinite, which output coordinates are non-finite is
 * unspecified.
 */
// Sum count products of elements strided as in fastcd_mul_batch_f64
FASTCD_API FastCDStatus fastcd_mul_sum_f64(double* out, const double* x,
        size_t x_stride, const double* y, size_t y_stride, size_t count,
        size_t dimension, const FastCDSumMapF64* map,
        const FastCDWorkspaceF64* workspace);

// Sum the products of elements with an explicitly selected algorithm
FASTCD_API FastCDStatus fastcd_mul_sum_with_algorithm_f64(double* out,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, const FastCDSumMapF64* map,
        FastCDAlgorithm algorithm, const FastCDWorkspaceF64* workspace);

/*
 * Plane layout: coordinate i of element p is x[i * pitch + p], so each
 * coordinate of the elements is one contiguous row. pitch is measured in
 * doubles and must be at least count. The kernels work in this layout, and
 * strided elements are copied into it as they are read.
 */
// Sum the products of count pairs of elements stored as coordinate planes
FASTCD_API FastCDStatus fastcd_mul_sum_planes_f64(double* out, const double* x,
        const double* y, size_t pitch, size_t count, size_t dimension,
        const FastCDWorkspaceF64* workspace);

// Sum the products of planes with an explicitly selected algorithm
FASTCD_API FastCDStatus fastcd_mul_sum_planes_with_algorithm_f64(double* out,
        const double* x, const double* y, size_t pitch, size_t count,
        size_t dimension, FastCDAlgorithm algorithm,
        const FastCDWorkspaceF64* workspace);

/*
 * The covariance of two samples of count elements is the element
 *
 *     (1 / (count - ddof)) sum_p (x_p - mean(x)) conjugate(y_p - mean(y)),
 *
 * defined for count > ddof; any other count, including zero, returns
 * FASTCD_INVALID_COUNT. Its scalar coordinate is the sum of the real
 * covariances of the coordinates. The centering and the conjugate are applied
 * as the elements are read, so the sum is one fused sum, and as there, x and
 * y may overlap each other in any way. A sample of extreme magnitude is
 * scaled by a power of two while it is summed, to reduce intermediate
 * overflow and underflow.
 */
// Set out to the covariance of two strided samples of count elements
FASTCD_API FastCDStatus fastcd_covariance_f64(double* out, const double* x,
        size_t x_stride, const double* y, size_t y_stride, size_t count,
        size_t dimension, size_t ddof, const FastCDWorkspaceF64* workspace);

/* ---------- Noncommutative and nonassociative products ---------- */

/*
 * The alternating product of x and y is half their commutator xy - yx, which
 * depends only on the imaginary parts. The scalar coordinates of x and y are
 * therefore ignored, and the scalar coordinate of out is zero.
 */
// Set out = Im(x) cross Im(y), the alternating product
FASTCD_API FastCDStatus fastcd_imag_cross_f64(double* out, const double* x,
        const double* y, size_t dimension,
        const FastCDWorkspaceF64* workspace);

// Set out = xy - yx using one alternating product
FASTCD_API FastCDStatus fastcd_commutator_f64(double* out, const double* x,
        const double* y, size_t dimension,
        const FastCDWorkspaceF64* workspace);

// Set out = xy + yx using the linear-time scalar-imaginary formula
FASTCD_API FastCDStatus fastcd_anticommutator_f64(double* out,
        const double* x, const double* y, size_t dimension);

// Set out = (xy)z - x(yz)
FASTCD_API FastCDStatus fastcd_associator_f64(double* out, const double* x,
        const double* y, const double* z, size_t dimension,
        const FastCDWorkspaceF64* workspace);

/* ---------- Indexed basis operations ---------- */

// Compute e_left_index * e_right_index = sign * e_index
FASTCD_API FastCDStatus fastcd_basis_product(FastCDBasisProduct* product,
        size_t dimension, size_t left_index, size_t right_index);

// Set out = e_basis_index * x using a signed permutation of coordinates
FASTCD_API FastCDStatus fastcd_basis_lmul_f64(double* out, size_t basis_index,
        const double* x, size_t dimension);

// Set out = x * e_basis_index using a signed permutation of coordinates
FASTCD_API FastCDStatus fastcd_basis_rmul_f64(double* out, const double* x,
        size_t basis_index, size_t dimension);

/* ---------- Matrix-free operator commutators ---------- */

// Set out = [L_a,L_b](x) = a(bx) - b(ax)
FASTCD_API FastCDStatus fastcd_lop_commutator_apply_f64(double* out,
        const double* a, const double* b, const double* x,
        size_t dimension, const FastCDWorkspaceF64* workspace);

// Set out = [R_a,R_b](x) = (xb)a - (xa)b
FASTCD_API FastCDStatus fastcd_rop_commutator_apply_f64(double* out,
        const double* a, const double* b, const double* x,
        size_t dimension, const FastCDWorkspaceF64* workspace);

#ifdef __cplusplus
}
#endif

#endif
