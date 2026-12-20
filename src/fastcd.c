/*
 * The real-coefficient interface declared in fastcd.h. Each public function
 * checks its arguments against the calling contract of fastcd.h before
 * writing anything, resolves FASTCD_ALGORITHM_AUTO from the tables below, and
 * calls the unchecked kernels of fastcd_internal.h; operations without a
 * kernel of their own, such as the norms, the square, and the basis
 * permutations, are computed here.
 */

#include <limits.h>
#include <math.h>
#include <stdint.h>

#include "fastcd/fastcd.h"
#include "fastcd_internal.h"
#include "fused_sum.h"
#include "simd.h"

#define FASTCD_VERSION "1.6.0"

/* ---------- Definitions of private structs ---------- */

typedef struct FastCDScaledSumSquares {
    double scale;
    double sum_squares;
    bool has_infinity;
    bool has_nan;
} FastCDScaledSumSquares;

/* ---------- Checked size and memory helpers ---------- */

// Multiply two size_t values when the product is representable
static bool checked_size_mul(size_t x, size_t y, size_t* product) {
    if (product == NULL || (x != 0 && y > SIZE_MAX / x)) return false;
    *product = x * y;
    return true;
}

// Add two size_t values when the sum is representable
static bool checked_size_add(size_t x, size_t y, size_t* sum) {
    if (sum == NULL || x > SIZE_MAX - y) return false;
    *sum = x + y;
    return true;
}

// Return the byte extent of an array of doubles
static FastCDStatus double_array_bytes(size_t length, size_t* bytes) {
    if (bytes == NULL) return FASTCD_NULL_POINTER;
    if (!checked_size_mul(length, sizeof(double), bytes)) {
        return FASTCD_SIZE_OVERFLOW;
    }
    return FASTCD_SUCCESS;
}

// Return whether two nonempty byte ranges overlap
static bool ranges_overlap(const void* x, size_t x_bytes, const void* y,
        size_t y_bytes) {
    uintptr_t x_address;
    uintptr_t y_address;

    if (x == NULL || y == NULL || x_bytes == 0 || y_bytes == 0) return false;
    x_address = (uintptr_t)x;
    y_address = (uintptr_t)y;
    /* The difference that would be negative wraps to a value above every
     * length, so each range is tested against the start of the other
     * without a branch on their order. */
    return (y_address - x_address < x_bytes)
        | (x_address - y_address < y_bytes);
}

/* The three ranges of a product have one length, so each test below is a
 * single comparison: two ranges of bytes bytes overlap when their starts
 * differ by less than bytes in either direction, which is when the
 * difference plus bytes - 1 is below 2 * bytes - 1 in unsigned arithmetic.
 * The tests are combined without branches. */
// Return whether the element ranges of a product break the calling contract
static bool mul_ranges_conflict(const void* out, const void* x, const void* y,
        size_t bytes) {
    uintptr_t out_address = (uintptr_t)out;
    uintptr_t x_address = (uintptr_t)x;
    uintptr_t y_address = (uintptr_t)y;
    size_t reach = bytes - 1;
    size_t bound = 2 * bytes - 1;

    // Two ranges longer than half the address space always overlap
    if (bytes > SIZE_MAX / 2) return true;
    // The output may touch neither input, and the inputs may only coincide
    return (out_address - x_address + reach < bound)
        | (out_address - y_address + reach < bound)
        | ((x_address - y_address + reach < bound) & (x_address != y_address));
}

// Check that the output overlaps no input, optionally permitting an exact alias
static bool invalid_output_overlap(const void* out, size_t out_bytes,
        const void* input, size_t input_bytes, bool allow_exact) {
    if (out == input) return !allow_exact;
    return ranges_overlap(out, out_bytes, input, input_bytes);
}

// Return whether two inputs overlap without being the same complete range
static bool partial_input_overlap(const void* x, size_t x_bytes,
        const void* y, size_t y_bytes) {
    if (x == y && x_bytes == y_bytes) return false;
    return ranges_overlap(x, x_bytes, y, y_bytes);
}

// Validate one element dimension and return its byte extent
static FastCDStatus validate_element_extent(size_t dimension, size_t* bytes) {
    if (!fastcd_valid_dimension(dimension)) return FASTCD_INVALID_DIMENSION;
    return double_array_bytes(dimension, bytes);
}

// Validate a supplied workspace and all ranges with which it must be disjoint
static FastCDStatus validate_workspace(const FastCDWorkspaceF64* workspace,
        size_t required, const void* out, size_t out_bytes,
        const void* x, size_t x_bytes, const void* y, size_t y_bytes,
        const void* z, size_t z_bytes) {
    size_t workspace_bytes;
    FastCDStatus status;

    if (required == 0) return FASTCD_SUCCESS;
    if (workspace == NULL || workspace->data == NULL) {
        return FASTCD_NULL_POINTER;
    }
    if (workspace->length < required) return FASTCD_INSUFFICIENT_WORKSPACE;
    status = double_array_bytes(required, &workspace_bytes);
    if (status != FASTCD_SUCCESS) return status;
    if (ranges_overlap(workspace->data, workspace_bytes, out, out_bytes)
            || ranges_overlap(workspace->data, workspace_bytes, x, x_bytes)
            || ranges_overlap(workspace->data, workspace_bytes, y, y_bytes)
            || ranges_overlap(workspace->data, workspace_bytes, z, z_bytes)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    return FASTCD_SUCCESS;
}

/* ---------- Basis and numerical helpers ---------- */

// Compute the multiplication sign of two valid standard-basis indices
static int basis_sign_unchecked(size_t dimension, size_t left, size_t right) {
    int sign = 1;

    while (dimension > 1) {
        size_t half = dimension >> 1;

        if (left < half) {
            if (right >= half) {
                size_t temporary = left;
                left = right - half;
                right = temporary;
            }
        } else if (right < half) {
            left -= half;
            if (right != 0) sign = -sign;
        } else {
            size_t left_low = left - half;
            size_t right_low = right - half;

            if (right_low == 0) sign = -sign;
            left = right_low;
            right = left_low;
        }
        dimension = half;
    }
    return sign;
}

// Compute scaled sum-of-squares data without overflowing finite intermediates
static FastCDScaledSumSquares scaled_sum_squares(const double* x,
        size_t dimension) {
    FastCDScaledSumSquares result = {0.0, 1.0, false, false};

    for (size_t i = 0; i < dimension; i++) {
        double absolute = fabs(x[i]);

        if (isnan(absolute)) {
            result.has_nan = true;
        } else if (isinf(absolute)) {
            result.has_infinity = true;
        } else if (absolute != 0.0) {
            if (result.scale < absolute) {
                double ratio = result.scale / absolute;
                result.sum_squares = 1.0 + result.sum_squares * ratio * ratio;
                result.scale = absolute;
            } else {
                double ratio = absolute / result.scale;
                result.sum_squares += ratio * ratio;
            }
        }
    }
    return result;
}

// Convert scaled sum-of-squares data to a Euclidean norm
static double norm_from_scaled(FastCDScaledSumSquares scaled) {
    if (scaled.has_nan) return NAN;
    if (scaled.has_infinity) return INFINITY;
    if (scaled.scale == 0.0) return 0.0;
    return scaled.scale * sqrt(scaled.sum_squares);
}

// Convert scaled sum-of-squares data to a squared Euclidean norm
static double norm_squared_from_scaled(FastCDScaledSumSquares scaled) {
    if (scaled.has_nan) return NAN;
    if (scaled.has_infinity) return INFINITY;
    if (scaled.scale == 0.0) return 0.0;
    if (scaled.scale >= 1.0) {
        return (scaled.scale * scaled.scale) * scaled.sum_squares;
    }
    return scaled.scale * (scaled.scale * scaled.sum_squares);
}

// Compute 2xy while avoiding a needlessly overflowing or underflowing double
static double twice_product(double x, double y) {
    if (fabs(x) <= fabs(y)) return (x + x) * y;
    return x * (y + y);
}

// Recompute the scalar part of x^2 after finite squared terms overflow
static double scaled_square_scalar(const double* x, size_t dimension) {
    double scale = 0.0;
    double normalized;

    for (size_t i = 0; i < dimension; i++) {
        double absolute = fabs(x[i]);
        if (scale < absolute) scale = absolute;
    }
    if (scale == 0.0) return 0.0;

    normalized = (x[0] / scale) * (x[0] / scale);
    for (size_t i = 1; i < dimension; i++) {
        double coordinate = x[i] / scale;
        normalized -= coordinate * coordinate;
    }
    return (normalized * scale) * scale;
}

/* ---------- Algorithm selection ---------- */

// Return whether a value names one of the public algorithms
static bool valid_algorithm(FastCDAlgorithm algorithm) {
    return algorithm == FASTCD_ALGORITHM_AUTO
        || algorithm == FASTCD_ALGORITHM_DIRECT
        || algorithm == FASTCD_ALGORITHM_CARIOW_CARIOWA
        || algorithm == FASTCD_ALGORITHM_QUASILINEAR
        || algorithm == FASTCD_ALGORITHM_OCTONION_RANK44;
}

/*
 * Algorithms selected by FASTCD_ALGORITHM_AUTO for dimension 2^level, the last
 * entry of each table applying to every larger dimension. A second table
 * serves batches of two or more products, which share the cost of one call,
 * and builds with SIMD kernels have their own forms of it, because the
 * kernels change the ranking of the algorithms below dimension 32. The
 * ranking below dimension 32 also depends on the target, so the tables have
 * three forms: one for Apple silicon, one for other AArch64 targets, which
 * share the single-product table of x86, and one for x86. No table depends
 * on the lane count that a processor selects, so a call runs the same
 * algorithm, and returns the same result, on every processor that runs one
 * build. The tables come from benchmarks/benchmark.py, in single and batch
 * modes, and are what to edit when a new run reorders the algorithms.
 */
#if defined(__aarch64__) && defined(__APPLE__)
#define FASTCD_AUTO_APPLE 1
#else
#define FASTCD_AUTO_APPLE 0
#endif

#if FASTCD_AUTO_APPLE
static const FastCDAlgorithm auto_single_by_level[] = {
    FASTCD_ALGORITHM_QUASILINEAR,   /* 1 */
    FASTCD_ALGORITHM_CARIOW_CARIOWA,/* 2 */
    FASTCD_ALGORITHM_QUASILINEAR,   /* 4 */
    FASTCD_ALGORITHM_QUASILINEAR,   /* 8 */
    FASTCD_ALGORITHM_QUASILINEAR,   /* 16 */
    FASTCD_ALGORITHM_QUASILINEAR    /* 32 and above */
};
#else
static const FastCDAlgorithm auto_single_by_level[] = {
    FASTCD_ALGORITHM_QUASILINEAR,   /* 1 */
    FASTCD_ALGORITHM_DIRECT,        /* 2 */
    FASTCD_ALGORITHM_DIRECT,        /* 4 */
    FASTCD_ALGORITHM_DIRECT,        /* 8 */
    FASTCD_ALGORITHM_DIRECT,        /* 16 */
    FASTCD_ALGORITHM_QUASILINEAR    /* 32 and above */
};
#endif

#if FASTCD_HAVE_SIMD && FASTCD_AUTO_APPLE
static const FastCDAlgorithm auto_batch_by_level[] = {
    FASTCD_ALGORITHM_QUASILINEAR,   /* 1 */
    FASTCD_ALGORITHM_DIRECT,        /* 2 */
    FASTCD_ALGORITHM_DIRECT,        /* 4 */
    FASTCD_ALGORITHM_DIRECT,        /* 8 */
    FASTCD_ALGORITHM_QUASILINEAR,   /* 16 */
    FASTCD_ALGORITHM_QUASILINEAR    /* 32 and above */
};
#elif FASTCD_HAVE_SIMD && defined(__aarch64__)
static const FastCDAlgorithm auto_batch_by_level[] = {
    FASTCD_ALGORITHM_QUASILINEAR,   /* 1 */
    FASTCD_ALGORITHM_DIRECT,        /* 2 */
    FASTCD_ALGORITHM_DIRECT,        /* 4 */
    FASTCD_ALGORITHM_DIRECT,        /* 8 */
    FASTCD_ALGORITHM_CARIOW_CARIOWA,/* 16 */
    FASTCD_ALGORITHM_QUASILINEAR    /* 32 and above */
};
#elif FASTCD_HAVE_SIMD
static const FastCDAlgorithm auto_batch_by_level[] = {
    FASTCD_ALGORITHM_QUASILINEAR,   /* 1 */
    FASTCD_ALGORITHM_QUASILINEAR,   /* 2 */
    FASTCD_ALGORITHM_QUASILINEAR,   /* 4 */
    FASTCD_ALGORITHM_DIRECT,        /* 8 */
    FASTCD_ALGORITHM_CARIOW_CARIOWA,/* 16 */
    FASTCD_ALGORITHM_QUASILINEAR    /* 32 and above */
};
#else
// Builds without SIMD kernels compute a batch one product at a time
static const FastCDAlgorithm auto_batch_by_level[] = {
    FASTCD_ALGORITHM_QUASILINEAR,   /* 1 */
    FASTCD_ALGORITHM_QUASILINEAR,   /* 2 */
    FASTCD_ALGORITHM_QUASILINEAR,   /* 4 */
    FASTCD_ALGORITHM_DIRECT,        /* 8 */
    FASTCD_ALGORITHM_DIRECT,        /* 16 */
    FASTCD_ALGORITHM_QUASILINEAR    /* 32 and above */
};
#endif

// Look up a per-level table for a valid dimension
static FastCDAlgorithm table_algorithm(const FastCDAlgorithm* table,
        size_t entries, size_t dimension) {
    size_t level = 0;

    while (dimension > 1 && level + 1 < entries) {
        dimension >>= 1;
        level++;
    }
    return table[level];
}

// Return the algorithm that AUTO selects for one product at a valid dimension
static FastCDAlgorithm default_algorithm_unchecked(size_t dimension) {
    return table_algorithm(auto_single_by_level,
            sizeof(auto_single_by_level) / sizeof(auto_single_by_level[0]),
            dimension);
}

// Return the algorithm that AUTO selects for a batch at a valid dimension
static FastCDAlgorithm default_batch_algorithm_unchecked(size_t dimension) {
    return table_algorithm(auto_batch_by_level,
            sizeof(auto_batch_by_level) / sizeof(auto_batch_by_level[0]),
            dimension);
}

// Return whether a resolved algorithm supports a valid dimension
static bool supports_unchecked(FastCDAlgorithm algorithm, size_t dimension) {
    if (algorithm == FASTCD_ALGORITHM_CARIOW_CARIOWA) {
        return fastcd_cc_supported(dimension);
    }
    if (algorithm == FASTCD_ALGORITHM_OCTONION_RANK44) return dimension == 8;
    return valid_algorithm(algorithm);
}

// Resolve AUTO and reject algorithms unavailable at this valid dimension
static FastCDStatus resolve_algorithm(size_t dimension,
        FastCDAlgorithm algorithm, bool batch, FastCDAlgorithm* effective) {
    if (!valid_algorithm(algorithm)) return FASTCD_UNSUPPORTED_ALGORITHM;
    if (algorithm == FASTCD_ALGORITHM_AUTO) {
        algorithm = batch ? default_batch_algorithm_unchecked(dimension)
            : default_algorithm_unchecked(dimension);
    }
    if (!supports_unchecked(algorithm, dimension)) {
        return FASTCD_UNSUPPORTED_ALGORITHM;
    }
    *effective = algorithm;
    return FASTCD_SUCCESS;
}

// Return the scratch length of a resolved algorithm at a valid dimension
static size_t algorithm_workspace_unchecked(size_t dimension,
        FastCDAlgorithm effective) {
    switch (effective) {
        case FASTCD_ALGORITHM_DIRECT:
            return fastcd_direct_workspace(dimension);
        case FASTCD_ALGORITHM_QUASILINEAR:
            return fastcd_quasilinear_workspace(dimension);
        case FASTCD_ALGORITHM_CARIOW_CARIOWA:
            return fastcd_cc_workspace(dimension);
        case FASTCD_ALGORITHM_OCTONION_RANK44:
        case FASTCD_ALGORITHM_AUTO:
        default:
            return 0;
    }
}

// Return the scratch length of the alternating product
static size_t cross_workspace_unchecked(size_t dimension) {
    return fastcd_quasilinear_workspace(dimension);
}

// Multiply one validated pair with a resolved algorithm
static void mul_unchecked(double* restrict out, const double* x,
        const double* y, size_t dimension, FastCDAlgorithm effective,
        double* restrict workspace) {
    switch (effective) {
        case FASTCD_ALGORITHM_DIRECT:
            fastcd_direct_mul(out, x, y, dimension, workspace);
            return;
        case FASTCD_ALGORITHM_QUASILINEAR:
            fastcd_quasilinear_mul(out, x, y, dimension, workspace);
            return;
        case FASTCD_ALGORITHM_OCTONION_RANK44:
            fastcd_octonion_mul(out, x, y);
            return;
        case FASTCD_ALGORITHM_CARIOW_CARIOWA:
        case FASTCD_ALGORITHM_AUTO:
        default:
            fastcd_cc_mul(out, x, y, dimension, workspace);
            return;
    }
}

// Multiply a validated batch with a resolved algorithm
static void mul_batch_unchecked(double* restrict out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, FastCDAlgorithm effective,
        double* restrict workspace) {
    switch (effective) {
        case FASTCD_ALGORITHM_DIRECT:
            fastcd_direct_mul_batch(out, out_stride, x, x_stride, y, y_stride,
                    count, dimension, workspace);
            return;
        case FASTCD_ALGORITHM_QUASILINEAR:
            fastcd_quasilinear_mul_batch(out, out_stride, x, x_stride, y,
                    y_stride, count, dimension, workspace);
            return;
        case FASTCD_ALGORITHM_OCTONION_RANK44:
            fastcd_octonion_mul_batch(out, out_stride, x, x_stride, y,
                    y_stride, count);
            return;
        case FASTCD_ALGORITHM_CARIOW_CARIOWA:
        case FASTCD_ALGORITHM_AUTO:
        default:
            fastcd_cc_mul_batch(out, out_stride, x, x_stride, y, y_stride,
                    count, dimension, workspace);
            return;
    }
}

// Evaluate the alternating product after validation
static void cross_unchecked(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace) {
    fastcd_quasilinear_cross(out, x, y, dimension, workspace);
}

/* ---------- Library information and errors ---------- */

// Return the linked fastCD semantic version string
const char* fastcd_version_string(void) {
    return FASTCD_VERSION;
}

// Return a stable message for one public status code
const char* fastcd_status_string(FastCDStatus status) {
    switch (status) {
        case FASTCD_SUCCESS:
            return "Success";
        case FASTCD_INVALID_DIMENSION:
            return "Invalid Cayley-Dickson dimension";
        case FASTCD_INVALID_LEVEL:
            return "Invalid Cayley-Dickson level";
        case FASTCD_INVALID_BASIS_INDEX:
            return "Invalid standard-basis index";
        case FASTCD_INSUFFICIENT_WORKSPACE:
            return "Insufficient multiplication workspace";
        case FASTCD_ZERO_NORM:
            return "Element has zero Euclidean norm";
        case FASTCD_OVERLAPPING_BUFFERS:
            return "Unsupported overlapping buffers";
        case FASTCD_INVALID_STRIDE:
            return "Invalid batch stride";
        case FASTCD_SIZE_OVERFLOW:
            return "Size calculation overflow";
        case FASTCD_NULL_POINTER:
            return "Required pointer is null";
        case FASTCD_UNSUPPORTED_ALGORITHM:
            return "Algorithm is unknown or unavailable at this dimension";
        case FASTCD_INVALID_COUNT:
            return "Invalid element count";
        default:
            return "Unknown fastCD status";
    }
}

// Return the static lowercase name of a FastCDAlgorithm value
const char* fastcd_algorithm_string(FastCDAlgorithm algorithm) {
    switch (algorithm) {
        case FASTCD_ALGORITHM_AUTO:
            return "auto";
        case FASTCD_ALGORITHM_DIRECT:
            return "direct";
        case FASTCD_ALGORITHM_CARIOW_CARIOWA:
            return "cariow_cariowa";
        case FASTCD_ALGORITHM_QUASILINEAR:
            return "quasilinear";
        case FASTCD_ALGORITHM_OCTONION_RANK44:
            return "octonion_rank44";
        default:
            return "unknown";
    }
}

/* ---------- Dimension utilities ---------- */

// Return whether a dimension is a nonzero power of two
bool fastcd_valid_dimension(size_t dimension) {
    return dimension != 0 && (dimension & (dimension - 1)) == 0;
}

// Compute dimension as two to a checked Cayley-Dickson level
FastCDStatus fastcd_dimension(size_t level, size_t* dimension) {
    if (dimension == NULL) return FASTCD_NULL_POINTER;
    if (level >= sizeof(size_t) * CHAR_BIT) return FASTCD_INVALID_LEVEL;
    *dimension = (size_t)1 << level;
    return FASTCD_SUCCESS;
}

// Recover the unique doubling level of a valid dimension
FastCDStatus fastcd_level(size_t dimension, size_t* level) {
    size_t result = 0;

    if (level == NULL) return FASTCD_NULL_POINTER;
    if (!fastcd_valid_dimension(dimension)) return FASTCD_INVALID_DIMENSION;
    while (dimension > 1) {
        dimension >>= 1;
        result++;
    }
    *level = result;
    return FASTCD_SUCCESS;
}

/* ---------- Algorithm selection ---------- */

// Write the algorithm that FASTCD_ALGORITHM_AUTO selects at this dimension
FastCDStatus fastcd_default_algorithm(size_t dimension,
        FastCDAlgorithm* algorithm) {
    if (algorithm == NULL) return FASTCD_NULL_POINTER;
    if (!fastcd_valid_dimension(dimension)) return FASTCD_INVALID_DIMENSION;
    *algorithm = default_algorithm_unchecked(dimension);
    return FASTCD_SUCCESS;
}

// Write the algorithm that FASTCD_ALGORITHM_AUTO selects for a batch
FastCDStatus fastcd_default_batch_algorithm(size_t dimension,
        FastCDAlgorithm* algorithm) {
    if (algorithm == NULL) return FASTCD_NULL_POINTER;
    if (!fastcd_valid_dimension(dimension)) return FASTCD_INVALID_DIMENSION;
    *algorithm = default_batch_algorithm_unchecked(dimension);
    return FASTCD_SUCCESS;
}

// Check whether an algorithm can multiply elements of this dimension
bool fastcd_algorithm_supports_dimension(FastCDAlgorithm algorithm,
        size_t dimension) {
    FastCDAlgorithm effective;

    if (!fastcd_valid_dimension(dimension)) return false;
    return resolve_algorithm(dimension, algorithm, false, &effective)
        == FASTCD_SUCCESS;
}

/* ---------- Workspace queries ---------- */

// Validate a dimension and algorithm, then compute the multiplication scratch
static FastCDStatus mul_workspace_compute(size_t dimension,
        FastCDAlgorithm algorithm, size_t* length, FastCDAlgorithm* effective) {
    size_t bytes;
    size_t result;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    status = resolve_algorithm(dimension, algorithm, false, effective);
    if (status != FASTCD_SUCCESS) return status;
    result = algorithm_workspace_unchecked(dimension, *effective);
    if (algorithm == FASTCD_ALGORITHM_AUTO) {
        // One query serves both single products and batches
        size_t batch_result = algorithm_workspace_unchecked(dimension,
                default_batch_algorithm_unchecked(dimension));

        if (batch_result > result) result = batch_result;
    }
    status = double_array_bytes(result, &bytes);
    if (status != FASTCD_SUCCESS) return status;
    *length = result;
    return FASTCD_SUCCESS;
}

/*
 * Every product validates its workspace against the answer of this query, so
 * a product of a small dimension would spend much of its time computing a
 * length, and under FASTCD_ALGORITHM_AUTO two lengths. The answer depends
 * only on the dimension and the requested algorithm, so GCC and Clang builds
 * keep each successful answer in one word of mul_query_cache: the length, the
 * resolved algorithm in bits 1 through 3, and bit 0 set, where 0 marks an
 * answer not yet computed. A length too large to sit above four bits is
 * computed on every call. Threads that compute the same answer store the same word,
 * and the atomic accesses keep their race defined. Other compilers compute
 * the answer on every call.
 */
#if defined(__GNUC__)
#define FASTCD_MUL_QUERY_CACHE 1
static size_t mul_query_cache[5][sizeof(size_t) * CHAR_BIT];
#else
#define FASTCD_MUL_QUERY_CACHE 0
#endif

// Resolve an algorithm and return the workspace length of its products
static FastCDStatus mul_workspace_query(size_t dimension,
        FastCDAlgorithm algorithm, size_t* length, FastCDAlgorithm* effective) {
    FastCDStatus status;
#if FASTCD_MUL_QUERY_CACHE
    size_t* entry = NULL;

    if (fastcd_valid_dimension(dimension) && valid_algorithm(algorithm)) {
        size_t word;

        entry = &mul_query_cache[algorithm][__builtin_ctzll(dimension)];
        word = __atomic_load_n(entry, __ATOMIC_RELAXED);
        if (word != 0) {
            *length = word >> 4;
            *effective = (FastCDAlgorithm)(word >> 1 & 7);
            return FASTCD_SUCCESS;
        }
    }
#endif
    status = mul_workspace_compute(dimension, algorithm, length, effective);
#if FASTCD_MUL_QUERY_CACHE
    if (status == FASTCD_SUCCESS && entry != NULL
            && *length <= SIZE_MAX >> 4) {
        __atomic_store_n(entry,
                *length << 4 | (size_t)*effective << 1 | 1,
                __ATOMIC_RELAXED);
    }
#endif
    return status;
}

// Return the workspace length required by the explicit-algorithm products
FastCDStatus fastcd_mul_algorithm_workspace_size(size_t dimension,
        FastCDAlgorithm algorithm, size_t* length) {
    FastCDAlgorithm effective;
    size_t result;
    FastCDStatus status;

    if (length == NULL) return FASTCD_NULL_POINTER;
    status = mul_workspace_query(dimension, algorithm, &result, &effective);
    if (status != FASTCD_SUCCESS) return status;
    *length = result;
    return FASTCD_SUCCESS;
}

// Return the real scratch length required by automatic multiplication
FastCDStatus fastcd_mul_workspace_size(size_t dimension, size_t* length) {
    return fastcd_mul_algorithm_workspace_size(dimension,
            FASTCD_ALGORITHM_AUTO, length);
}

/* The cutoff is the same for every fused-sum kernel. At dimension 16 the
 * direct sum is faster only with the AVX-512 kernel, level with the AVX2
 * kernel, and nearly twice as slow with the portable kernel, so the
 * quasilinear sum serves all three there (docs/benchmark.md). The plane tasks
 * of benchmarks/sums.py are the measurement to repeat before changing it. */
// Return the algorithm that AUTO selects for a fused sum at a valid dimension
static FastCDAlgorithm default_sum_algorithm_unchecked(size_t dimension) {
    return dimension <= 8 ? FASTCD_ALGORITHM_DIRECT
        : FASTCD_ALGORITHM_QUASILINEAR;
}

// Write the algorithm that FASTCD_ALGORITHM_AUTO selects for a fused sum
FastCDStatus fastcd_default_sum_algorithm(size_t dimension,
        FastCDAlgorithm* algorithm) {
    if (algorithm == NULL) return FASTCD_NULL_POINTER;
    if (!fastcd_valid_dimension(dimension)) return FASTCD_INVALID_DIMENSION;
    *algorithm = default_sum_algorithm_unchecked(dimension);
    return FASTCD_SUCCESS;
}

// Resolve the algorithm of a fused sum at a valid dimension
static FastCDStatus resolve_sum_algorithm(size_t dimension,
        FastCDAlgorithm algorithm, FastCDAlgorithm* effective) {
    if (algorithm == FASTCD_ALGORITHM_AUTO) {
        algorithm = default_sum_algorithm_unchecked(dimension);
    }
    if (algorithm != FASTCD_ALGORITHM_DIRECT
            && algorithm != FASTCD_ALGORITHM_QUASILINEAR) {
        return FASTCD_UNSUPPORTED_ALGORITHM;
    }
    *effective = algorithm;
    return FASTCD_SUCCESS;
}

// Validate a dimension and return the scratch length of a fused sum
static FastCDStatus sum_workspace_query(size_t dimension, size_t extra,
        size_t* length) {
    size_t bytes;
    size_t result;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    // The kernel scratch stays under 4096 N doubles, so it then fits size_t
    if (dimension > SIZE_MAX / 4096) return FASTCD_SIZE_OVERFLOW;
    if (!checked_size_add(fastcd_fused_sum_workspace(dimension), extra, &result)) {
        return FASTCD_SIZE_OVERFLOW;
    }
    status = double_array_bytes(result, &bytes);
    if (status != FASTCD_SUCCESS) return status;
    *length = result;
    return FASTCD_SUCCESS;
}

// Return the workspace length required by the fastcd_mul_sum functions
FastCDStatus fastcd_mul_sum_workspace_size(size_t dimension, size_t* length) {
    if (length == NULL) return FASTCD_NULL_POINTER;
    return sum_workspace_query(dimension, 0, length);
}

/* Beyond the fused-sum workspace, the covariance keeps the two parts of each
 * mean, the conjugate's signs, and each sample's scale factors in 7N doubles,
 * and the eight partial sums of the means in 8N. The partial sums are dead
 * before the sum begins, so their first 2N doubles may overlap the end of the
 * sum workspace, and the covariance adds 13N doubles in all. */
// Return the workspace length required by fastcd_covariance_f64
FastCDStatus fastcd_covariance_workspace_size(size_t dimension,
        size_t* length) {
    size_t extra;

    if (length == NULL) return FASTCD_NULL_POINTER;
    if (!checked_size_mul(dimension, 13, &extra)) return FASTCD_SIZE_OVERFLOW;
    return sum_workspace_query(dimension, extra, length);
}

// Return the scratch length shared by alternating product and commutator calls
FastCDStatus fastcd_imag_cross_workspace_size(size_t dimension,
        size_t* length) {
    size_t bytes;
    size_t result;
    FastCDStatus status;

    if (length == NULL) return FASTCD_NULL_POINTER;
    status = validate_element_extent(dimension, &bytes);
    if (status != FASTCD_SUCCESS) return status;
    result = cross_workspace_unchecked(dimension);
    status = double_array_bytes(result, &bytes);
    if (status != FASTCD_SUCCESS) return status;
    *length = result;
    return FASTCD_SUCCESS;
}

// Return the length of two elements plus the AUTO multiplication workspace
static FastCDStatus composite_workspace_size(size_t dimension,
        size_t* length) {
    size_t multiplication_length;
    size_t two_elements;
    size_t result;
    size_t bytes;
    FastCDStatus status;

    if (length == NULL) return FASTCD_NULL_POINTER;
    status = fastcd_mul_workspace_size(dimension, &multiplication_length);
    if (status != FASTCD_SUCCESS) return status;
    if (!checked_size_mul(dimension, 2, &two_elements)
            || !checked_size_add(two_elements, multiplication_length,
                &result)) {
        return FASTCD_SIZE_OVERFLOW;
    }
    status = double_array_bytes(result, &bytes);
    if (status != FASTCD_SUCCESS) return status;
    *length = result;
    return FASTCD_SUCCESS;
}

// Return the workspace required to evaluate one associator
FastCDStatus fastcd_associator_workspace_size(size_t dimension,
        size_t* length) {
    return composite_workspace_size(dimension, length);
}

// Return the workspace required by a left operator commutator
FastCDStatus fastcd_lop_commutator_workspace_size(size_t dimension,
        size_t* length) {
    return composite_workspace_size(dimension, length);
}

// Return the workspace required by a right operator commutator
FastCDStatus fastcd_rop_commutator_workspace_size(size_t dimension,
        size_t* length) {
    return composite_workspace_size(dimension, length);
}

/* ---------- Element construction ---------- */

// Embed one real scalar in coordinate zero
FastCDStatus fastcd_scalar_f64(double* out, size_t dimension, double value) {
    size_t bytes;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL) return FASTCD_NULL_POINTER;
    out[0] = value;
    for (size_t i = 1; i < dimension; i++) out[i] = 0.0;
    return FASTCD_SUCCESS;
}

// Zero every coefficient of out, then set coefficient index to one
FastCDStatus fastcd_basis_f64(double* out, size_t dimension, size_t index) {
    size_t bytes;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL) return FASTCD_NULL_POINTER;
    if (index >= dimension) return FASTCD_INVALID_BASIS_INDEX;
    for (size_t i = 0; i < dimension; i++) out[i] = 0.0;
    out[index] = 1.0;
    return FASTCD_SUCCESS;
}

/* ---------- Coordinate arithmetic ---------- */

// Validate one coordinatewise binary operation and its aliasing contract
static FastCDStatus validate_binary_coordinate_args(double* out,
        const double* x, const double* y, size_t dimension) {
    size_t bytes;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL || x == NULL || y == NULL) return FASTCD_NULL_POINTER;
    if (invalid_output_overlap(out, bytes, x, bytes, true)
            || invalid_output_overlap(out, bytes, y, bytes, true)
            || partial_input_overlap(x, bytes, y, bytes)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    return FASTCD_SUCCESS;
}

// Validate one coordinatewise unary operation and its aliasing contract
static FastCDStatus validate_unary_coordinate_args(double* out,
        const double* x, size_t dimension) {
    size_t bytes;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL || x == NULL) return FASTCD_NULL_POINTER;
    if (invalid_output_overlap(out, bytes, x, bytes, true)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    return FASTCD_SUCCESS;
}

// Add two coefficient arrays while allowing exact output aliasing
FastCDStatus fastcd_add_f64(double* out, const double* x, const double* y,
        size_t dimension) {
    FastCDStatus status = validate_binary_coordinate_args(out, x, y,
            dimension);

    if (status != FASTCD_SUCCESS) return status;
    for (size_t i = 0; i < dimension; i++) out[i] = x[i] + y[i];
    return FASTCD_SUCCESS;
}

// Subtract two coefficient arrays while allowing exact output aliasing
FastCDStatus fastcd_sub_f64(double* out, const double* x, const double* y,
        size_t dimension) {
    FastCDStatus status = validate_binary_coordinate_args(out, x, y,
            dimension);

    if (status != FASTCD_SUCCESS) return status;
    for (size_t i = 0; i < dimension; i++) out[i] = x[i] - y[i];
    return FASTCD_SUCCESS;
}

// Negate one coefficient array while allowing exact output aliasing
FastCDStatus fastcd_neg_f64(double* out, const double* x, size_t dimension) {
    FastCDStatus status = validate_unary_coordinate_args(out, x, dimension);

    if (status != FASTCD_SUCCESS) return status;
    for (size_t i = 0; i < dimension; i++) out[i] = -x[i];
    return FASTCD_SUCCESS;
}

// Scale every coefficient by one real value with checked output aliasing
FastCDStatus fastcd_scale_f64(double* out, const double* x, double scalar,
        size_t dimension) {
    FastCDStatus status = validate_unary_coordinate_args(out, x, dimension);

    if (status != FASTCD_SUCCESS) return status;
    for (size_t i = 0; i < dimension; i++) out[i] = scalar * x[i];
    return FASTCD_SUCCESS;
}

/* ---------- Structural operations ---------- */

// Conjugate one element while allowing exact output aliasing
FastCDStatus fastcd_conjugate_f64(double* out, const double* x,
        size_t dimension) {
    FastCDStatus status = validate_unary_coordinate_args(out, x, dimension);

    if (status != FASTCD_SUCCESS) return status;
    out[0] = x[0];
    for (size_t i = 1; i < dimension; i++) out[i] = -x[i];
    return FASTCD_SUCCESS;
}

// Copy the imaginary part while setting the scalar coordinate to zero
FastCDStatus fastcd_imag_part_f64(double* out, const double* x,
        size_t dimension) {
    FastCDStatus status = validate_unary_coordinate_args(out, x, dimension);

    if (status != FASTCD_SUCCESS) return status;
    out[0] = 0.0;
    for (size_t i = 1; i < dimension; i++) out[i] = x[i];
    return FASTCD_SUCCESS;
}

// Compute the Euclidean coefficient inner product of two elements
FastCDStatus fastcd_inner_f64(double* value, const double* x, const double* y,
        size_t dimension) {
    size_t bytes;
    double result;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (value == NULL || x == NULL || y == NULL) return FASTCD_NULL_POINTER;
    if (ranges_overlap(value, sizeof(double), x, bytes)
            || ranges_overlap(value, sizeof(double), y, bytes)
            || partial_input_overlap(x, bytes, y, bytes)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    result = x[0] * y[0];
    for (size_t i = 1; i < dimension; i++) result += x[i] * y[i];
    *value = result;
    return FASTCD_SUCCESS;
}

// Compute the squared Euclidean coefficient norm with scaled accumulation
FastCDStatus fastcd_norm_squared_f64(double* value, const double* x,
        size_t dimension) {
    size_t bytes;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (value == NULL || x == NULL) return FASTCD_NULL_POINTER;
    if (ranges_overlap(value, sizeof(double), x, bytes)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    *value = norm_squared_from_scaled(scaled_sum_squares(x, dimension));
    return FASTCD_SUCCESS;
}

// Compute the Euclidean coefficient norm with scaled accumulation
FastCDStatus fastcd_norm_f64(double* value, const double* x,
        size_t dimension) {
    size_t bytes;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (value == NULL || x == NULL) return FASTCD_NULL_POINTER;
    if (ranges_overlap(value, sizeof(double), x, bytes)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    *value = norm_from_scaled(scaled_sum_squares(x, dimension));
    return FASTCD_SUCCESS;
}

// Normalize one element by its Euclidean coefficient norm
FastCDStatus fastcd_normalize_f64(double* out, const double* x,
        size_t dimension) {
    FastCDScaledSumSquares scaled;
    FastCDStatus status = validate_unary_coordinate_args(out, x, dimension);

    if (status != FASTCD_SUCCESS) return status;
    scaled = scaled_sum_squares(x, dimension);
    if (!scaled.has_nan && !scaled.has_infinity && scaled.scale == 0.0) {
        return FASTCD_ZERO_NORM;
    }
    if (scaled.has_nan || scaled.has_infinity) {
        double norm = norm_from_scaled(scaled);
        for (size_t i = 0; i < dimension; i++) out[i] = x[i] / norm;
    } else {
        double root = sqrt(scaled.sum_squares);
        for (size_t i = 0; i < dimension; i++) {
            out[i] = (x[i] / scaled.scale) / root;
        }
    }
    return FASTCD_SUCCESS;
}

// Compute the reciprocal conjugate(x) / norm_squared(x) with scaled division
FastCDStatus fastcd_reciprocal_f64(double* out, const double* x,
        size_t dimension) {
    FastCDScaledSumSquares scaled;
    FastCDStatus status = validate_unary_coordinate_args(out, x, dimension);

    if (status != FASTCD_SUCCESS) return status;
    scaled = scaled_sum_squares(x, dimension);
    if (!scaled.has_nan && !scaled.has_infinity && scaled.scale == 0.0) {
        return FASTCD_ZERO_NORM;
    }
    // Non-finite coefficients propagate through one ordinary division
    if (scaled.has_nan || scaled.has_infinity) {
        double denominator = norm_squared_from_scaled(scaled);
        for (size_t i = 0; i < dimension; i++) {
            double coordinate = i == 0 ? x[i] : -x[i];
            out[i] = coordinate / denominator;
        }
    } else {
        // Divide by the scale in two steps so no finite intermediate overflows
        for (size_t i = 0; i < dimension; i++) {
            double coordinate;

            if (scaled.scale < 1.0) {
                coordinate = (x[i] / scaled.scale)
                    / (scaled.scale * scaled.sum_squares);
            } else {
                coordinate = ((x[i] / scaled.scale) / scaled.sum_squares)
                    / scaled.scale;
            }
            out[i] = i == 0 ? coordinate : -coordinate;
        }
    }
    return FASTCD_SUCCESS;
}

/* ---------- Cayley-Dickson multiplication ---------- */

// Validate a multiplication call against an already computed workspace size
static FastCDStatus validate_mul_args(double* out, const double* x,
        const double* y, size_t dimension, size_t required_workspace,
        const FastCDWorkspaceF64* workspace) {
    size_t bytes;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL || x == NULL || y == NULL) return FASTCD_NULL_POINTER;
    if (mul_ranges_conflict(out, x, y, bytes)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    return validate_workspace(workspace, required_workspace, out, bytes,
            x, bytes, y, bytes, NULL, 0);
}

// Set out = xy with an explicitly selected algorithm
FastCDStatus fastcd_mul_with_algorithm_f64(double* out, const double* x,
        const double* y, size_t dimension, FastCDAlgorithm algorithm,
        const FastCDWorkspaceF64* workspace) {
    FastCDAlgorithm effective;
    size_t required;
    FastCDStatus status = mul_workspace_query(dimension, algorithm,
            &required, &effective);

    if (status != FASTCD_SUCCESS) return status;
    status = validate_mul_args(out, x, y, dimension, required, workspace);
    if (status != FASTCD_SUCCESS) return status;
    mul_unchecked(out, x, y, dimension, effective,
            required == 0 ? NULL : workspace->data);
    return FASTCD_SUCCESS;
}

// Multiply two elements through the automatically selected algorithm
FastCDStatus fastcd_mul_f64(double* out, const double* x, const double* y,
        size_t dimension, const FastCDWorkspaceF64* workspace) {
    return fastcd_mul_with_algorithm_f64(out, x, y, dimension,
            FASTCD_ALGORITHM_AUTO, workspace);
}

// Square one element with the linear-time scalar and imaginary formula
FastCDStatus fastcd_square_f64(double* out, const double* x,
        size_t dimension) {
    double alpha;
    double alpha_squared;
    double imaginary_norm_squared = 0.0;
    double scalar;
    bool finite_input = true;
    FastCDStatus status = validate_unary_coordinate_args(out, x, dimension);

    if (status != FASTCD_SUCCESS) return status;
    alpha = x[0];
    if (!isfinite(alpha)) finite_input = false;
    if (dimension > 1) {
        imaginary_norm_squared = x[1] * x[1];
        if (!isfinite(x[1])) finite_input = false;
        for (size_t i = 2; i < dimension; i++) {
            imaginary_norm_squared += x[i] * x[i];
            if (!isfinite(x[i])) finite_input = false;
        }
    }
    alpha_squared = alpha * alpha;
    if (finite_input && (!isfinite(alpha_squared)
                || !isfinite(imaginary_norm_squared))) {
        scalar = scaled_square_scalar(x, dimension);
    } else {
        scalar = alpha_squared - imaginary_norm_squared;
    }
    for (size_t i = 1; i < dimension; i++) {
        out[i] = twice_product(alpha, x[i]);
    }
    out[0] = scalar;
    return FASTCD_SUCCESS;
}

// Compute a strided batch span in doubles
static FastCDStatus batch_span(size_t dimension, size_t stride, size_t count,
        size_t* span) {
    size_t offset;

    if (count <= 1 || stride == 0) {
        *span = dimension;
        return FASTCD_SUCCESS;
    }
    if (!checked_size_mul(count - 1, stride, &offset)
            || !checked_size_add(offset, dimension, span)) {
        return FASTCD_SIZE_OVERFLOW;
    }
    return FASTCD_SUCCESS;
}

// Return whether any same-index pair of batch inputs partially overlaps
static bool batch_records_conflict(const double* x, size_t x_stride,
        const double* y, size_t y_stride, size_t count, size_t element_bytes) {
    for (size_t i = 0; i < count; i++) {
        if (partial_input_overlap(x + i * x_stride, element_bytes,
                    y + i * y_stride, element_bytes)) {
            return true;
        }
    }
    return false;
}

// Multiply a batch with an explicitly selected algorithm
FastCDStatus fastcd_mul_batch_with_algorithm_f64(double* out,
        size_t out_stride, const double* x, size_t x_stride, const double* y,
        size_t y_stride, size_t count, size_t dimension,
        FastCDAlgorithm algorithm, const FastCDWorkspaceF64* workspace) {
    FastCDAlgorithm effective;
    size_t out_span;
    size_t x_span;
    size_t y_span;
    size_t out_bytes;
    size_t x_bytes;
    size_t y_bytes;
    size_t element_bytes;
    size_t required;
    FastCDStatus status;

    if (count == 0) {
        if (!fastcd_valid_dimension(dimension)) {
            return FASTCD_INVALID_DIMENSION;
        }
        return resolve_algorithm(dimension, algorithm, false, &effective);
    }
    status = mul_workspace_query(dimension, algorithm, &required, &effective);
    if (status != FASTCD_SUCCESS) return status;
    if (count >= 2) {
        status = resolve_algorithm(dimension, algorithm, true, &effective);
        if (status != FASTCD_SUCCESS) return status;
    }
    if (out == NULL || x == NULL || y == NULL) return FASTCD_NULL_POINTER;
    if (count > 1 && (out_stride < dimension
                || (x_stride != 0 && x_stride < dimension)
                || (y_stride != 0 && y_stride < dimension))) {
        return FASTCD_INVALID_STRIDE;
    }
    if (count == 1) {
        out_stride = 0;
        x_stride = 0;
        y_stride = 0;
    }
    status = batch_span(dimension, out_stride, count, &out_span);
    if (status != FASTCD_SUCCESS) return status;
    status = batch_span(dimension, x_stride, count, &x_span);
    if (status != FASTCD_SUCCESS) return status;
    status = batch_span(dimension, y_stride, count, &y_span);
    if (status != FASTCD_SUCCESS) return status;
    status = double_array_bytes(out_span, &out_bytes);
    if (status != FASTCD_SUCCESS) return status;
    status = double_array_bytes(x_span, &x_bytes);
    if (status != FASTCD_SUCCESS) return status;
    status = double_array_bytes(y_span, &y_bytes);
    if (status != FASTCD_SUCCESS) return status;
    status = double_array_bytes(dimension, &element_bytes);
    if (status != FASTCD_SUCCESS) return status;
    /* The output span must be disjoint from both input spans, while
     * overlapping input spans are checked element by element against the batch
     * rule of fastcd.h. */
    if (ranges_overlap(out, out_bytes, x, x_bytes)
            || ranges_overlap(out, out_bytes, y, y_bytes)
            || (ranges_overlap(x, x_bytes, y, y_bytes)
                && batch_records_conflict(x, x_stride, y, y_stride, count,
                    element_bytes))) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    status = validate_workspace(workspace, required, out, out_bytes,
            x, x_bytes, y, y_bytes, NULL, 0);
    if (status != FASTCD_SUCCESS) return status;
    mul_batch_unchecked(out, out_stride, x, x_stride, y, y_stride, count,
            dimension, effective, required == 0 ? NULL : workspace->data);
    return FASTCD_SUCCESS;
}

// Validate once and multiply a strided batch with automatic selection
FastCDStatus fastcd_mul_batch_f64(double* out, size_t out_stride,
        const double* x, size_t x_stride, const double* y, size_t y_stride,
        size_t count, size_t dimension, const FastCDWorkspaceF64* workspace) {
    return fastcd_mul_batch_with_algorithm_f64(out, out_stride, x, x_stride,
            y, y_stride, count, dimension, FASTCD_ALGORITHM_AUTO, workspace);
}

/* ---------- Fused sums of products ---------- */

// Return whether an optional array of `dimension` doubles overlaps a range
static bool map_overlaps(const double* map, size_t element_bytes,
        const void* range, size_t range_bytes) {
    return map != NULL && ranges_overlap(map, element_bytes, range, range_bytes);
}

// Validate a fused sum of strided elements and evaluate it
static FastCDStatus mul_sum_records(double* out, const double* x,
        size_t x_stride, const double* y, size_t y_stride, size_t count,
        size_t dimension, const FastCDSumOperandMap* x_map,
        const FastCDSumOperandMap* y_map, FastCDAlgorithm algorithm,
        const FastCDWorkspaceF64* workspace, size_t required) {
    FastCDAlgorithm effective;
    FastCDSumJob job;
    size_t x_span;
    size_t y_span;
    size_t x_bytes;
    size_t y_bytes;
    size_t element_bytes;
    FastCDStatus status;

    status = validate_element_extent(dimension, &element_bytes);
    if (status != FASTCD_SUCCESS) return status;
    status = resolve_sum_algorithm(dimension, algorithm, &effective);
    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL) return FASTCD_NULL_POINTER;
    if (count == 0) {
        for (size_t i = 0; i < dimension; i++) out[i] = 0.0;
        return FASTCD_SUCCESS;
    }
    if (x == NULL || y == NULL) return FASTCD_NULL_POINTER;
    if (count > 1 && ((x_stride != 0 && x_stride < dimension)
                || (y_stride != 0 && y_stride < dimension))) {
        return FASTCD_INVALID_STRIDE;
    }
    if (count == 1) {
        x_stride = 0;
        y_stride = 0;
    }
    status = batch_span(dimension, x_stride, count, &x_span);
    if (status != FASTCD_SUCCESS) return status;
    status = batch_span(dimension, y_stride, count, &y_span);
    if (status != FASTCD_SUCCESS) return status;
    status = double_array_bytes(x_span, &x_bytes);
    if (status != FASTCD_SUCCESS) return status;
    status = double_array_bytes(y_span, &y_bytes);
    if (status != FASTCD_SUCCESS) return status;
    if (ranges_overlap(out, element_bytes, x, x_bytes)
            || ranges_overlap(out, element_bytes, y, y_bytes)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    status = validate_workspace(workspace, required, out, element_bytes,
            x, x_bytes, y, y_bytes, NULL, 0);
    if (status != FASTCD_SUCCESS) return status;
    job.x_map = *x_map;
    job.y_map = *y_map;
    job.x = x;
    job.y = y;
    job.x_stride = x_stride;
    job.y_stride = y_stride;
    job.pitch = 0;
    job.count = count;
    job.dimension = dimension;
    job.planes = false;
    // In dimension 1 both algorithms are the same single product
    job.quasilinear = effective == FASTCD_ALGORITHM_QUASILINEAR && dimension > 1;
    fastcd_fused_sum(out, &job, workspace->data);
    return FASTCD_SUCCESS;
}

// Sum the products of elements with an explicitly selected algorithm
FastCDStatus fastcd_mul_sum_with_algorithm_f64(double* out, const double* x,
        size_t x_stride, const double* y, size_t y_stride, size_t count,
        size_t dimension, const FastCDSumMapF64* map, FastCDAlgorithm algorithm,
        const FastCDWorkspaceF64* workspace) {
    FastCDSumOperandMap x_map = {NULL, NULL, NULL, NULL};
    FastCDSumOperandMap y_map = {NULL, NULL, NULL, NULL};
    size_t required;
    FastCDStatus status = sum_workspace_query(dimension, 0, &required);

    if (status != FASTCD_SUCCESS) return status;
    if (map != NULL && count != 0 && out != NULL && workspace != NULL
            && workspace->data != NULL) {
        // The map arrays must be disjoint from everything that is written
        const double* const maps[4] = {map->x_shift, map->x_scale, map->y_shift,
            map->y_scale};
        size_t element_bytes;
        size_t required_bytes;

        status = double_array_bytes(dimension, &element_bytes);
        if (status != FASTCD_SUCCESS) return status;
        status = double_array_bytes(required, &required_bytes);
        if (status != FASTCD_SUCCESS) return status;
        for (size_t k = 0; k < 4; k++) {
            if (map_overlaps(maps[k], element_bytes, out, element_bytes)
                    || map_overlaps(maps[k], element_bytes, workspace->data,
                        required_bytes)) {
                return FASTCD_OVERLAPPING_BUFFERS;
            }
        }
        x_map.shift = map->x_shift;
        x_map.scale = map->x_scale;
        y_map.shift = map->y_shift;
        y_map.scale = map->y_scale;
    }
    return mul_sum_records(out, x, x_stride, y, y_stride, count, dimension,
            &x_map, &y_map, algorithm, workspace, required);
}

// Sum the products of count pairs of elements
FastCDStatus fastcd_mul_sum_f64(double* out, const double* x, size_t x_stride,
        const double* y, size_t y_stride, size_t count, size_t dimension,
        const FastCDSumMapF64* map, const FastCDWorkspaceF64* workspace) {
    return fastcd_mul_sum_with_algorithm_f64(out, x, x_stride, y, y_stride,
            count, dimension, map, FASTCD_ALGORITHM_AUTO, workspace);
}

// Sum the products of planes with an explicitly selected algorithm
FastCDStatus fastcd_mul_sum_planes_with_algorithm_f64(double* out,
        const double* x, const double* y, size_t pitch, size_t count,
        size_t dimension, FastCDAlgorithm algorithm,
        const FastCDWorkspaceF64* workspace) {
    FastCDAlgorithm effective;
    FastCDSumJob job;
    size_t required;
    size_t span;
    size_t bytes;
    size_t element_bytes;
    FastCDStatus status = sum_workspace_query(dimension, 0, &required);

    if (status != FASTCD_SUCCESS) return status;
    status = resolve_sum_algorithm(dimension, algorithm, &effective);
    if (status != FASTCD_SUCCESS) return status;
    status = double_array_bytes(dimension, &element_bytes);
    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL) return FASTCD_NULL_POINTER;
    if (count == 0) {
        for (size_t i = 0; i < dimension; i++) out[i] = 0.0;
        return FASTCD_SUCCESS;
    }
    if (x == NULL || y == NULL) return FASTCD_NULL_POINTER;
    if (pitch < count) return FASTCD_INVALID_STRIDE;
    // The last row ends count doubles after its start
    if (!checked_size_mul(dimension - 1, pitch, &span)
            || !checked_size_add(span, count, &span)) {
        return FASTCD_SIZE_OVERFLOW;
    }
    status = double_array_bytes(span, &bytes);
    if (status != FASTCD_SUCCESS) return status;
    if (ranges_overlap(out, element_bytes, x, bytes)
            || ranges_overlap(out, element_bytes, y, bytes)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    status = validate_workspace(workspace, required, out, element_bytes,
            x, bytes, y, bytes, NULL, 0);
    if (status != FASTCD_SUCCESS) return status;
    job.x = x;
    job.y = y;
    job.x_stride = 0;
    job.y_stride = 0;
    job.pitch = pitch;
    job.count = count;
    job.dimension = dimension;
    job.planes = true;
    job.quasilinear = effective == FASTCD_ALGORITHM_QUASILINEAR && dimension > 1;
    job.x_map = (FastCDSumOperandMap){NULL, NULL, NULL, NULL};
    job.y_map = job.x_map;
    fastcd_fused_sum(out, &job, workspace->data);
    return FASTCD_SUCCESS;
}

// Sum the products of count pairs of elements stored as coordinate planes
FastCDStatus fastcd_mul_sum_planes_f64(double* out, const double* x,
        const double* y, size_t pitch, size_t count, size_t dimension,
        const FastCDWorkspaceF64* workspace) {
    return fastcd_mul_sum_planes_with_algorithm_f64(out, x, y, pitch, count,
            dimension, FASTCD_ALGORITHM_AUTO, workspace);
}

/* Bound on the binary exponent of a sample's largest varying magnitude:
 * samples whose exponent lies within +/- this bound are not scaled. Within it
 * no difference, product, or sum of the covariance can leave the range of
 * finite doubles for any count and dimension that size_t can express. */
#define FASTCD_COVARIANCE_EXPONENT 256

/*
 * A sample is scaled only when the largest magnitude among its varying
 * coordinates has a binary exponent outside +/- FASTCD_COVARIANCE_EXPONENT.
 * The factors then bring that magnitude toward 1, a constant coordinate
 * larger than every varying one gets factor 0, which keeps its centered value
 * zero without overflow, and *exponent receives the exponent by which the
 * result is scaled back. For a stride of zero, a sample without varying
 * coordinates, an infinite magnitude, or an exponent within the bound, the
 * function returns NULL with *exponent 0.
 */
// Choose the power-of-two factors that scale a sample's coordinates
static const double* sample_prescale(const double* x, size_t stride, size_t count,
        size_t dimension, double* factors, int* exponent) {
    double first = 0.0;
    double largest = 0.0;
    double pre;
    size_t p = 1;
    int e;

    *exponent = 0;
    if (stride == 0) return NULL;
    for (size_t i = 0; i < dimension; i++) {
        const double magnitude = fabs(x[i]);
        if (magnitude > first) first = magnitude;
    }
    if (isinf(first)) return NULL;
    // Constants are at most first, so stop comparing once largest reaches it
    for (; p < count && largest < first; p++) {
        const double* record = x + p * stride;
        for (size_t i = 0; i < dimension; i++) {
            if (record[i] != x[i]) {
                const double a = fabs(x[i]), b = fabs(record[i]);
                if (a > largest) largest = a;
                if (b > largest) largest = b;
            }
        }
    }
    for (; p < count; p++) {
        const double* record = x + p * stride;
        for (size_t i = 0; i < dimension; i++) {
            const double magnitude = fabs(record[i]);
            if (magnitude > largest) largest = magnitude;
        }
    }
    if (!(largest > 0.0) || isinf(largest)) return NULL;
    (void)frexp(largest, &e);
    if (e <= FASTCD_COVARIANCE_EXPONENT && e >= -FASTCD_COVARIANCE_EXPONENT) {
        return NULL;
    }
    // Samples below 2^-1023 all get the factor 2^1022
    if (e < -1022) e = -1022;
    *exponent = e;
    // 2^-1024 is subnormal but exact, and ldexp reaches it in two steps
    pre = ldexp(ldexp(1.0, -e / 2), -(e - e / 2));
    for (size_t i = 0; i < dimension; i++) {
        // Larger coordinates are constant and could overflow when scaled up
        factors[i] = fabs(x[i]) > largest ? 0.0 : pre;
    }
    return factors;
}

/*
 * The mean of each coordinate is kept in two parts, the first element as the
 * reference and the mean of the differences from it as the offset, because
 * their sum need not be representable. The differences are added in eight
 * interleaved partial sums, combined pairwise at the end, and every
 * coordinate is first multiplied by the sample's factor, as the operand map
 * of the fused sum will do.
 */
// Write the reference and offset of the mean of each coordinate of a sample
static void sample_center(double* restrict reference, double* restrict offset,
        const double* x, size_t stride, size_t count, size_t dimension,
        const double* pre, double* restrict partial) {
    for (size_t i = 0; i < dimension; i++) {
        reference[i] = pre == NULL ? x[i] : x[i] * pre[i];
    }
    for (size_t i = 0; i < 8 * dimension; i++) partial[i] = 0.0;
    for (size_t p = 1; p < count; p++) {
        const double* record = x + p * stride;
        double* lane = partial + (p % 8) * dimension;
        for (size_t i = 0; i < dimension; i++) {
            const double value = pre == NULL ? record[i] : record[i] * pre[i];
            lane[i] += value - reference[i];
        }
    }
    for (size_t i = 0; i < dimension; i++) {
        const double* d = partial + i;
        const double total = ((d[0] + d[dimension]) + (d[2 * dimension]
                    + d[3 * dimension])) + ((d[4 * dimension] + d[5 * dimension])
                    + (d[6 * dimension] + d[7 * dimension]));
        offset[i] = total / (double)count;
    }
}

// Set out to the covariance of two strided samples of count elements
FastCDStatus fastcd_covariance_f64(double* out, const double* x,
        size_t x_stride, const double* y, size_t y_stride, size_t count,
        size_t dimension, size_t ddof, const FastCDWorkspaceF64* workspace) {
    FastCDSumOperandMap x_map;
    FastCDSumOperandMap y_map;
    FastCDWorkspaceF64 sum_workspace;
    size_t required;
    size_t sum_required;
    double* extra;
    double* signs;
    double* partial;
    double divisor;
    int x_exponent;
    int y_exponent;
    FastCDStatus status = fastcd_covariance_workspace_size(dimension, &required);

    if (status != FASTCD_SUCCESS) return status;
    if (count <= ddof) return FASTCD_INVALID_COUNT;
    if (out == NULL || x == NULL || y == NULL) return FASTCD_NULL_POINTER;
    if (workspace == NULL || workspace->data == NULL) return FASTCD_NULL_POINTER;
    if (workspace->length < required) return FASTCD_INSUFFICIENT_WORKSPACE;
    if (count > 1 && ((x_stride != 0 && x_stride < dimension)
                || (y_stride != 0 && y_stride < dimension))) {
        return FASTCD_INVALID_STRIDE;
    }
    if (count == 1) {
        x_stride = 0;
        y_stride = 0;
    }
    {
        // The whole workspace, not only the prefix of the sum, must be free
        size_t x_span;
        size_t y_span;
        size_t x_bytes;
        size_t y_bytes;
        size_t element_bytes;

        status = batch_span(dimension, x_stride, count, &x_span);
        if (status != FASTCD_SUCCESS) return status;
        status = batch_span(dimension, y_stride, count, &y_span);
        if (status != FASTCD_SUCCESS) return status;
        status = double_array_bytes(x_span, &x_bytes);
        if (status != FASTCD_SUCCESS) return status;
        status = double_array_bytes(y_span, &y_bytes);
        if (status != FASTCD_SUCCESS) return status;
        status = double_array_bytes(dimension, &element_bytes);
        if (status != FASTCD_SUCCESS) return status;
        if (ranges_overlap(out, element_bytes, x, x_bytes)
                || ranges_overlap(out, element_bytes, y, y_bytes)) {
            return FASTCD_OVERLAPPING_BUFFERS;
        }
        status = validate_workspace(workspace, required, out, element_bytes,
                x, x_bytes, y, y_bytes, NULL, 0);
        if (status != FASTCD_SUCCESS) return status;
    }
    // Partial sums end where the means, signs, and scale factors begin
    sum_required = required - 13 * dimension;
    extra = workspace->data + required - 7 * dimension;
    partial = extra - 8 * dimension;
    signs = extra + 4 * dimension;
    x_map.pre = sample_prescale(x, x_stride, count, dimension, signs + dimension,
            &x_exponent);
    y_map.pre = sample_prescale(y, y_stride, count, dimension, signs + 2 * dimension,
            &y_exponent);
    sample_center(extra, extra + dimension, x, x_stride, count, dimension,
            x_map.pre, partial);
    sample_center(extra + 2 * dimension, extra + 3 * dimension, y, y_stride,
            count, dimension, y_map.pre, partial);
    // conjugate(y - mean): the scalar coordinate keeps its sign
    signs[0] = 1.0;
    for (size_t i = 1; i < dimension; i++) signs[i] = -1.0;
    x_map.shift = extra;
    x_map.offset = extra + dimension;
    x_map.scale = NULL;
    y_map.shift = extra + 2 * dimension;
    y_map.offset = extra + 3 * dimension;
    y_map.scale = signs;
    sum_workspace.data = workspace->data;
    sum_workspace.length = sum_required;
    status = mul_sum_records(out, x, x_stride, y, y_stride, count, dimension,
            &x_map, &y_map, FASTCD_ALGORITHM_AUTO, &sum_workspace, sum_required);
    if (status != FASTCD_SUCCESS) return status;
    divisor = (double)(count - ddof);
    for (size_t i = 0; i < dimension; i++) {
        out[i] = ldexp(out[i] / divisor, x_exponent + y_exponent);
    }
    return FASTCD_SUCCESS;
}

/* ---------- Noncommutative and nonassociative products ---------- */

// Validate one alternating product or commutator operation
static FastCDStatus validate_cross_args(double* out, const double* x,
        const double* y, size_t dimension,
        const FastCDWorkspaceF64* workspace, size_t* required) {
    size_t bytes;
    size_t workspace_bytes;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL || x == NULL || y == NULL) return FASTCD_NULL_POINTER;
    if (ranges_overlap(out, bytes, x, bytes)
            || ranges_overlap(out, bytes, y, bytes)
            || partial_input_overlap(x, bytes, y, bytes)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    *required = cross_workspace_unchecked(dimension);
    status = double_array_bytes(*required, &workspace_bytes);
    if (status != FASTCD_SUCCESS) return status;
    return validate_workspace(workspace, *required, out, bytes, x, bytes,
            y, bytes, NULL, 0);
}

// Compute the alternating product of the imaginary parts
FastCDStatus fastcd_imag_cross_f64(double* out, const double* x,
        const double* y, size_t dimension,
        const FastCDWorkspaceF64* workspace) {
    size_t required;
    FastCDStatus status = validate_cross_args(out, x, y, dimension, workspace,
            &required);

    if (status != FASTCD_SUCCESS) return status;
    cross_unchecked(out, x, y, dimension,
            required == 0 ? NULL : workspace->data);
    return FASTCD_SUCCESS;
}

// Compute the commutator as twice the alternating product
FastCDStatus fastcd_commutator_f64(double* out, const double* x,
        const double* y, size_t dimension,
        const FastCDWorkspaceF64* workspace) {
    size_t required;
    FastCDStatus status = validate_cross_args(out, x, y, dimension, workspace,
            &required);

    if (status != FASTCD_SUCCESS) return status;
    cross_unchecked(out, x, y, dimension,
            required == 0 ? NULL : workspace->data);
    for (size_t i = 1; i < dimension; i++) out[i] += out[i];
    out[0] = 0.0;
    return FASTCD_SUCCESS;
}

// Compute the anticommutator from its symmetric closed form
FastCDStatus fastcd_anticommutator_f64(double* out, const double* x,
        const double* y, size_t dimension) {
    size_t bytes;
    double scalar;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL || x == NULL || y == NULL) return FASTCD_NULL_POINTER;
    if (ranges_overlap(out, bytes, x, bytes)
            || ranges_overlap(out, bytes, y, bytes)
            || partial_input_overlap(x, bytes, y, bytes)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    scalar = x[0] * y[0];
    for (size_t i = 1; i < dimension; i++) scalar -= x[i] * y[i];
    out[0] = scalar + scalar;
    for (size_t i = 1; i < dimension; i++) {
        double vector = x[0] * y[i] + y[0] * x[i];
        out[i] = vector + vector;
    }
    return FASTCD_SUCCESS;
}

// Validate a composite operation with two scratch elements and multiplication
static FastCDStatus validate_composite_args(double* out, const double* x,
        const double* y, const double* z, size_t dimension,
        const FastCDWorkspaceF64* workspace, size_t* required) {
    size_t bytes;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL || x == NULL || y == NULL || z == NULL) {
        return FASTCD_NULL_POINTER;
    }
    if (ranges_overlap(out, bytes, x, bytes)
            || ranges_overlap(out, bytes, y, bytes)
            || ranges_overlap(out, bytes, z, bytes)
            || partial_input_overlap(x, bytes, y, bytes)
            || partial_input_overlap(x, bytes, z, bytes)
            || partial_input_overlap(y, bytes, z, bytes)) {
        return FASTCD_OVERLAPPING_BUFFERS;
    }
    status = composite_workspace_size(dimension, required);
    if (status != FASTCD_SUCCESS) return status;
    return validate_workspace(workspace, *required, out, bytes, x, bytes,
            y, bytes, z, bytes);
}

// Multiply within a validated composite workspace using automatic selection
static void composite_mul(double* restrict out, const double* x,
        const double* y, size_t dimension, double* restrict workspace) {
    FastCDAlgorithm effective = default_algorithm_unchecked(dimension);

    mul_unchecked(out, x, y, dimension, effective, workspace);
}

// Compute the associator (xy)z - x(yz) with automatic multiplication
FastCDStatus fastcd_associator_f64(double* out, const double* x,
        const double* y, const double* z, size_t dimension,
        const FastCDWorkspaceF64* workspace) {
    size_t required;
    double* xy;
    double* yz;
    double* scratch;
    FastCDStatus status = validate_composite_args(out, x, y, z, dimension,
            workspace, &required);

    if (status != FASTCD_SUCCESS) return status;
    xy = workspace->data;
    yz = workspace->data + dimension;
    scratch = workspace->data + 2 * dimension;
    composite_mul(xy, x, y, dimension, scratch);
    composite_mul(yz, y, z, dimension, scratch);
    composite_mul(out, xy, z, dimension, scratch);
    composite_mul(xy, x, yz, dimension, scratch);
    for (size_t i = 0; i < dimension; i++) out[i] -= xy[i];
    return FASTCD_SUCCESS;
}

/* ---------- Indexed basis operations ---------- */

// Return the standard-basis index and sign of a basis product
FastCDStatus fastcd_basis_product(FastCDBasisProduct* product,
        size_t dimension, size_t left_index, size_t right_index) {
    FastCDBasisProduct result;

    if (product == NULL) return FASTCD_NULL_POINTER;
    if (!fastcd_valid_dimension(dimension)) return FASTCD_INVALID_DIMENSION;
    if (left_index >= dimension || right_index >= dimension) {
        return FASTCD_INVALID_BASIS_INDEX;
    }
    result.index = left_index ^ right_index;
    result.sign = basis_sign_unchecked(dimension, left_index, right_index);
    *product = result;
    return FASTCD_SUCCESS;
}

// Apply left multiplication by one standard basis element
FastCDStatus fastcd_basis_lmul_f64(double* out, size_t basis_index,
        const double* x, size_t dimension) {
    size_t bytes;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL || x == NULL) return FASTCD_NULL_POINTER;
    if (basis_index >= dimension) return FASTCD_INVALID_BASIS_INDEX;
    if (ranges_overlap(out, bytes, x, bytes)) return FASTCD_OVERLAPPING_BUFFERS;
    for (size_t i = 0; i < dimension; i++) {
        int sign = basis_sign_unchecked(dimension, basis_index, i);
        out[basis_index ^ i] = sign > 0 ? x[i] : -x[i];
    }
    return FASTCD_SUCCESS;
}

// Apply right multiplication by one standard basis element
FastCDStatus fastcd_basis_rmul_f64(double* out, const double* x,
        size_t basis_index, size_t dimension) {
    size_t bytes;
    FastCDStatus status = validate_element_extent(dimension, &bytes);

    if (status != FASTCD_SUCCESS) return status;
    if (out == NULL || x == NULL) return FASTCD_NULL_POINTER;
    if (basis_index >= dimension) return FASTCD_INVALID_BASIS_INDEX;
    if (ranges_overlap(out, bytes, x, bytes)) return FASTCD_OVERLAPPING_BUFFERS;
    for (size_t i = 0; i < dimension; i++) {
        int sign = basis_sign_unchecked(dimension, i, basis_index);
        out[i ^ basis_index] = sign > 0 ? x[i] : -x[i];
    }
    return FASTCD_SUCCESS;
}

/* ---------- Matrix-free operator commutators ---------- */

// Apply the left multiplication-operator commutator a(bx) - b(ax)
FastCDStatus fastcd_lop_commutator_apply_f64(double* out, const double* a,
        const double* b, const double* x, size_t dimension,
        const FastCDWorkspaceF64* workspace) {
    size_t required;
    double* inner;
    double* second;
    double* scratch;
    FastCDStatus status = validate_composite_args(out, a, b, x, dimension,
            workspace, &required);

    if (status != FASTCD_SUCCESS) return status;
    inner = workspace->data;
    second = workspace->data + dimension;
    scratch = workspace->data + 2 * dimension;
    composite_mul(inner, b, x, dimension, scratch);
    composite_mul(out, a, inner, dimension, scratch);
    composite_mul(inner, a, x, dimension, scratch);
    composite_mul(second, b, inner, dimension, scratch);
    for (size_t i = 0; i < dimension; i++) out[i] -= second[i];
    return FASTCD_SUCCESS;
}

// Apply the right multiplication-operator commutator (xb)a - (xa)b
FastCDStatus fastcd_rop_commutator_apply_f64(double* out, const double* a,
        const double* b, const double* x, size_t dimension,
        const FastCDWorkspaceF64* workspace) {
    size_t required;
    double* inner;
    double* second;
    double* scratch;
    FastCDStatus status = validate_composite_args(out, a, b, x, dimension,
            workspace, &required);

    if (status != FASTCD_SUCCESS) return status;
    inner = workspace->data;
    second = workspace->data + dimension;
    scratch = workspace->data + 2 * dimension;
    composite_mul(inner, x, b, dimension, scratch);
    composite_mul(out, inner, a, dimension, scratch);
    composite_mul(inner, x, a, dimension, scratch);
    composite_mul(second, inner, b, dimension, scratch);
    for (size_t i = 0; i < dimension; i++) out[i] -= second[i];
    return FASTCD_SUCCESS;
}
