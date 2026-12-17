/* Tests of the SIMD kernels of real and complex multiplication. Every lane
 * count that the processor runs is selected in turn with
 * fastcd_simd_set_limit, and each product must then equal, bit for bit, the
 * product that the scalar code returns for the same call. The cases cover
 * single products, alternating products, and batches over R with every
 * algorithm, and single products and batches over C, at power-of-two
 * dimensions from 1 through a bound for each case, with varied counts,
 * strides, and operand values. Every call runs in a workspace of exactly the
 * queried length, at varying offsets from a 64-byte boundary, with guard
 * words around it. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fastcd/complex.h"
#include "fastcd/fastcd.h"
#include "simd.h"

#define CHECK(c) do { if (!(c)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 0; \
} } while (0)

#define GUARD 16
#define KINDS 6

// Advance a linear congruential generator and return its high bits
static uint64_t draw(uint64_t* state) {
    *state = *state * UINT64_C(6364136223846793005) + 1;
    return *state >> 11;
}

// Draw a double in [-1, 1) with a full mantissa
static double uniform(uint64_t* state) {
    return (double)(int64_t)draw(state) / 4503599627370496.0 - 1.0;
}

/* Kinds 0 through 5 are full-mantissa values, values spread over about 600
 * binary orders of magnitude, values with many zeros of both signs, small
 * integers, tiny values that are often subnormal, and values below 2^250 in
 * magnitude, whose products are large but whose sums stay finite at every
 * dimension tested. */
// Draw one operand coordinate of a kind
static double value(uint64_t* state, int kind) {
    double u = uniform(state);

    switch (kind) {
        case 1: return ldexp(u, (int)(draw(state) % 600) - 300);
        case 2: {
            uint64_t r = draw(state) % 8;
            return r == 0 ? 0.0 : r == 1 ? -0.0 : u;
        }
        case 3: return (double)((int)(draw(state) % 2001) - 1000);
        case 4: return ldexp(u, -1040 + (int)(draw(state) % 40));
        case 5: return ldexp(u, 250);
        default: return u;
    }
}

// Allocate an array of doubles or stop the test
static double* make(size_t length) {
    double* p = malloc((length ? length : 1) * sizeof(double));
    if (p == NULL) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return p;
}

// A workspace of the queried length inside guard words, at a chosen offset
typedef struct {
    double* base;
    FastCDWorkspaceF64 w;
    size_t length;
} Guarded;

static Guarded guarded(size_t length, size_t offset) {
    Guarded g;
    g.base = make(length + 2 * GUARD + 8);
    g.length = length;
    for (size_t i = 0; i < length + 2 * GUARD + 8; i++) g.base[i] = -777.0;
    g.w.data = g.base + GUARD + offset;
    g.w.length = length;
    return g;
}

// Return whether the words around a guarded workspace are untouched
static int guards_intact(const Guarded* g) {
    for (const double* p = g->base; p < g->w.data; p++) if (*p != -777.0) return 0;
    for (const double* p = g->w.data + g->length; p < g->base + g->length
            + 2 * GUARD + 8; p++) if (*p != -777.0) return 0;
    return 1;
}

/* One call of the library: a single product, an alternating product, or a
 * batch, over R or over C. Strides count coefficients, which are one double
 * over R and two over C. */
typedef struct {
    int complex_domain;
    int cross;
    FastCDAlgorithm algorithm;
    size_t n, count, out_stride, x_stride, y_stride;
    const double* x;
    const double* y;
} Call;

// Count the doubles from the first coordinate of a strided array to its last
static size_t span(const Call* c, size_t stride) {
    size_t width = c->complex_domain ? 2 : 1;
    return ((c->count - 1) * stride + c->n) * width;
}

// Run one call in a guarded workspace of exactly the queried length
static int run(const Call* c, double* out, size_t offset) {
    size_t length = 0;
    Guarded g;
    FastCDStatus status;

    if (c->complex_domain) {
        CHECK(fastcd_workspace_size_c128(c->n, FASTCD_OP_MULTIPLY, &length)
                == FASTCD_SUCCESS);
    } else if (c->cross) {
        CHECK(fastcd_imag_cross_workspace_size(c->n, &length) == FASTCD_SUCCESS);
    } else {
        CHECK(fastcd_mul_algorithm_workspace_size(c->n, c->algorithm, &length)
                == FASTCD_SUCCESS);
    }
    g = guarded(length, offset);
    if (c->complex_domain && c->count == 1) {
        status = fastcd_mul_with_algorithm_c128((FastCDComplexF64*)(void*)out,
                (const FastCDComplexF64*)(const void*)c->x,
                (const FastCDComplexF64*)(const void*)c->y, c->n, c->algorithm,
                &g.w);
    } else if (c->complex_domain) {
        status = fastcd_mul_batch_c128((FastCDComplexF64*)(void*)out,
                c->out_stride, (const FastCDComplexF64*)(const void*)c->x,
                c->x_stride, (const FastCDComplexF64*)(const void*)c->y,
                c->y_stride, c->count, c->n, c->algorithm, &g.w);
    } else if (c->cross) {
        status = fastcd_imag_cross_f64(out, c->x, c->y, c->n, &g.w);
    } else if (c->count == 1) {
        status = fastcd_mul_with_algorithm_f64(out, c->x, c->y, c->n,
                c->algorithm, &g.w);
    } else {
        status = fastcd_mul_batch_with_algorithm_f64(out, c->out_stride, c->x,
                c->x_stride, c->y, c->y_stride, c->count, c->n, c->algorithm,
                &g.w);
    }
    CHECK(status == FASTCD_SUCCESS);
    CHECK(guards_intact(&g));
    free(g.base);
    return 1;
}

// Return the widest lane count that the processor runs
static size_t widest(void) {
    fastcd_simd_set_limit(SIZE_MAX);
    return (size_t)fastcd_simd_lanes();
}

/* The reference is the scalar code, selected by a limit of 1. The output
 * holds a sentinel between the elements of a padded batch, so the comparison
 * also shows that no kernel writes outside the elements. */
// Compare one call at every lane count with the scalar code
static int agrees(const Call* c, size_t offset) {
    size_t length = span(c, c->out_stride);
    double* reference = make(length);
    double* out = make(length);
    size_t top = widest();

    for (size_t i = 0; i < length; i++) reference[i] = -555.0;
    fastcd_simd_set_limit(1);
    CHECK(run(c, reference, offset));
    for (size_t lanes = top; lanes >= 2; lanes /= 2) {
        for (size_t i = 0; i < length; i++) out[i] = -555.0;
        fastcd_simd_set_limit(lanes);
        CHECK(run(c, out, offset));
        if (memcmp(out, reference, length * sizeof(double)) != 0) {
            fprintf(stderr, "%zu lanes differ from the scalar code: %s N=%zu "
                    "count=%zu algorithm=%d cross=%d strides %zu %zu %zu\n",
                    lanes, c->complex_domain ? "complex" : "real", c->n,
                    c->count, (int)c->algorithm, c->cross, c->out_stride,
                    c->x_stride, c->y_stride);
            return 0;
        }
    }
    fastcd_simd_set_limit(SIZE_MAX);
    free(reference);
    free(out);
    return 1;
}

static const FastCDAlgorithm real_algorithms[4] = {FASTCD_ALGORITHM_AUTO,
    FASTCD_ALGORITHM_DIRECT, FASTCD_ALGORITHM_CARIOW_CARIOWA,
    FASTCD_ALGORITHM_QUASILINEAR};

/* Besides a single product, the counts include the group sizes 2, 4, and 8,
 * counts such as 7 and 15, which leave remainders for the narrower kernels
 * and the scalar code, and 33, which runs several whole groups at every lane
 * count. */
static const size_t counts[11] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 17, 33};

// Fill an array of doubles with values of one kind
static void fill(double* a, size_t doubles, uint64_t* state, int kind) {
    for (size_t i = 0; i < doubles; i++) a[i] = value(state, kind);
}

// Compare single products and alternating products over R
static int real_single_cases(void) {
    uint64_t state = 20261216;

    for (size_t n = 1; n <= 8192; n *= 2) {
        double* x = make(n);
        double* y = make(n);

        for (int trial = 0; trial < 2 * KINDS; trial++) {
            Call c = {0, 0, FASTCD_ALGORITHM_AUTO, n, 1, n, n, n, x, y};

            fill(x, n, &state, trial % KINDS);
            fill(y, n, &state, (trial / 2) % KINDS);
            for (int a = 0; a < 4; a++) {
                c.algorithm = real_algorithms[a];
                if (!fastcd_algorithm_supports_dimension(c.algorithm, n)) continue;
                // Single direct products have no kernel and are slow when large
                if (c.algorithm == FASTCD_ALGORITHM_DIRECT && n > 512) continue;
                CHECK(agrees(&c, (size_t)trial % 8));
            }
            c.cross = 1;
            CHECK(agrees(&c, (size_t)(trial + 3) % 8));
            // A square, whose operands are one array
            c.cross = 0;
            c.algorithm = FASTCD_ALGORITHM_QUASILINEAR;
            c.y = x;
            CHECK(agrees(&c, 0));
        }
        free(x);
        free(y);
    }
    return 1;
}

/* Each batch is run with adjacent elements, with padded strides, with each
 * operand repeated by a stride of 0, and with both operands the same array. */
// Compare batches of one domain at every count and stride layout
static int batch_cases(int complex_domain, size_t max_n, size_t max_direct) {
    uint64_t state = complex_domain ? 77 : 99;
    size_t width = complex_domain ? 2 : 1;

    for (size_t n = 1; n <= max_n; n *= 2) {
        size_t pitch = n + 3;
        double* x = make(33 * pitch * width);
        double* y = make(33 * pitch * width);

        for (size_t k = 0; k < 11; k++) {
            int kind = (int)((k + n) % KINDS);

            fill(x, 33 * pitch * width, &state, kind);
            fill(y, 33 * pitch * width, &state, (kind + (int)k) % KINDS);
            for (int a = 0; a < 4; a++) {
                Call c = {complex_domain, 0, real_algorithms[a], n, counts[k],
                    n, n, n, x, y};

                if (complex_domain
                        && c.algorithm == FASTCD_ALGORITHM_CARIOW_CARIOWA) continue;
                if (!complex_domain
                        && !fastcd_algorithm_supports_dimension(c.algorithm, n)) {
                    continue;
                }
                if (c.algorithm == FASTCD_ALGORITHM_DIRECT && n > max_direct) {
                    continue;
                }
                CHECK(agrees(&c, k % 8));
                c.out_stride = c.x_stride = c.y_stride = pitch;
                CHECK(agrees(&c, (k + 5) % 8));
                c.x_stride = 0;
                CHECK(agrees(&c, 1));
                c.x_stride = pitch;
                c.y_stride = 0;
                CHECK(agrees(&c, 2));
                c.y_stride = pitch;
                c.y = x;
                CHECK(agrees(&c, 3));
            }
        }
        free(x);
        free(y);
    }
    return 1;
}

// Compare quasilinear and automatic single products over C
static int complex_single_cases(void) {
    uint64_t state = 4242;

    for (size_t n = 1; n <= 2048; n *= 2) {
        double* x = make(2 * n);
        double* y = make(2 * n);

        for (int trial = 0; trial < 2 * KINDS; trial++) {
            Call c = {1, 0, FASTCD_ALGORITHM_QUASILINEAR, n, 1, n, n, n, x, y};

            fill(x, 2 * n, &state, trial % KINDS);
            fill(y, 2 * n, &state, (trial / 2) % KINDS);
            // On odd trials x is real, with every imaginary part zero
            if (trial % 2) for (size_t i = 1; i < 2 * n; i += 2) x[i] = 0.0;
            CHECK(agrees(&c, (size_t)trial % 8));
            c.algorithm = FASTCD_ALGORITHM_AUTO;
            CHECK(agrees(&c, (size_t)(trial + 4) % 8));
        }
        free(x);
        free(y);
    }
    return 1;
}

/* For each limit of 1, 2, 4, and 8, the lane count in use must be the
 * smaller of the limit and the widest lane count, and the name must be that
 * of its instruction set, or "scalar" for one lane. */
// Check the public queries against the limit
static int selection_cases(void) {
    size_t top = widest();

    CHECK(top == 1 || top == 2 || top == 4 || top == 8);
    CHECK((top == 1) == (strcmp(fastcd_simd_name(), "scalar") == 0));
    for (size_t limit = 8; limit >= 1; limit /= 2) {
        const char* name;
        size_t lanes;

        fastcd_simd_set_limit(limit);
        lanes = (size_t)fastcd_simd_lanes();
        name = fastcd_simd_name();
        CHECK(lanes == (limit < top ? limit : top));
        CHECK(lanes != 1 || strcmp(name, "scalar") == 0);
        CHECK(lanes != 2 || strcmp(name, "sse2") == 0 || strcmp(name, "neon") == 0);
        CHECK(lanes != 4 || strcmp(name, "avx2") == 0);
        CHECK(lanes != 8 || strcmp(name, "avx512") == 0);
    }
    fastcd_simd_set_limit(SIZE_MAX);
    return 1;
}

/*
 * The octonion algorithm of rank 44, FASTCD_ALGORITHM_OCTONION_RANK44. On
 * operands with small integer coordinates every operation of it and of the
 * direct product is exact, so the two must return the same value. On every
 * kind of operand a single product and a batch at each lane count must
 * equal those of the scalar code, with the layouts of batch_cases.
 */
// Compare the octonion kernel with the direct product and across lane counts
static int octonion_cases(void) {
    enum { PITCH = 11, MOST = 33 };
    uint64_t state = 8044;
    size_t top = widest();
    double* x = make(MOST * PITCH);
    double* y = make(MOST * PITCH);
    double* reference = make(MOST * PITCH);
    double* out = make(MOST * PITCH);

    for (int trial = 0; trial < 64; trial++) {
        double direct[8];

        for (size_t i = 0; i < 8; i++) {
            x[i] = (double)((int)(draw(&state) % 2001) - 1000);
            y[i] = (double)((int)(draw(&state) % 2001) - 1000);
        }
        CHECK(fastcd_mul_with_algorithm_f64(direct, x, y, 8,
                    FASTCD_ALGORITHM_DIRECT, NULL) == FASTCD_SUCCESS);
        CHECK(fastcd_mul_with_algorithm_f64(out, x, y, 8,
                    FASTCD_ALGORITHM_OCTONION_RANK44, NULL) == FASTCD_SUCCESS);
        for (size_t i = 0; i < 8; i++) CHECK(out[i] == direct[i]);
    }
    for (size_t k = 0; k < 11; k++) {
        fill(x, MOST * PITCH, &state, (int)(k % KINDS));
        fill(y, MOST * PITCH, &state, (int)((2 * k + 1) % KINDS));
        // Single products, whose kernels hold one product in the lanes
        for (size_t i = 0; i + 8 <= MOST * PITCH; i += 8) {
            fastcd_simd_set_limit(1);
            CHECK(fastcd_mul_with_algorithm_f64(reference, x + i, y + i, 8,
                        FASTCD_ALGORITHM_OCTONION_RANK44, NULL)
                    == FASTCD_SUCCESS);
            for (size_t lanes = top; lanes >= 2; lanes /= 2) {
                fastcd_simd_set_limit(lanes);
                CHECK(fastcd_mul_with_algorithm_f64(out, x + i, y + i, 8,
                            FASTCD_ALGORITHM_OCTONION_RANK44, NULL)
                        == FASTCD_SUCCESS);
                CHECK(memcmp(out, reference, 8 * sizeof(double)) == 0);
            }
        }
        for (int layout = 0; layout < 5; layout++) {
            size_t stride = layout == 0 ? 8 : PITCH;
            size_t x_stride = layout == 2 ? 0 : stride;
            size_t y_stride = layout == 3 ? 0 : stride;
            const double* second = layout == 4 ? x : y;
            size_t length = (counts[k] - 1) * stride + 8;

            for (size_t i = 0; i < length; i++) reference[i] = -555.0;
            fastcd_simd_set_limit(1);
            CHECK(fastcd_mul_batch_with_algorithm_f64(reference, stride, x,
                        x_stride, second, y_stride, counts[k], 8,
                        FASTCD_ALGORITHM_OCTONION_RANK44, NULL)
                    == FASTCD_SUCCESS);
            for (size_t lanes = top; lanes >= 2; lanes /= 2) {
                for (size_t i = 0; i < length; i++) out[i] = -555.0;
                fastcd_simd_set_limit(lanes);
                CHECK(fastcd_mul_batch_with_algorithm_f64(out, stride, x,
                            x_stride, second, y_stride, counts[k], 8,
                            FASTCD_ALGORITHM_OCTONION_RANK44, NULL)
                        == FASTCD_SUCCESS);
                CHECK(memcmp(out, reference, length * sizeof(double)) == 0);
            }
        }
    }
    fastcd_simd_set_limit(SIZE_MAX);
    free(x);
    free(y);
    free(reference);
    free(out);
    return 1;
}

/* The same kernel over C, where a coefficient is two doubles. On Gaussian
 * integers every operation is exact, so the kernel must return the value of
 * the direct product over C, and on every kind of operand a single product
 * and a batch at each lane count must equal those of the scalar code. */
// Compare the complex octonion kernel with direct and across lane counts
static int octonion_complex_cases(void) {
    enum { PITCH = 11, MOST = 33 };
    uint64_t state = 8045;
    double* x = make(2 * MOST * PITCH);
    double* y = make(2 * MOST * PITCH);
    double direct[16], out[16];

    for (int trial = 0; trial < 64; trial++) {
        Call c = {1, 0, FASTCD_ALGORITHM_DIRECT, 8, 1, 8, 8, 8, x, y};

        for (size_t i = 0; i < 16; i++) {
            x[i] = (double)((int)(draw(&state) % 2001) - 1000);
            y[i] = (double)((int)(draw(&state) % 2001) - 1000);
        }
        CHECK(run(&c, direct, 0));
        c.algorithm = FASTCD_ALGORITHM_OCTONION_RANK44;
        CHECK(run(&c, out, 0));
        for (size_t i = 0; i < 16; i++) CHECK(out[i] == direct[i]);
    }
    for (size_t k = 0; k < 11; k++) {
        Call c = {1, 0, FASTCD_ALGORITHM_OCTONION_RANK44, 8, counts[k], 8, 8,
            8, x, y};

        fill(x, 2 * MOST * PITCH, &state, (int)(k % KINDS));
        fill(y, 2 * MOST * PITCH, &state, (int)((2 * k + 1) % KINDS));
        CHECK(agrees(&c, k % 8));
        c.out_stride = c.x_stride = c.y_stride = PITCH;
        CHECK(agrees(&c, (k + 5) % 8));
        c.x_stride = 0;
        CHECK(agrees(&c, 1));
        c.x_stride = PITCH;
        c.y_stride = 0;
        CHECK(agrees(&c, 2));
        c.y_stride = PITCH;
        c.y = x;
        CHECK(agrees(&c, 3));
    }
    free(x);
    free(y);
    return 1;
}

int main(void) {
    if (!selection_cases() || !real_single_cases() || !octonion_cases()
            || !octonion_complex_cases()
            || !batch_cases(0, 1024, 256) || !complex_single_cases()
            || !batch_cases(1, 256, 64)) {
        return 1;
    }
    printf("SIMD kernel tests passed with %s (%d lanes)\n", fastcd_simd_name(),
            fastcd_simd_lanes());
    return 0;
}
