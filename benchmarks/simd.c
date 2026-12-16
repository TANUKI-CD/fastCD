#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif
#include "fastcd/complex.h"
#include "fastcd/fastcd.h"
#include "simd.h"
#include "stack_offset.h"
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#include <windows.h>
#endif
#ifndef FASTCD_BENCHMARK_BUILD_ID
#define FASTCD_BENCHMARK_BUILD_ID "unknown"
#endif

/* Benchmark runner for the SIMD kernels of real and complex multiplication.
 * For one dimension it times each operation that the kernels serve with the
 * scalar code and with every lane count that the processor runs, selecting
 * each in turn with fastcd_simd_set_limit. The operations are
 *
 *   real_single            one quasilinear product per call
 *   real_batch             one batch of quasilinear products
 *   direct_batch           one batch of direct products
 *   cariow_cariowa_batch   one batch of Cariow-Cariowa products
 *   auto_batch             one batch with the automatic algorithm
 *   complex_single         one quasilinear product over C per call
 *   complex_batch          one batch of quasilinear products over C
 *
 * Each block times every operation once at every lane count, in an order
 * rotated from block to block to balance positions, and at its own stack
 * offset (see stack_offset.h). All blocks run in one process, so the lane
 * counts are compared on the same operands and close together in time.
 *
 * The corpus of operands comes from a fixed linear congruential generator,
 * so every machine multiplies the same elements. Outside timing, the runner
 * checks that every lane count returns the bits of the scalar code and
 * reports a digest of the scalar results of each operation, so that equal
 * digests from two machines show that they computed the same products. */

enum { REAL_SINGLE, REAL_BATCH, DIRECT_BATCH, CC_BATCH, AUTO_BATCH,
    COMPLEX_SINGLE, COMPLEX_BATCH, OPERATIONS };
static const char* const operation_names[OPERATIONS] = {"real_single",
    "real_batch", "direct_batch", "cariow_cariowa_batch", "auto_batch",
    "complex_single", "complex_batch"};

enum { MAX_WIDTHS = 4 };

typedef struct {
    size_t n, trials;
    double *x, *y, *out, *reference;
    FastCDWorkspaceF64 real_work, complex_work;
} Setup;

// Read a monotonic high-resolution clock without allocating or printing
static uint64_t now_ns(void) {
#if defined(_WIN32)
    LARGE_INTEGER counter, frequency;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return (uint64_t)((long double)counter.QuadPart * 1e9L
            / (long double)frequency.QuadPart);
#else
    struct timespec value;
#if defined(CLOCK_MONOTONIC_RAW)
    clock_gettime(CLOCK_MONOTONIC_RAW, &value);
#else
    clock_gettime(CLOCK_MONOTONIC, &value);
#endif
    return (uint64_t)value.tv_sec * UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
#endif
}

// Count the doubles in one element of an operation
static size_t element_doubles(const Setup* s, int operation) {
    return operation >= COMPLEX_SINGLE ? 2 * s->n : s->n;
}

/* A product over C reads its 2N doubles from the same arrays as two real
 * elements, so both domains multiply the same generated values. */
// Run one pass of an operation over the corpus, leaving the products in out
static int run(const Setup* s, int operation) {
    const FastCDComplexF64* cx = (const FastCDComplexF64*)(const void*)s->x;
    const FastCDComplexF64* cy = (const FastCDComplexF64*)(const void*)s->y;
    FastCDComplexF64* cout = (FastCDComplexF64*)(void*)s->out;
    size_t n = s->n;
    FastCDAlgorithm algorithm = FASTCD_ALGORITHM_QUASILINEAR;

    switch (operation) {
        case REAL_SINGLE:
            for (size_t i = 0; i < s->trials; i++)
                if (fastcd_mul_with_algorithm_f64(s->out + i * n, s->x + i * n,
                            s->y + i * n, n, algorithm, &s->real_work)) return 0;
            return 1;
        case COMPLEX_SINGLE:
            for (size_t i = 0; i < s->trials / 2; i++)
                if (fastcd_mul_with_algorithm_c128(cout + i * n, cx + i * n,
                            cy + i * n, n, algorithm, &s->complex_work)) return 0;
            return 1;
        case COMPLEX_BATCH:
            return fastcd_mul_batch_c128(cout, n, cx, n, cy, n, s->trials / 2, n,
                    algorithm, &s->complex_work) == FASTCD_SUCCESS;
        case DIRECT_BATCH: algorithm = FASTCD_ALGORITHM_DIRECT; break;
        case CC_BATCH: algorithm = FASTCD_ALGORITHM_CARIOW_CARIOWA; break;
        case AUTO_BATCH: algorithm = FASTCD_ALGORITHM_AUTO; break;
        default: break;
    }
    return fastcd_mul_batch_with_algorithm_f64(s->out, n, s->x, n, s->y, n,
            s->trials, n, algorithm, &s->real_work) == FASTCD_SUCCESS;
}

// Count the products in one pass of an operation
static size_t products(const Setup* s, int operation) {
    return operation >= COMPLEX_SINGLE ? s->trials / 2 : s->trials;
}

typedef struct {
    const Setup* setup;
    int operation;
    size_t lanes, passes;
    uint64_t elapsed;
} Observation;

// Time an observation's passes at its lane count, returning 0 if a call fails
static int observe(void* context) {
    Observation* o = context;
    uint64_t start;

    fastcd_simd_set_limit(o->lanes);
    start = now_ns();
    for (size_t r = 0; r < o->passes; r++)
        if (!run(o->setup, o->operation)) return 0;
    o->elapsed = now_ns() - start;
    return 1;
}

// Hash result bytes with the 64-bit FNV-1a function
static uint64_t digest(const double* values, size_t doubles) {
    const unsigned char* bytes = (const unsigned char*)values;
    uint64_t hash = UINT64_C(1469598103934665603);

    for (size_t i = 0; i < doubles * sizeof(double); i++)
        hash = (hash ^ bytes[i]) * UINT64_C(1099511628211);
    return hash;
}

// Parse a nonnegative decimal count or stop
static size_t parse(const char* value) {
    char* end;
    errno = 0;
    unsigned long long parsed = strtoull(value, &end, 10);
    if (errno || end == value || *end || strchr(value, '-') != NULL ||
            parsed > SIZE_MAX) {
        fprintf(stderr, "invalid number: %s\n", value);
        exit(EXIT_FAILURE);
    }
    return (size_t)parsed;
}

// Name the compiler that built the runner
static const char* compiler(void) {
#if defined(__GNUC__) && !defined(__clang__)
    // The version string of GCC has no name in it, unlike that of Clang
    return "gcc " __VERSION__;
#elif defined(__VERSION__)
    return __VERSION__;
#else
    return "unknown";
#endif
}

// Set up, verify, calibrate, and time one dimension
int main(int argc, char** argv) {
    size_t widths[MAX_WIDTHS];
    size_t width_count = 0;

    // The scalar code, then every lane count that the processor runs
    for (size_t limit = 1; limit <= 8; limit *= 2) {
        fastcd_simd_set_limit(limit);
        if ((size_t)fastcd_simd_lanes() == limit) widths[width_count++] = limit;
    }
    fastcd_simd_set_limit(SIZE_MAX);
    if (argc == 2 && strcmp(argv[1], "--metadata") == 0) {
        printf("{\"schema\":\"fastcd-simd-1\",\"build_id\":\"%s\",\"version\":\"%s\","
               "\"compiler\":\"%s\",\"simd\":\"%s\",\"lanes\":[",
                FASTCD_BENCHMARK_BUILD_ID, fastcd_version_string(), compiler(),
                fastcd_simd_name());
        for (size_t w = 0; w < width_count; w++)
            printf("%s%zu", w ? "," : "", widths[w]);
        puts("],\"clock\":\"monotonic\"}");
        return EXIT_SUCCESS;
    }
    Setup s = {0};
    size_t blocks = 24, warmup = 2, max_direct = 1024;
    uint64_t minimum = UINT64_C(20000000);
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) {
            fprintf(stderr, "option needs value\n");
            return EXIT_FAILURE;
        }
        const char *key = argv[i], *v = argv[i + 1];
        if (!strcmp(key, "--dimension"))
            s.n = parse(v);
        else if (!strcmp(key, "--trials"))
            s.trials = parse(v);
        else if (!strcmp(key, "--blocks"))
            blocks = parse(v);
        else if (!strcmp(key, "--warmup"))
            warmup = parse(v);
        else if (!strcmp(key, "--max-direct-dimension"))
            max_direct = parse(v);
        else if (!strcmp(key, "--min-time-ms")) {
            char* end;
            errno = 0;
            double ms = strtod(v, &end);
            if (errno || end == v || *end || !isfinite(ms) || ms < 0 ||
                    ms > (double)(UINT64_MAX / 1000000))
                return EXIT_FAILURE;
            minimum = (uint64_t)(ms * 1e6);
        } else {
            fprintf(stderr, "unknown option: %s\n", key);
            return EXIT_FAILURE;
        }
    }
    size_t real_length = 0, complex_length = 0;
    const size_t limit = SIZE_MAX / sizeof(double);
    if (!fastcd_valid_dimension(s.n) || s.trials < 2 || s.trials % 2 || blocks < 1 ||
            s.trials > limit / s.n ||
            fastcd_workspace_size_c128(s.n, FASTCD_OP_MULTIPLY, &complex_length)) {
        fprintf(stderr, "invalid SIMD benchmark configuration\n");
        return EXIT_FAILURE;
    }
    // One workspace serves every algorithm over R
    static const FastCDAlgorithm algorithms[4] = {FASTCD_ALGORITHM_AUTO,
        FASTCD_ALGORITHM_DIRECT, FASTCD_ALGORITHM_CARIOW_CARIOWA,
        FASTCD_ALGORITHM_QUASILINEAR};
    for (int a = 0; a < 4; a++) {
        size_t length;
        if (fastcd_mul_algorithm_workspace_size(s.n, algorithms[a], &length)
                == FASTCD_SUCCESS && length > real_length) real_length = length;
    }
    s.x = malloc(s.trials * s.n * sizeof(double));
    s.y = malloc(s.trials * s.n * sizeof(double));
    s.out = malloc(s.trials * s.n * sizeof(double));
    s.reference = malloc(s.trials * s.n * sizeof(double));
    s.real_work.data = malloc((real_length + 1) * sizeof(double));
    s.real_work.length = real_length;
    s.complex_work.data = malloc((complex_length + 1) * sizeof(double));
    s.complex_work.length = complex_length;
    if (!s.x || !s.y || !s.out || !s.reference || !s.real_work.data ||
            !s.complex_work.data)
        return EXIT_FAILURE;
    // Full-mantissa values in [-1, 1) from a fixed generator
    uint64_t state = UINT64_C(20261216) + s.n;
    for (size_t i = 0; i < 2 * s.trials * s.n; i++) {
        state = state * UINT64_C(6364136223846793005) + 1;
        (i % 2 ? s.y : s.x)[i / 2] = (double)(int64_t)(state >> 11)
            / 4503599627370496.0 - 1.0;
    }
    int enabled[OPERATIONS] = {s.n >= 2, 1, s.n <= max_direct,
        s.n <= FASTCD_CARIOW_CARIOWA_MAX_DIMENSION, 1, 1, 1};
    uint64_t digests[OPERATIONS] = {0};
    // Every lane count must return the bits of the scalar code
    for (int operation = 0; operation < OPERATIONS; operation++) {
        size_t doubles = products(&s, operation) * element_doubles(&s, operation);
        if (!enabled[operation]) continue;
        fastcd_simd_set_limit(1);
        if (!run(&s, operation)) return EXIT_FAILURE;
        memcpy(s.reference, s.out, doubles * sizeof(double));
        digests[operation] = digest(s.reference, doubles);
        for (size_t w = 1; w < width_count; w++) {
            fastcd_simd_set_limit(widths[w]);
            if (!run(&s, operation)) return EXIT_FAILURE;
            if (memcmp(s.out, s.reference, doubles * sizeof(double)) != 0) {
                fprintf(stderr, "%s differs from the scalar code with %zu lanes\n",
                        operation_names[operation], widths[w]);
                return EXIT_FAILURE;
            }
        }
    }
    // A task is one operation at one lane count
    int task_operation[OPERATIONS * MAX_WIDTHS];
    size_t task_lanes[OPERATIONS * MAX_WIDTHS];
    size_t passes[OPERATIONS * MAX_WIDTHS];
    size_t tasks = 0;
    for (int operation = 0; operation < OPERATIONS; operation++)
        for (size_t w = 0; w < width_count && enabled[operation]; w++) {
            task_operation[tasks] = operation;
            task_lanes[tasks] = widths[w];
            passes[tasks++] = 1;
        }
    // Warm up each task, then double its pass count until the passes take
    // at least --min-time-ms
    for (size_t k = 0; k < tasks; k++) {
        Observation o = {&s, task_operation[k], task_lanes[k], warmup, 0};
        if (warmup && !observe(&o)) return EXIT_FAILURE;
        for (;;) {
            o.passes = passes[k];
            if (!observe(&o)) return EXIT_FAILURE;
            if (o.elapsed >= minimum || !minimum) break;
            if (passes[k] > SIZE_MAX / 2 / s.trials) return EXIT_FAILURE;
            passes[k] *= 2;
        }
    }
    printf("{\"schema\":\"fastcd-simd-1\",\"dimension\":%zu,\"trials\":%zu,"
           "\"simd\":\"%s\",\"agreement\":true,\"warmup\":%zu,\"min_time_ns\":%" PRIu64
           ",\"digests\":{", s.n, s.trials, fastcd_simd_name(), warmup, minimum);
    for (int operation = 0, first = 1; operation < OPERATIONS; operation++) {
        if (!enabled[operation]) continue;
        printf("%s\"%s\":\"%016" PRIx64 "\"", first ? "" : ",",
                operation_names[operation], digests[operation]);
        first = 0;
    }
    printf("},\"observations\":[");
    // Time every task once per block, in rotated order, at the block's offset
    for (size_t block = 0; block < blocks; block++)
        for (size_t k = 0; k < tasks; k++) {
            size_t slot = (block + k) % tasks;
            size_t offset = fastcd_block_stack_offset(block, blocks);
            Observation o = {&s, task_operation[slot], task_lanes[slot],
                passes[slot], 0};
            if (!fastcd_at_stack_offset(offset, observe, &o)) return EXIT_FAILURE;
            printf("%s{\"block\":%zu,\"operation\":\"%s\",\"lanes\":%zu,"
                   "\"elapsed_ns\":%" PRIu64 ",\"passes\":%zu,\"products\":%zu,"
                   "\"stack_offset\":%zu}",
                    block || k ? "," : "", block,
                    operation_names[task_operation[slot]], task_lanes[slot],
                    o.elapsed, passes[slot],
                    passes[slot] * products(&s, task_operation[slot]), offset);
            fflush(stdout);
        }
    puts("]}");
    free(s.x);
    free(s.y);
    free(s.out);
    free(s.reference);
    free(s.real_work.data);
    free(s.complex_work.data);
    return EXIT_SUCCESS;
}
