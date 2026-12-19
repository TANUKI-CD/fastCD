/*
 * The runner of benchmarks/compare.py for one dimension, which the macro DIM
 * fixes when the file is compiled, because Kyosu makes the dimension of an
 * element a template parameter. It multiplies one corpus of operand pairs
 * with Kyosu and with fastCD and prints the time of each task, where a task
 * is one library in one mode:
 *
 *   kyosu_single   Kyosu, one product per call of its operator
 *   kyosu_wide     Kyosu on eve::wide, one product in each SIMD lane
 *   fastcd_single  fastCD, one validated call per product
 *   fastcd_batch   fastCD, one validated batch call for the corpus
 *
 * The time of kyosu_wide covers the products alone: the elements are packed
 * into eve::wide values before the timer starts and are not unpacked inside
 * it. The file leaves that task out when COMPARE_WIDE is 0, which the script
 * sets at the dimensions where the compiler cannot build the type, and both
 * tasks of Kyosu when COMPARE_KYOSU is 0, which the script sets at the
 * dimensions where Kyosu is not measured, so that fastCD still is.
 *
 * Usage: runner PAIRS MIN_MS ROTATION [DUMP]
 *
 * PAIRS is rounded up to a multiple of the lane count. Each task is timed
 * for at least MIN_MS milliseconds, in the order that ROTATION selects. DUMP
 * names a file that receives the first operand pairs and the product of
 * each task for them, as binary64 arrays in the order x, y, and then the
 * tasks as listed above, with zeros for a task that the file leaves out.
 */
#ifndef COMPARE_KYOSU
#define COMPARE_KYOSU 1
#endif
#if !COMPARE_KYOSU
#undef COMPARE_WIDE
#define COMPARE_WIDE 0
#endif

#if COMPARE_KYOSU
#include <kyosu/kyosu.hpp>
#endif
#if COMPARE_WIDE
#include <eve/wide.hpp>
#endif

#include <fastcd/fastcd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if COMPARE_KYOSU
using element = kyosu::cayley_dickson<double, DIM>;
static_assert(sizeof(element) == DIM * sizeof(double),
        "a Kyosu element is DIM contiguous doubles");
#endif

#if COMPARE_WIDE
using wide = eve::wide<element>;
static const size_t LANES = wide::size();
#else
static const size_t LANES = 1;
#endif

// The pairs whose products the dump holds
static const size_t DUMPED = 64;

static double now_ns() {
    return std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

#if COMPARE_KYOSU
__attribute__((noinline)) static void kyosu_single(element* out,
        const element* x, const element* y, size_t count) {
    for (size_t i = 0; i < count; i++) out[i] = x[i] * y[i];
}
#endif

#if COMPARE_WIDE
__attribute__((noinline)) static void kyosu_wide(wide* out, const wide* x,
        const wide* y, size_t count) {
    for (size_t i = 0; i < count; i++) out[i] = x[i] * y[i];
}
#endif

// Time one pass of a task in ns per product, over at least min_ns
template <class Task> static double observe(Task task, size_t products,
        double min_ns) {
    size_t passes = 1;
    double elapsed;

    task();
    for (;;) {
        double start = now_ns();
        for (size_t pass = 0; pass < passes; pass++) task();
        elapsed = now_ns() - start;
        if (elapsed >= min_ns) break;
        passes *= 2;
    }
    return elapsed / (double)(passes * products);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s PAIRS MIN_MS ROTATION [DUMP]\n", argv[0]);
        return 2;
    }
    size_t pairs = std::strtoull(argv[1], nullptr, 10);
    double min_ns = std::strtod(argv[2], nullptr) * 1e6;
    size_t rotation = std::strtoull(argv[3], nullptr, 10);
    pairs = (pairs + LANES - 1) / LANES * LANES;
    if (pairs == 0) return 2;

    std::mt19937_64 generator(UINT64_C(20261219) + DIM);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<double> x(pairs * DIM), y(pairs * DIM);
    std::vector<double> single(pairs * DIM), batch(pairs * DIM);
    for (double& value : x) value = uniform(generator);
    for (double& value : y) value = uniform(generator);

#if COMPARE_KYOSU
    std::vector<element> kx(pairs), ky(pairs), kz(pairs);
    std::memcpy((void*)kx.data(), x.data(), pairs * DIM * sizeof(double));
    std::memcpy((void*)ky.data(), y.data(), pairs * DIM * sizeof(double));
#endif
#if COMPARE_WIDE
    size_t groups = pairs / LANES;
    std::vector<wide> wx(groups), wy(groups), wz(groups);
    for (size_t g = 0; g < groups; g++) {
        wx[g] = wide([&](auto lane, auto) { return kx[g * LANES + lane]; });
        wy[g] = wide([&](auto lane, auto) { return ky[g * LANES + lane]; });
    }
#endif

    size_t length = 0;
    if (fastcd_mul_workspace_size(DIM, &length) != FASTCD_SUCCESS) return 1;
    std::vector<double> storage(length + 1);
    FastCDWorkspaceF64 workspace{storage.data(), length};
    bool failed = false;

    const char* names[] = {"kyosu_single", "kyosu_wide", "fastcd_single",
            "fastcd_batch"};
    double times[4] = {-1.0, -1.0, -1.0, -1.0};
    for (size_t turn = 0; turn < 4; turn++) {
        size_t task = (turn + rotation) % 4;

        if (task == 0) {
#if COMPARE_KYOSU
            times[0] = observe([&] {
                kyosu_single(kz.data(), kx.data(), ky.data(), pairs);
            }, pairs, min_ns);
#endif
        } else if (task == 1) {
#if COMPARE_WIDE
            times[1] = observe([&] {
                kyosu_wide(wz.data(), wx.data(), wy.data(), groups);
            }, pairs, min_ns);
#endif
        } else if (task == 2) {
            times[2] = observe([&] {
                for (size_t i = 0; i < pairs; i++) {
                    failed |= fastcd_mul_f64(single.data() + i * DIM,
                            x.data() + i * DIM, y.data() + i * DIM, DIM,
                            &workspace) != FASTCD_SUCCESS;
                }
            }, pairs, min_ns);
        } else {
            times[3] = observe([&] {
                failed |= fastcd_mul_batch_f64(batch.data(), DIM, x.data(),
                        DIM, y.data(), DIM, pairs, DIM, &workspace)
                    != FASTCD_SUCCESS;
            }, pairs, min_ns);
        }
    }
    if (failed) {
        std::fprintf(stderr, "a fastCD call returned an error\n");
        return 1;
    }

    if (argc > 4) {
        size_t dumped = std::min(pairs, DUMPED), doubles = dumped * DIM;
        std::vector<double> plain(doubles, 0.0), widened(doubles, 0.0);
        std::FILE* file = std::fopen(argv[4], "wb");

        if (file == nullptr) return 1;
#if COMPARE_KYOSU
        std::memcpy(plain.data(), (void*)kz.data(), doubles * sizeof(double));
#endif
#if COMPARE_WIDE
        for (size_t i = 0; i < dumped; i++) {
            element value = wz[i / LANES].get(i % LANES);
            std::memcpy(widened.data() + i * DIM, (void*)&value,
                    DIM * sizeof(double));
        }
#endif
        std::fwrite(x.data(), sizeof(double), doubles, file);
        std::fwrite(y.data(), sizeof(double), doubles, file);
        std::fwrite(plain.data(), sizeof(double), doubles, file);
        std::fwrite(widened.data(), sizeof(double), doubles, file);
        std::fwrite(single.data(), sizeof(double), doubles, file);
        std::fwrite(batch.data(), sizeof(double), doubles, file);
        if (std::fclose(file) != 0) return 1;
    }

    std::printf("{\"dimension\":%d,\"pairs\":%zu,\"lanes\":%zu,\"wide\":%s,"
            "\"fastcd_kernels\":\"%s\",\"ns\":{", DIM, pairs, LANES,
            COMPARE_WIDE ? "true" : "false", fastcd_simd_name());
    for (size_t task = 0, printed = 0; task < 4; task++) {
        if (times[task] < 0.0) continue;
        std::printf("%s\"%s\":%.6f", printed++ ? "," : "", names[task],
                times[task]);
    }
    std::printf("}}\n");
    return 0;
}
