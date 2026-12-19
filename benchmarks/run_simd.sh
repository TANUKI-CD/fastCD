#!/usr/bin/env bash
# Build fastCD from this checkout, run the C tests, and record how the SIMD
# kernels of multiplication compare with the scalar code on this machine, in
# speed and in accuracy. It runs on Linux and macOS, on x86 and ARM alike,
# and by default with the system compiler, which is AppleClang on macOS.
# Each run writes its results to a new timestamped directory under
# benchmark-results/, so no run overwrites another, and makes each build
# afresh under build-simd-<label>/, which git ignores.
#
#   benchmarks/run_simd.sh [--cpu N] [--label TEXT] [--cc COMPILER]
#                          [--python PYTHON] [--blocks B]
#                          [--dimensions 16,32,...] [--accuracy PROFILE]
#
# --cpu         logical CPU for the timing and accuracy runs (Linux only).
#               Without it the timing run takes the first allowed CPU of the
#               highest maximum frequency, and the accuracy run is not
#               pinned.
# --label       text in the run's directory names (default: git short hash)
# --cc          C compiler (default: $CC, or cc)
# --python      Python for the drivers (default: python3), with NumPy, and
#               with gmpy2 for the accuracy run
# --blocks      observation blocks per dimension (default 24)
# --dimensions  powers of two to time (default: the driver's 16..4096)
# --accuracy    profile of benchmarks/stability.py: smoke, pilot, full, or
#               none to skip the accuracy run (default pilot)
#
# The run has three parts. The C tests include tests/test_simd.c, which
# compares every lane count with the scalar code bit for bit. The timing
# part is benchmarks/simd.py, whose report gives the speedup of each lane
# count and a digest of the results that is the same on every machine that
# computed the same products. The accuracy part builds the library twice as
# a shared library, with the kernels and with FASTCD_DISABLE_SIMD=1, and
# benchmarks/stability.py measures both against exact products and requires
# their quasilinear products to agree bit for bit.
#
# Run from any directory; paths are resolved relative to the repository.
# Run from any directory; paths are resolved relative to the repository.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cpu=""
label=""
compiler="${CC:-cc}"
python="python3"
blocks=24
dimensions=""
accuracy="pilot"
while [ $# -gt 0 ]; do
    case "$1" in
        --cpu) cpu="$2"; shift 2 ;;
        --label) label="$2"; shift 2 ;;
        --cc) compiler="$2"; shift 2 ;;
        --python) python="$2"; shift 2 ;;
        --blocks) blocks="$2"; shift 2 ;;
        --dimensions) dimensions="$2"; shift 2 ;;
        --accuracy) accuracy="$2"; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
case "$accuracy" in
    smoke|pilot|full|none) ;;
    *) echo "--accuracy must be smoke, pilot, full, or none" >&2; exit 2 ;;
esac
system=$(uname -s)
machine=$(uname -m)
if [ "$system" = Darwin ] && [ -n "$cpu" ]; then
    echo "--cpu is unavailable on macOS, which has no CPU pinning" >&2
    exit 2
fi
if [ -z "$label" ]; then
    label=$(git -C "$root" rev-parse --short HEAD 2>/dev/null || echo "nogit")
fi
stamp=$(date +%Y%m%d-%H%M%S)
name="simd-$stamp-$label-$system-$machine"
results="$root/benchmark-results/$name"
build="$root/build-simd-$label"
mkdir -p "$results"
jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)

echo "== $system $machine, compiler: $("$compiler" --version | head -n 1)" >&2
if [ "$system" = Darwin ] && ! "$compiler" --version | grep -q "Apple clang"; then
    echo "note: $compiler is not AppleClang, the compiler of the macOS wheels" >&2
fi
if ! git -C "$root" diff --quiet 2>/dev/null; then
    echo "note: the working tree has uncommitted changes; the JSON records" \
         "source hashes, not a commit" >&2
fi

# Make a fresh Release build in a directory with the given CMake options
configure_and_build() {
    local directory="$1"; shift
    rm -rf "$directory"
    mkdir -p "$directory"
    cmake -S "$root" -B "$directory" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER="$compiler" -DFASTCD_WARNINGS_AS_ERRORS=ON "$@" \
        > "$directory/configure.log" 2>&1 \
        || { cat "$directory/configure.log" >&2; exit 1; }
    cmake --build "$directory" --parallel "$jobs" > "$directory/build.log" 2>&1 \
        || { tail -50 "$directory/build.log" >&2; exit 1; }
}

# Print the path of the shared library in a build directory, .so or .dylib
shared_library() {
    local path
    for path in "$1/libfastcd.so" "$1/libfastcd.dylib"; do
        if [ -e "$path" ]; then echo "$path"; return; fi
    done
    echo "no shared library in $1" >&2
    exit 1
}

echo "== building $build/static and running the C test suite" >&2
configure_and_build "$build/static" -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=ON
ctest --test-dir "$build/static" --output-on-failure --timeout 1800 \
    > "$build/static/ctest.log" 2>&1 \
    || { tail -30 "$build/static/ctest.log" >&2; exit 1; }
cp "$build/static/ctest.log" "$results/ctest.log"

echo "== timing into $results/simd.json" >&2
timing_options=(--blocks "$blocks")
if [ -n "$cpu" ]; then timing_options+=(--cpu "$cpu"); fi
if [ -n "$dimensions" ]; then timing_options+=(--dimensions "$dimensions"); fi
"$python" "$root/benchmarks/simd.py" \
    --runner "$build/static/fastcd_simd_benchmark" \
    --output "$results/simd.json" "${timing_options[@]}"

if [ "$accuracy" != none ]; then
    if ! "$python" -c "import numpy, gmpy2" 2>/dev/null; then
        echo "the accuracy run needs NumPy and gmpy2 in $python; install them" \
             "or pass --accuracy none" >&2
        exit 1
    fi
    echo "== building the shared libraries with and without the kernels" >&2
    configure_and_build "$build/shared" -DBUILD_SHARED_LIBS=ON \
        -DBUILD_TESTING=OFF -DFASTCD_BUILD_BENCHMARK=OFF
    configure_and_build "$build/shared-scalar" -DBUILD_SHARED_LIBS=ON \
        -DBUILD_TESTING=OFF -DFASTCD_BUILD_BENCHMARK=OFF \
        -DFASTCD_TUNING_DEFINITIONS=FASTCD_DISABLE_SIMD=1
    # The cases and the stored operands are large, and git ignores raw/
    mkdir -p "$results/raw"
    echo "== accuracy ($accuracy) into $results/raw/accuracy.json" >&2
    accuracy_options=(--profile "$accuracy")
    if [ -n "$cpu" ]; then accuracy_options+=(--cpu "$cpu"); fi
    "$python" "$root/benchmarks/stability.py" \
        --baseline "$(shared_library "$build/shared-scalar")" \
        --modified "$(shared_library "$build/shared")" \
        --scalar-modified "$(shared_library "$build/shared-scalar")" \
        --baseline-source "$root" --output "$results/raw/accuracy.json" \
        "${accuracy_options[@]}" > "$results/accuracy.log" 2>&1 \
        || { tail -30 "$results/accuracy.log" >&2; exit 1; }
fi
echo "== wrote $results" >&2
