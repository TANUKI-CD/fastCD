cmake_minimum_required(VERSION 3.18)

# The version is defined once, in src/fastcd.c, and pyproject.toml reads the
# same define through scikit-build-core, so the library and the Python
# package cannot drift apart. CMake takes only the numeric MAJOR.MINOR.PATCH
# part: a PEP 440 pre-release suffix such as "rc1" appears in the library's
# version string and the wheel version, but not in the shared-library and
# CMake package versions.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/fastcd.c")
file(STRINGS src/fastcd.c FASTCD_VERSION_LINE REGEX "^#define FASTCD_VERSION \"")
string(REGEX REPLACE "^#define FASTCD_VERSION \"([0-9]+\\.[0-9]+\\.[0-9]+)[^\"]*\".*$" "\\1"
    FASTCD_VERSION_STRING "${FASTCD_VERSION_LINE}")
if(NOT FASTCD_VERSION_STRING MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "could not read FASTCD_VERSION from src/fastcd.c")
endif()

project(fastCD
    VERSION ${FASTCD_VERSION_STRING}
    DESCRIPTION "Cayley-Dickson arithmetic over real, complex, and finite fields"
    LANGUAGES C)

include(CTest)
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

option(BUILD_SHARED_LIBS "Build fastCD as a shared library" OFF)
option(FASTCD_BUILD_BENCHMARK "Build the multiplication benchmark runner" ON)
option(FASTCD_BUILD_FLINT_BENCHMARK "Build the optional FLINT comparison runner" OFF)
option(FASTCD_BUILD_PYTHON "Build the pyfastcd extension module" OFF)
option(FASTCD_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(FASTCD_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
if(FASTCD_BUILD_FLINT_BENCHMARK AND NOT FASTCD_BUILD_BENCHMARK)
    message(FATAL_ERROR "FASTCD_BUILD_FLINT_BENCHMARK requires FASTCD_BUILD_BENCHMARK=ON")
endif()

# Internal preprocessor definitions for measurement and test builds, such as
# FASTCD_DIRECT_LEAF=32 to move a kernel threshold or FASTCD_DISABLE_SIMD=1
# to build without SIMD kernels. Production builds leave this empty.
set(FASTCD_TUNING_DEFINITIONS "" CACHE STRING
    "Semicolon-separated preprocessor definitions applied to the library")

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED YES)
set(CMAKE_C_EXTENSIONS NO)

# Apply the project's diagnostic and floating-point policy to first-party
# targets without exporting those flags to users of the installed library.
function(fastcd_configure_target target)
    if(MINGW)
        # Use printf formats compatible with MinGW's extended long double.
        target_compile_definitions(${target} PRIVATE __USE_MINGW_ANSI_STDIO=1)
    endif()
    if(MSVC)
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
        target_compile_options(${target} PRIVATE /fp:precise /W4)
        if(FASTCD_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE
            -fno-fast-math -ffp-contract=off -Wall -Wextra -Wpedantic
            -Wconversion -Wshadow -Wstrict-prototypes)
        if(FASTCD_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()
    if(FASTCD_ENABLE_SANITIZERS)
        if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${target} PRIVATE
                -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${target} PRIVATE
                -fsanitize=address,undefined -fno-omit-frame-pointer)
        else()
            message(FATAL_ERROR "FASTCD_ENABLE_SANITIZERS requires GCC or Clang")
        endif()
    endif()
endfunction()

add_library(fastcd
    src/fastcd.c
    src/quasilinear.c
    src/cariow_cariowa.c
    src/direct.c
    src/octonion.c
    src/arithmetic.c
    src/fused_sum.c
    src/complex.c
    src/simd.c
    src/simd_base.c
    src/finite/field.c
    src/finite/finite.c
    src/finite/plan.c
    src/finite/operations.c
    src/finite/finite_backend.c
    src/finite/finite_prime.c)
add_library(fastcd::fastcd ALIAS fastcd)
target_include_directories(fastcd
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/finite)
set_target_properties(fastcd PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden)
if(BUILD_SHARED_LIBS)
    target_compile_definitions(fastcd
        PRIVATE FASTCD_BUILDING_LIBRARY
        PUBLIC FASTCD_SHARED)
endif()
if(FASTCD_TUNING_DEFINITIONS)
    target_compile_definitions(fastcd PRIVATE ${FASTCD_TUNING_DEFINITIONS})
endif()
fastcd_configure_target(fastcd)
if(NOT MSVC)
    target_link_libraries(fastcd PUBLIC m)
endif()

# The finite-field kernels have portable code and, on x86 with GCC or Clang,
# SSE4.1, AVX2, and AVX-512 kernels chosen at run time. These generated
# files, the fused-sum kernels, and the multiplication kernels below are the
# only sources compiled with ISA flags.
option(FASTCD_ENABLE_FINITE_SIMD "Runtime-dispatched x86 kernels of finite-field multiplication" ON)
set(FASTCD_HAVE_FINITE_SIMD OFF)
if(FASTCD_ENABLE_FINITE_SIMD AND NOT FASTCD_TUNING_DEFINITIONS MATCHES "FASTCD_DISABLE_SIMD=1"
        AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|i[3-6]86)$"
        AND CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    target_compile_definitions(fastcd PRIVATE FASTCD_FF_FINITE_SIMD=1)
    set(FASTCD_HAVE_FINITE_SIMD ON)
    foreach(lanes 4 8 16)
        target_sources(fastcd PRIVATE src/finite/generated/finite_mont_${lanes}.c)
    endforeach()
    foreach(lanes 8 16 32)
        target_sources(fastcd PRIVATE src/finite/generated/finite_short_${lanes}.c
            src/finite/generated/finite_shuffle_${lanes}.c)
    endforeach()
    target_sources(fastcd PRIVATE src/finite/generated/finite_maps.c
        src/finite/generated/finite_medium_bar.c src/finite/generated/finite_medium_mont.c
        src/finite/generated/finite_byte.c)
    foreach(bits 16 32 64)
        target_sources(fastcd PRIVATE src/finite/generated/finite_ternary_${bits}.c)
        set_source_files_properties(src/finite/generated/finite_ternary_${bits}.c
            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw")
    endforeach()
    set_source_files_properties(src/finite/generated/finite_mont_4.c
        src/finite/generated/finite_short_8.c src/finite/generated/finite_shuffle_8.c
        PROPERTIES COMPILE_OPTIONS "-msse4.1")
    set_source_files_properties(src/finite/generated/finite_mont_8.c
        src/finite/generated/finite_short_16.c src/finite/generated/finite_shuffle_16.c
        PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(src/finite/generated/finite_mont_16.c
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq")
    set_source_files_properties(src/finite/generated/finite_short_32.c
        src/finite/generated/finite_shuffle_32.c src/finite/generated/finite_medium_bar.c
        src/finite/generated/finite_medium_mont.c src/finite/generated/finite_byte.c
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw")
endif()

# Real and complex multiplication have scalar code and, with GCC or Clang on
# targets with SSE2 or AArch64 SIMD, 2-lane kernels in src/simd_base.c, which
# need no flags. On x86 they also have AVX2 and AVX-512 kernels chosen at run
# time.
option(FASTCD_ENABLE_MUL_SIMD "Runtime-dispatched x86 kernels of multiplication" ON)
set(FASTCD_HAVE_MUL_SIMD OFF)
if(FASTCD_ENABLE_MUL_SIMD AND NOT FASTCD_TUNING_DEFINITIONS MATCHES "FASTCD_DISABLE_SIMD=1"
        AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|i[3-6]86)$"
        AND CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    target_compile_definitions(fastcd PRIVATE FASTCD_SIMD_X86=1)
    set(FASTCD_HAVE_MUL_SIMD ON)
    target_sources(fastcd PRIVATE src/simd_avx2.c src/simd_avx512.c)
    set_source_files_properties(src/simd_avx2.c
        PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(src/simd_avx512.c
        PROPERTIES COMPILE_OPTIONS "-mavx512f")
endif()

# The fused sums have a portable kernel and, on x86 with GCC or Clang, AVX2
# and AVX-512 kernels chosen at run time.
option(FASTCD_ENABLE_SUM_SIMD "Runtime-dispatched x86 kernels of the fused sums" ON)
set(FASTCD_HAVE_SUM_SIMD OFF)
if(FASTCD_ENABLE_SUM_SIMD AND NOT FASTCD_TUNING_DEFINITIONS MATCHES "FASTCD_DISABLE_SIMD=1"
        AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|i[3-6]86)$"
        AND CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    target_compile_definitions(fastcd PRIVATE FASTCD_SUM_SIMD=1)
    set(FASTCD_HAVE_SUM_SIMD ON)
    target_sources(fastcd PRIVATE src/fused_sum_avx2.c src/fused_sum_avx512.c)
    set_source_files_properties(src/fused_sum_avx2.c
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    set_source_files_properties(src/fused_sum_avx512.c
        PROPERTIES COMPILE_OPTIONS "-mavx512f")
endif()

if(BUILD_TESTING OR FASTCD_BUILD_BENCHMARK)
    add_library(fastcd_reference STATIC tests/reference_cd.c)
    target_include_directories(fastcd_reference PUBLIC
        ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/tests)
    set_target_properties(fastcd_reference PROPERTIES POSITION_INDEPENDENT_CODE ON)
    fastcd_configure_target(fastcd_reference)
endif()

if(BUILD_TESTING)
    add_executable(fastcd_public_link_test tests/test_public_api.c)
    target_link_libraries(fastcd_public_link_test PRIVATE fastcd::fastcd)
    fastcd_configure_target(fastcd_public_link_test)
    add_test(NAME fastcd.public_api_link COMMAND fastcd_public_link_test)

    add_executable(fastcd_tests tests/test_fastcd.c)
    target_link_libraries(fastcd_tests PRIVATE fastcd::fastcd fastcd_reference)
    fastcd_configure_target(fastcd_tests)
    add_test(NAME fastcd.tests COMMAND fastcd_tests)
    set_tests_properties(fastcd.tests PROPERTIES TIMEOUT 600)
    # A static build also runs the suite with lane limits 1, 2, and 4, which
    # select the scalar code and the SIMD kernels of 2 and 4 lanes; a limit at
    # or above the widest lane count that the processor runs repeats the
    # default run. Only a static build can set the limit, since a shared
    # library does not export the internal function fastcd_simd_set_limit.
    if(NOT BUILD_SHARED_LIBS)
        target_compile_definitions(fastcd_tests PRIVATE FASTCD_TEST_SIMD_LIMIT=1)
        foreach(lanes 1 2 4)
            add_test(NAME fastcd.tests.lanes${lanes} COMMAND fastcd_tests ${lanes})
            set_tests_properties(fastcd.tests.lanes${lanes} PROPERTIES TIMEOUT 600)
        endforeach()
    endif()

    add_executable(fastcd_leaf_tests tests/test_quasilinear_leaf.c)
    target_include_directories(fastcd_leaf_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(fastcd_leaf_tests PRIVATE fastcd_reference)
    fastcd_configure_target(fastcd_leaf_tests)
    add_test(NAME fastcd.quasilinear_leaf COMMAND fastcd_leaf_tests)

    add_executable(fastcd_stability_tests tests/test_stability.c)
    target_include_directories(fastcd_stability_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(fastcd_stability_tests PRIVATE fastcd::fastcd)
    fastcd_configure_target(fastcd_stability_tests)
    add_test(NAME fastcd.stability COMMAND fastcd_stability_tests)
    set_tests_properties(fastcd.stability PROPERTIES TIMEOUT 600)

    # The fused-sum kernels are compiled into the test as well, so that it can
    # call each of them and compare their results bit for bit.
    add_executable(fastcd_sum_tests tests/test_fused_sum.c src/fused_sum.c)
    target_include_directories(fastcd_sum_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # Keep the comparison kernels distinct from those in the static library.
    target_compile_definitions(fastcd_sum_tests PRIVATE
        fastcd_fused_sum=test_fused_sum
        fastcd_fused_sum_kernels=test_fused_sum_kernels
        fastcd_fused_sum_kernel_name=test_fused_sum_kernel_name
        fastcd_fused_sum_workspace=test_fused_sum_workspace
        fastcd_fused_sum_portable=test_fused_sum_portable
        fastcd_fused_sum_avx2=test_fused_sum_avx2
        fastcd_fused_sum_avx512=test_fused_sum_avx512)
    if(FASTCD_HAVE_SUM_SIMD)
        target_sources(fastcd_sum_tests PRIVATE src/fused_sum_avx2.c
            src/fused_sum_avx512.c)
        # The test's copy of the portable kernel uses fma() and so rounds as
        # the x86 kernels do; the library's copy is built without
        # FASTCD_SUM_FORCE_FMA.
        target_compile_definitions(fastcd_sum_tests PRIVATE FASTCD_SUM_SIMD=1
            FASTCD_TEST_SUM_SIMD=1 FASTCD_SUM_FORCE_FMA=1)
    endif()
    target_link_libraries(fastcd_sum_tests PRIVATE fastcd::fastcd fastcd_reference)
    fastcd_configure_target(fastcd_sum_tests)
    add_test(NAME fastcd.fused_sum COMMAND fastcd_sum_tests)
    set_tests_properties(fastcd.fused_sum PROPERTIES TIMEOUT 600)

    # The SIMD kernel test lowers the lane limit through an internal function,
    # which a shared library does not export.
    if(NOT BUILD_SHARED_LIBS)
        add_executable(fastcd_simd_tests tests/test_simd.c)
        target_include_directories(fastcd_simd_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(fastcd_simd_tests PRIVATE fastcd::fastcd)
        fastcd_configure_target(fastcd_simd_tests)
        add_test(NAME fastcd.simd COMMAND fastcd_simd_tests)
        set_tests_properties(fastcd.simd PROPERTIES TIMEOUT 600)
    endif()

    add_executable(fastcd_domain_tests tests/test_domains.c)
    if(FASTCD_HAVE_FINITE_SIMD)
        target_compile_definitions(fastcd_domain_tests PRIVATE FASTCD_TEST_FINITE_SIMD=1)
    endif()
    target_link_libraries(fastcd_domain_tests PRIVATE fastcd::fastcd)
    fastcd_configure_target(fastcd_domain_tests)
    add_test(NAME fastcd.domains COMMAND fastcd_domain_tests)
    set_tests_properties(fastcd.domains PROPERTIES TIMEOUT 600)
    if(NOT BUILD_SHARED_LIBS)
        target_compile_definitions(fastcd_domain_tests PRIVATE FASTCD_TEST_SIMD_LIMIT=1)
        foreach(lanes 1 2 4)
            add_test(NAME fastcd.domains.lanes${lanes} COMMAND fastcd_domain_tests ${lanes})
            set_tests_properties(fastcd.domains.lanes${lanes} PROPERTIES TIMEOUT 600)
        endforeach()
    endif()

    add_executable(fastcd_finite_direct_tests tests/test_finite_direct.c)
    target_include_directories(fastcd_finite_direct_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
    fastcd_configure_target(fastcd_finite_direct_tests)
    add_test(NAME fastcd.finite_direct_schedule COMMAND fastcd_finite_direct_tests)

    add_executable(fastcd_portable_reduce_tests tests/test_field_reduce.c)
    target_link_libraries(fastcd_portable_reduce_tests PRIVATE fastcd::fastcd)
    fastcd_configure_target(fastcd_portable_reduce_tests)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(fastcd_portable_reduce_tests PRIVATE -U__SIZEOF_INT128__)
    endif()
    add_test(NAME fastcd.portable_reduce COMMAND fastcd_portable_reduce_tests)

    add_executable(fastcd_domain_public_link_test tests/test_domain_public_api.c)
    target_link_libraries(fastcd_domain_public_link_test PRIVATE fastcd::fastcd)
    fastcd_configure_target(fastcd_domain_public_link_test)
    add_test(NAME fastcd.domains_public_link COMMAND fastcd_domain_public_link_test)
endif()

if(FASTCD_BUILD_BENCHMARK)
    add_executable(fastcd_benchmark benchmarks/benchmark.c)
    target_link_libraries(fastcd_benchmark PRIVATE fastcd::fastcd fastcd_reference)
    fastcd_configure_target(fastcd_benchmark)
    add_executable(fastcd_domains_benchmark benchmarks/domains.c)
    target_include_directories(fastcd_domains_benchmark PRIVATE ${PROJECT_SOURCE_DIR}/src/finite)
    target_link_libraries(fastcd_domains_benchmark PRIVATE fastcd::fastcd)
    fastcd_configure_target(fastcd_domains_benchmark)
    # The sum runner can load a BLAS library at run time for its optional
    # dgemm task; neither it nor the library links one.
    add_executable(fastcd_sums_benchmark benchmarks/sums.c)
    target_link_libraries(fastcd_sums_benchmark PRIVATE fastcd::fastcd ${CMAKE_DL_LIBS})
    fastcd_configure_target(fastcd_sums_benchmark)
    # The domains runner names the finite-field backend that the library
    # selects through internal functions, which a shared library does not
    # export.
    if(NOT BUILD_SHARED_LIBS)
        target_compile_definitions(fastcd_domains_benchmark PRIVATE
            FASTCD_BENCHMARK_KERNEL_NAMES=1)
    endif()
    # The SIMD runner selects each lane count through an internal function,
    # which a shared library does not export.
    if(NOT BUILD_SHARED_LIBS)
        add_executable(fastcd_simd_benchmark benchmarks/simd.c)
        target_include_directories(fastcd_simd_benchmark PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(fastcd_simd_benchmark PRIVATE fastcd::fastcd)
        fastcd_configure_target(fastcd_simd_benchmark)
    endif()
    # FLINT (Fast Library for Number Theory), an independent exact-arithmetic
    # C library, is linked only into this comparison runner, so the library,
    # its installed CMake target, the Python package, and the other runners
    # do not depend on it.
    if(FASTCD_BUILD_FLINT_BENCHMARK)
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(FLINT QUIET IMPORTED_TARGET flint)
        endif()
        find_path(FASTCD_FLINT_INCLUDE_DIR flint/flint.h HINTS ${FLINT_INCLUDE_DIRS})
        find_library(FASTCD_FLINT_LIBRARY NAMES flint HINTS ${FLINT_LIBRARY_DIRS})
        if(NOT FASTCD_FLINT_INCLUDE_DIR OR NOT FASTCD_FLINT_LIBRARY)
            message(FATAL_ERROR
                "FLINT development files are required for FASTCD_BUILD_FLINT_BENCHMARK. "
                "Install FLINT and set CMAKE_PREFIX_PATH or PKG_CONFIG_PATH to its prefix.")
        endif()
        add_executable(fastcd_flint_benchmark benchmarks/flint.c)
        if(NOT BUILD_SHARED_LIBS)
            target_compile_definitions(fastcd_flint_benchmark PRIVATE
                FASTCD_BENCHMARK_KERNEL_NAMES=1)
        endif()
        target_include_directories(fastcd_flint_benchmark PRIVATE
            ${PROJECT_SOURCE_DIR}/src/finite)
        target_include_directories(fastcd_flint_benchmark SYSTEM PRIVATE
            ${FASTCD_FLINT_INCLUDE_DIR})
        # Link the library found above even when pkg-config succeeds: some
        # flint.pc files (Ubuntu 24.04's FLINT 3.0.1) list only -lgmp -lmpfr
        # and omit -lflint, so pkg-config contributes just the dependencies.
        target_link_libraries(fastcd_flint_benchmark PRIVATE
            fastcd::fastcd ${FASTCD_FLINT_LIBRARY})
        if(TARGET PkgConfig::FLINT)
            target_link_libraries(fastcd_flint_benchmark PRIVATE PkgConfig::FLINT)
        endif()
        fastcd_configure_target(fastcd_flint_benchmark)
    endif()
    # Keep branches in the runners' timing loops from straddling 32-byte
    # boundaries, which slows them on Skylake-family processors (Intel's JCC
    # erratum). Only the runners get the padding; the library is built as it
    # ships.
    include(CheckCCompilerFlag)
    set(fastcd_runner_options "")
    check_c_compiler_flag(-mbranches-within-32B-boundaries FASTCD_HAVE_BRANCH_PADDING)
    if(FASTCD_HAVE_BRANCH_PADDING)
        set(fastcd_runner_options -mbranches-within-32B-boundaries)
    else()
        check_c_compiler_flag(-Wa,-mbranches-within-32B-boundaries
            FASTCD_HAVE_ASSEMBLER_BRANCH_PADDING)
        if(FASTCD_HAVE_ASSEMBLER_BRANCH_PADDING)
            set(fastcd_runner_options -Wa,-mbranches-within-32B-boundaries)
        endif()
    endif()
    foreach(runner IN ITEMS fastcd_benchmark fastcd_domains_benchmark
            fastcd_sums_benchmark fastcd_simd_benchmark fastcd_flint_benchmark)
        if(TARGET ${runner} AND fastcd_runner_options)
            target_compile_options(${runner} PRIVATE ${fastcd_runner_options})
        endif()
    endforeach()
    # Give the runners a build ID that hashes the sources and the library's
    # effective options, and write what was hashed beside them.
    file(GLOB_RECURSE fastcd_benchmark_sources CONFIGURE_DEPENDS
        src/*.c src/*.h include/*.h tests/reference_cd.* benchmarks/*.c benchmarks/*.h
        benchmarks/*.py tools/*.py tools/*.h)
    list(APPEND fastcd_benchmark_sources "${PROJECT_SOURCE_DIR}/CMakeLists.txt")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        ${fastcd_benchmark_sources})
    set(fastcd_source_hashes "")
    foreach(source IN LISTS fastcd_benchmark_sources)
        file(SHA256 "${source}" source_hash)
        file(RELATIVE_PATH relative_source "${PROJECT_SOURCE_DIR}" "${source}")
        string(APPEND fastcd_source_hashes "${source_hash}  ${relative_source}\n")
    endforeach()
    set(fastcd_source_options "")
    get_target_property(fastcd_library_sources fastcd SOURCES)
    foreach(source IN LISTS fastcd_library_sources)
        get_source_file_property(options "${source}" COMPILE_OPTIONS)
        if(options)
            string(APPEND fastcd_source_options "${source}=${options}\n")
        endif()
    endforeach()
    get_target_property(fastcd_build_options fastcd COMPILE_OPTIONS)
    get_target_property(fastcd_build_definitions fastcd COMPILE_DEFINITIONS)
    string(CONCAT fastcd_build_record
        "compiler=${CMAKE_C_COMPILER}\nversion=${CMAKE_C_COMPILER_VERSION}\n"
        "configuration=$<CONFIG>\nflags=${CMAKE_C_FLAGS}\n"
        "configuration_flags=$<$<CONFIG:Release>:${CMAKE_C_FLAGS_RELEASE}>"
        "$<$<CONFIG:Debug>:${CMAKE_C_FLAGS_DEBUG}>"
        "$<$<CONFIG:RelWithDebInfo>:${CMAKE_C_FLAGS_RELWITHDEBINFO}>"
        "$<$<CONFIG:MinSizeRel>:${CMAKE_C_FLAGS_MINSIZEREL}>\n"
        "options=$<JOIN:$<TARGET_PROPERTY:fastcd,COMPILE_OPTIONS>, >\n"
        "definitions=$<JOIN:$<TARGET_PROPERTY:fastcd,COMPILE_DEFINITIONS>, >\n"
        "runner_options=${fastcd_runner_options}\n"
        "source_options:\n${fastcd_source_options}"
        "source_sha256:\n${fastcd_source_hashes}")
    string(SHA256 fastcd_build_id
        "${fastcd_build_record};${fastcd_build_options};${fastcd_build_definitions}")
    target_compile_definitions(fastcd_benchmark PRIVATE
        FASTCD_BENCHMARK_BUILD_ID="${fastcd_build_id}-$<CONFIG>")
    target_compile_definitions(fastcd_domains_benchmark PRIVATE
        FASTCD_BENCHMARK_BUILD_ID="${fastcd_build_id}-$<CONFIG>")
    target_compile_definitions(fastcd_sums_benchmark PRIVATE
        FASTCD_BENCHMARK_BUILD_ID="${fastcd_build_id}-$<CONFIG>")
    if(TARGET fastcd_simd_benchmark)
        target_compile_definitions(fastcd_simd_benchmark PRIVATE
            FASTCD_BENCHMARK_BUILD_ID="${fastcd_build_id}-$<CONFIG>")
    endif()
    file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/fastcd-build-$<CONFIG>.txt"
        CONTENT "build_id=${fastcd_build_id}-$<CONFIG>\n${fastcd_build_record}")
    if(FASTCD_BUILD_FLINT_BENCHMARK)
        file(SHA256 "${FASTCD_FLINT_LIBRARY}" fastcd_flint_library_hash)
        file(SHA256 "${FASTCD_FLINT_INCLUDE_DIR}/flint/flint.h" fastcd_flint_header_hash)
        file(GLOB fastcd_flint_headers CONFIGURE_DEPENDS "${FASTCD_FLINT_INCLUDE_DIR}/flint/*.h")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
            "${FASTCD_FLINT_LIBRARY}" ${fastcd_flint_headers})
        set(fastcd_flint_header_hashes "")
        foreach(header IN LISTS fastcd_flint_headers)
            file(SHA256 "${header}" header_hash)
            get_filename_component(header_name "${header}" NAME)
            string(APPEND fastcd_flint_header_hashes "${header_hash}  ${header_name}\n")
        endforeach()
        string(SHA256 fastcd_flint_headers_hash "${fastcd_flint_header_hashes}")
        string(CONCAT fastcd_flint_record
            "flint_library=${FASTCD_FLINT_LIBRARY}\n"
            "flint_library_sha256=${fastcd_flint_library_hash}\n"
            "flint_header_sha256=${fastcd_flint_header_hash}\n"
            "flint_headers_sha256=${fastcd_flint_headers_hash}\n"
            "flint_include=${FASTCD_FLINT_INCLUDE_DIR}\n"
            "flint_pkgconfig_version=${FLINT_VERSION}\n"
            "flint_pkgconfig_flags=${FLINT_CFLAGS_OTHER};${FLINT_LDFLAGS}\n"
            "${fastcd_build_record}")
        string(SHA256 fastcd_flint_build_id "${fastcd_flint_record}")
        target_compile_definitions(fastcd_flint_benchmark PRIVATE
            FASTCD_BENCHMARK_BUILD_ID="${fastcd_flint_build_id}-$<CONFIG>")
        file(GENERATE OUTPUT "${PROJECT_BINARY_DIR}/fastcd-flint-build-$<CONFIG>.txt"
            CONTENT "build_id=${fastcd_flint_build_id}-$<CONFIG>\n${fastcd_flint_record}")
    endif()
    if(BUILD_TESTING)
        add_test(NAME fastcd.benchmark_metadata COMMAND fastcd_benchmark --metadata)
        add_test(NAME fastcd.domains_benchmark_metadata COMMAND fastcd_domains_benchmark --metadata)
        add_test(NAME fastcd.sums_benchmark_metadata COMMAND fastcd_sums_benchmark --metadata)
        if(TARGET fastcd_simd_benchmark)
            add_test(NAME fastcd.simd_benchmark_metadata COMMAND fastcd_simd_benchmark --metadata)
        endif()
        if(FASTCD_BUILD_FLINT_BENCHMARK)
            add_test(NAME fastcd.flint_benchmark_metadata COMMAND fastcd_flint_benchmark --metadata)
            add_test(NAME fastcd.flint_agreement COMMAND fastcd_flint_benchmark --self-test)
        endif()
    endif()
endif()

# GCC's AddressSanitizer misaligns over-aligned stack variables, such as the
# AVX-512 vectors of the finite-field kernels, in the frames it allocates to
# detect use after return (GCC bug 110027), so CTest runs turn that check off.
if(BUILD_TESTING AND FASTCD_ENABLE_SANITIZERS AND CMAKE_C_COMPILER_ID STREQUAL "GNU")
    get_property(fastcd_tests DIRECTORY PROPERTY TESTS)
    set_tests_properties(${fastcd_tests} PROPERTIES
        ENVIRONMENT "ASAN_OPTIONS=detect_stack_use_after_return=0")
endif()

if(FASTCD_BUILD_PYTHON)
    if(BUILD_SHARED_LIBS)
        message(FATAL_ERROR "pyfastcd must statically link fastcd; set BUILD_SHARED_LIBS=OFF")
    endif()
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    Python_add_library(pyfastcd_core MODULE WITH_SOABI python/src/pyfastcd/_core.c)
    set_target_properties(pyfastcd_core PROPERTIES
        OUTPUT_NAME "_core"
        C_VISIBILITY_PRESET hidden)
    target_link_libraries(pyfastcd_core PRIVATE fastcd::fastcd)
    target_include_directories(pyfastcd_core PRIVATE ${PROJECT_SOURCE_DIR}/include)
    fastcd_configure_target(pyfastcd_core)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        # PyMethodDef uses one generic function-pointer type for several
        # CPython calling conventions.
        target_compile_options(pyfastcd_core PRIVATE -Wno-cast-function-type)
    endif()
    Python_add_library(pyfastcd_domains MODULE WITH_SOABI python/src/pyfastcd/_domains_core.c)
    set_target_properties(pyfastcd_domains PROPERTIES OUTPUT_NAME "_domains_core" C_VISIBILITY_PRESET hidden)
    target_link_libraries(pyfastcd_domains PRIVATE fastcd::fastcd)
    target_include_directories(pyfastcd_domains PRIVATE ${PROJECT_SOURCE_DIR}/src/finite)
    fastcd_configure_target(pyfastcd_domains)
    install(TARGETS pyfastcd_domains LIBRARY DESTINATION pyfastcd COMPONENT python
        RUNTIME DESTINATION pyfastcd COMPONENT python)
    install(TARGETS pyfastcd_core
        LIBRARY DESTINATION pyfastcd COMPONENT python
        RUNTIME DESTINATION pyfastcd COMPONENT python)
endif()

install(TARGETS fastcd
    EXPORT fastcdTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/fastcd
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h")
set(FASTCD_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/fastcd")
configure_package_config_file(
    cmake/fastcdConfig.cmake.in
    "${PROJECT_BINARY_DIR}/fastcdConfig.cmake"
    INSTALL_DESTINATION "${FASTCD_CMAKE_INSTALL_DIR}")
write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/fastcdConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion)
install(EXPORT fastcdTargets
    FILE fastcdTargets.cmake
    NAMESPACE fastcd::
    DESTINATION "${FASTCD_CMAKE_INSTALL_DIR}")
install(FILES
    "${PROJECT_BINARY_DIR}/fastcdConfig.cmake"
    "${PROJECT_BINARY_DIR}/fastcdConfigVersion.cmake"
    DESTINATION "${FASTCD_CMAKE_INSTALL_DIR}")
install(FILES LICENSE
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/fastCD")
