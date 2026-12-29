# SPDX-License-Identifier: MIT OR Apache-2.0
#
# gtlu: sparse LU factorisation (namespace gtlu), target gtlu::gtlu.
cmake_minimum_required(VERSION 3.25)

project(
  gtlu
  VERSION 0.5.0
  DESCRIPTION "Generation and Transmission LU: sparse LU factorisation for power system models and beyond"
  HOMEPAGE_URL "https://github.com/gtopt-community/gtlu"
  LANGUAGES CXX)

option(GTLU_BUILD_TESTS "Build the gtlu doctest suite" ${PROJECT_IS_TOP_LEVEL})
option(GTLU_BUILD_BENCH "Build the gtlu benchmark" OFF)
option(GTLU_BENCH_COMPARE
  "Build gtlu_compare, the comparison with external sparse factorisations (local tool; links them, see bench/compare/README.md)"
  OFF)
option(GTLU_EIGEN "Compile the Eigen SparseLU backend in (needs Eigen 3)" OFF)
option(GTLU_WARNINGS_AS_ERRORS "Build with -Wall -Wextra -Wpedantic -Werror" ${PROJECT_IS_TOP_LEVEL})
option(GTLU_INSTALL "Generate the install and package-config rules" ${PROJECT_IS_TOP_LEVEL})

if(PROJECT_IS_TOP_LEVEL)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

include(GNUInstallDirs)
# sanitizers, coverage, profiling (GTLU_SANITIZER / _COVERAGE / _PROFILE)
include(cmake/GtluQuality.cmake)

add_library(gtlu
  src/band.cpp
  src/band_lu.cpp
  src/executor.cpp
  src/sparse_lu.cpp
  src/sparse_lu_nodes.cpp
  src/sparse_lu_nodes_transpose.cpp
  src/sparse_lu_parallel.cpp
  src/sparse_lu_pivoting.cpp
  src/sparse_lu_complex.cpp
  src/sparse_lu_eigen.cpp
  src/sparse_chol.cpp
  src/sparse_chol_amd.cpp
  src/sparse_ldlt_pivot.cpp
  src/condition.cpp
  src/multi_rhs.cpp
  src/low_rank.cpp
  src/basis_lu.cpp
  src/basis_lu_solve.cpp
  src/dense_svd.cpp
  src/partial_svd.cpp
  src/sparse_lu_block.cpp
  src/block_sparse.cpp
  src/block_tridiagonal.cpp
  src/dense_eig.cpp
  src/eigs.cpp
  src/rect_pattern.cpp
  src/sparse_qr.cpp
  src/rect_lu.cpp
  src/matching/matching.cpp)
add_library(gtlu::gtlu ALIAS gtlu)
target_compile_features(gtlu PUBLIC cxx_std_26)
set_target_properties(gtlu PROPERTIES
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  EXPORT_NAME gtlu
  OUTPUT_NAME gtlu
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
target_include_directories(gtlu PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_definitions(gtlu PRIVATE "GTLU_VERSION=\"${PROJECT_VERSION}\"")
# std::jthread / std::mutex need the thread library on some platforms
find_package(Threads REQUIRED)
target_link_libraries(gtlu PUBLIC Threads::Threads)
# numerics around the LU (scaling, Krylov, estimators, complex systems):
# their own files, one line each
target_sources(gtlu PRIVATE
  src/scaled_numeric.cpp
  src/fgmres.cpp
  src/sigma_min.cpp
  src/complex_real2n.cpp)
# quasi-definite L D L^T: one kernel source per instruction set, chosen at
# run time; the wide ones get their flags here and hold no inline function
# of a header (src/qd_kernels_impl.hpp)
target_sources(gtlu PRIVATE
  src/quasi_definite.cpp
  src/quasi_definite_analyze.cpp
  src/quasi_definite_dd.cpp
  src/qd_kernels_portable.cpp
  src/qd_kernels_avx2.cpp
  src/qd_kernels_avx512.cpp
  src/qd_dd_kernels_portable.cpp
  src/qd_dd_kernels_avx2.cpp
  src/qd_dd_kernels_avx512.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(GTLU_QD_FLAGS -ffp-contract=fast)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND GTLU_QD_FLAGS -Wno-psabi)
  endif()
  set_property(SOURCE src/qd_kernels_portable.cpp src/qd_kernels_avx2.cpp
    src/qd_kernels_avx512.cpp APPEND PROPERTY COMPILE_OPTIONS ${GTLU_QD_FLAGS})
  set_property(SOURCE src/qd_kernels_portable.cpp src/qd_kernels_avx2.cpp
    src/qd_kernels_avx512.cpp src/qd_dd_kernels_portable.cpp
    src/qd_dd_kernels_avx2.cpp src/qd_dd_kernels_avx512.cpp
    PROPERTY SKIP_UNITY_BUILD_INCLUSION ON)
  # their error terms need every operation rounded as written
  set(GTLU_DD_FLAGS -ffp-contract=off)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND GTLU_DD_FLAGS -Wno-psabi)
  endif()
  set_property(SOURCE src/qd_dd_kernels_portable.cpp src/qd_dd_kernels_avx2.cpp
    src/qd_dd_kernels_avx512.cpp APPEND PROPERTY COMPILE_OPTIONS ${GTLU_DD_FLAGS})
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set_property(SOURCE src/qd_kernels_avx2.cpp src/qd_dd_kernels_avx2.cpp
      APPEND PROPERTY
      COMPILE_OPTIONS -mavx2 -mfma)
    set_property(SOURCE src/qd_kernels_avx512.cpp
      src/qd_dd_kernels_avx512.cpp APPEND PROPERTY
      COMPILE_OPTIONS -mavx512f -mprefer-vector-width=512)
  endif()
endif()

# The warning set of gtopt; PRIVATE: a consumer's flags are its own.
set(GTLU_WARNING_FLAGS
  "$<$<CXX_COMPILER_ID:Clang,AppleClang,GNU>:-Wall;-Wextra;-Wpedantic>"
  "$<$<CXX_COMPILER_ID:GNU>:-Wrange-loop-construct;-Wno-maybe-uninitialized>"
  "$<$<CXX_COMPILER_ID:MSVC>:/W4>")
if(GTLU_WARNINGS_AS_ERRORS)
  list(APPEND GTLU_WARNING_FLAGS
    "$<$<CXX_COMPILER_ID:Clang,AppleClang,GNU>:-Werror>"
    "$<$<CXX_COMPILER_ID:MSVC>:/WX>")
endif()
target_compile_options(gtlu PRIVATE ${GTLU_WARNING_FLAGS})

# ---- optional Eigen backend (compiled in; header-only, MPL-2.0) ----
if(GTLU_EIGEN)
  find_path(GTLU_EIGEN_INCLUDE_DIR Eigen/SparseLU PATH_SUFFIXES eigen3)
  if(NOT GTLU_EIGEN_INCLUDE_DIR)
    message(FATAL_ERROR
      "GTLU_EIGEN=ON but Eigen 3 (Eigen/SparseLU) was not found: install "
      "libeigen3-dev (or set GTLU_EIGEN_INCLUDE_DIR), or configure with "
      "-DGTLU_EIGEN=OFF")
  endif()
  message(STATUS "gtlu: Eigen backend enabled (${GTLU_EIGEN_INCLUDE_DIR})")
  set_source_files_properties(src/sparse_lu_eigen.cpp PROPERTIES
    SKIP_UNITY_BUILD_INCLUSION ON SKIP_PRECOMPILE_HEADERS ON
    COMPILE_DEFINITIONS "GTLU_HAS_EIGEN=1"
    COMPILE_OPTIONS "-isystem;${GTLU_EIGEN_INCLUDE_DIR}")
else()
  message(STATUS "gtlu: Eigen backend not built (opt-in: -DGTLU_EIGEN=ON)")
endif()

# ---- install + package config ----
if(GTLU_INSTALL)
  include(CMakePackageConfigHelpers)
  install(TARGETS gtlu EXPORT gtluTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(DIRECTORY include/gtlu DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    PATTERN ".clang-format" EXCLUDE)
  install(EXPORT gtluTargets
    NAMESPACE gtlu::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtlu)
  configure_package_config_file(cmake/gtluConfig.cmake.in
    "${PROJECT_BINARY_DIR}/gtluConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtlu)
  write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/gtluConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion)
  install(FILES
    "${PROJECT_BINARY_DIR}/gtluConfig.cmake"
    "${PROJECT_BINARY_DIR}/gtluConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gtlu)
  install(FILES LICENSE-MIT LICENSE-APACHE README.md CHANGELOG.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/gtlu)
endif()

# ---- complex-case benchmark (bench/complex: real + complex suites) ----
if(GTLU_BUILD_BENCH)
  add_subdirectory(bench/complex)
endif()

# ---- tests ----
if(GTLU_BUILD_TESTS)
  enable_testing()
  include(cmake/CPM.cmake)
  CPMAddPackage(
    NAME doctest
    GITHUB_REPOSITORY doctest/doctest
    VERSION 2.5.0
    GIT_TAG d44d4f6e66232d716af82f00a063759e9d0e50d6 # v2.5.0
    DOWNLOAD_ONLY YES)
  # JSON of the literature corpus index (test/data/literature), read with
  # a library, never by hand
  CPMAddPackage(
    NAME nlohmann_json
    GITHUB_REPOSITORY nlohmann/json
    VERSION 3.12.0
    GIT_TAG 65ee68451d8eb2b5f3a30b410476ab83deb3289b # v3.12.0
    DOWNLOAD_ONLY YES)
  file(GLOB GTLU_TEST_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/test/*.cpp")
  # the rectangular / least-squares cases, shared with gtlu_bench_lsq
  add_executable(gtlu_tests ${GTLU_TEST_SOURCES}
    "${PROJECT_SOURCE_DIR}/test/support/power_cases.cpp"
    "${PROJECT_SOURCE_DIR}/bench/lsq/lsq_cases.cpp")
  target_include_directories(gtlu_tests SYSTEM PRIVATE "${doctest_SOURCE_DIR}"
    "${nlohmann_json_SOURCE_DIR}/include")
  target_compile_definitions(gtlu_tests PRIVATE
    GTLU_LITERATURE_DATA_DIR="${PROJECT_SOURCE_DIR}/test/data/literature")
  target_include_directories(gtlu_tests PRIVATE "${PROJECT_SOURCE_DIR}/test/support")
  target_include_directories(gtlu_tests PRIVATE "${PROJECT_SOURCE_DIR}/bench/lsq")
  # matrices, synthetic cases, perturbation / lsq studies (test_synthetic)
  include(bench/support/support.cmake)
  target_link_libraries(gtlu_tests PRIVATE gtlu_bench_support)
  target_link_libraries(gtlu_tests PRIVATE gtlu::gtlu)
  target_compile_options(gtlu_tests PRIVATE ${GTLU_WARNING_FLAGS}
    # -Wpedantic flags doctest's __COUNTER__ as a C2y extension (clang >= 22)
    "$<$<AND:$<CXX_COMPILER_ID:Clang>,$<VERSION_GREATER_EQUAL:$<CXX_COMPILER_VERSION>,22>>:-Wno-c2y-extensions>")
  target_compile_definitions(gtlu_tests PRIVATE
    "GTLU_VERSION=\"${PROJECT_VERSION}\"" "DOCTEST_COUNTER=__COUNTER__"
    "$<$<BOOL:${GTLU_EIGEN}>:GTLU_HAS_EIGEN=1>")
  add_test(NAME gtlu_tests COMMAND gtlu_tests)
  # clang's thread and memory sanitizer runtimes define the global operator
  # new themselves: a test that replaces it does not link there.  The flag
  # comes from GTLU_SANITIZER or from a parent project.
  get_directory_property(_gtlu_dir_options COMPILE_OPTIONS)
  set(GTLU_TEST_REPLACES_NEW ON)
  if("${CMAKE_CXX_FLAGS};${_gtlu_dir_options}" MATCHES "-fsanitize=[a-z,]*(thread|memory)")
    set(GTLU_TEST_REPLACES_NEW OFF)
  endif()

  if(GTLU_TEST_REPLACES_NEW)
    # the band engines allocate nothing after the first factor: its own
    # executable, it replaces the global operator new
    add_executable(gtlu_band_alloc_test test/band_alloc/test_band_alloc.cpp)
    target_link_libraries(gtlu_band_alloc_test PRIVATE gtlu::gtlu)
    target_compile_options(gtlu_band_alloc_test PRIVATE ${GTLU_WARNING_FLAGS}
      # malloc-backed operator new / free-backed delete: GCC flags the pair
      # once the allocator calls are inlined (a false positive here)
      "$<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>")
    add_test(NAME gtlu_band_alloc_test COMMAND gtlu_band_alloc_test)
    # nor does the quasi-definite LDL^T
    add_executable(gtlu_qd_alloc_test test/qd_alloc/test_qd_alloc.cpp)
    target_link_libraries(gtlu_qd_alloc_test PRIVATE gtlu::gtlu)
    target_compile_options(gtlu_qd_alloc_test PRIVATE ${GTLU_WARNING_FLAGS}
      "$<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>")
    add_test(NAME gtlu_qd_alloc_test COMMAND gtlu_qd_alloc_test)
    # a failed allocation, then the same call again: its own executable, it
    # replaces the global operator new
    add_executable(gtlu_alloc_failure_test test/alloc/test_alloc_failure.cpp)
    target_link_libraries(gtlu_alloc_failure_test PRIVATE gtlu::gtlu)
    target_compile_options(gtlu_alloc_failure_test PRIVATE ${GTLU_WARNING_FLAGS}
      "$<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>")
    add_test(NAME gtlu_alloc_failure_test COMMAND gtlu_alloc_failure_test)
  endif()
  # its own executable: it replaces the global operator new to count
  # allocations (multi-RHS / low-rank steady state must allocate nothing).
  # Not with a sanitizer, whose runtime defines operator new itself.
  if(NOT "${CMAKE_CXX_FLAGS};${_gtlu_dir_options}" MATCHES "-fsanitize=")
    add_executable(gtlu_alloc_tests test/alloc/test_multi_rhs_alloc.cpp)
    target_link_libraries(gtlu_alloc_tests PRIVATE gtlu::gtlu)
    target_compile_options(gtlu_alloc_tests PRIVATE ${GTLU_WARNING_FLAGS})
    add_test(NAME gtlu_alloc_tests COMMAND gtlu_alloc_tests)
    add_executable(gtlu_sparse_solve_alloc_test test/alloc/test_sparse_solve_alloc.cpp)
    target_link_libraries(gtlu_sparse_solve_alloc_test PRIVATE gtlu::gtlu)
    target_compile_options(gtlu_sparse_solve_alloc_test PRIVATE ${GTLU_WARNING_FLAGS}
      "$<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>")
    add_test(NAME gtlu_sparse_solve_alloc_test COMMAND gtlu_sparse_solve_alloc_test)
    add_executable(gtlu_dense_solve_alloc_test test/alloc/test_dense_solve_alloc.cpp)
    target_link_libraries(gtlu_dense_solve_alloc_test PRIVATE gtlu::gtlu)
    target_compile_options(gtlu_dense_solve_alloc_test PRIVATE ${GTLU_WARNING_FLAGS}
      "$<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>")
    add_test(NAME gtlu_dense_solve_alloc_test COMMAND gtlu_dense_solve_alloc_test)
  endif()

  # the matching module's own tests (standard library only; they replace
  # the global operator new to count allocations).  The second build
  # changes side and discards in every phase, which small patterns would
  # otherwise not reach.
  add_executable(gtlu_matching_test test/matching/test_matching.cpp)
  target_link_libraries(gtlu_matching_test PRIVATE gtlu::gtlu)
  add_executable(gtlu_matching_eager_test test/matching/test_matching.cpp
    src/matching/matching.cpp)
  target_include_directories(gtlu_matching_eager_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include")
  target_compile_features(gtlu_matching_eager_test PRIVATE cxx_std_26)
  target_compile_definitions(gtlu_matching_eager_test PRIVATE GTLU_MATCHING_EAGER)
  foreach(name IN ITEMS gtlu_matching_test gtlu_matching_eager_test)
    target_compile_options(${name} PRIVATE ${GTLU_WARNING_FLAGS}
      "$<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>")
    if(NOT GTLU_TEST_REPLACES_NEW)
      target_compile_definitions(${name} PRIVATE GTLU_NO_ALLOCATION_COUNT)
    endif()
    add_test(NAME ${name} COMMAND ${name})
  endforeach()

  # tests that need a process of their own (they drive process-wide
  # state, the backend registry): one executable per file
  file(GLOB GTLU_ISOLATED_TEST_SOURCES CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/test/isolated/test_*.cpp")
  foreach(src IN LISTS GTLU_ISOLATED_TEST_SOURCES)
    get_filename_component(name "${src}" NAME_WE)
    add_executable(gtlu_${name} "${src}" "${PROJECT_SOURCE_DIR}/test/main.cpp")
    target_include_directories(gtlu_${name} SYSTEM PRIVATE "${doctest_SOURCE_DIR}")
    target_link_libraries(gtlu_${name} PRIVATE gtlu::gtlu)
    target_compile_options(gtlu_${name} PRIVATE
      $<TARGET_PROPERTY:gtlu_tests,COMPILE_OPTIONS>)
    target_compile_definitions(gtlu_${name} PRIVATE
      $<TARGET_PROPERTY:gtlu_tests,COMPILE_DEFINITIONS>)
    add_test(NAME gtlu_${name} COMMAND gtlu_${name})
  endforeach()
endif()

# ---- real-case matrices (tests + bench) ----
# test/data/real/gtlu_real.tar.xz: the matrices gtopt / gtopt-dynamics
# factor (index.json, provenance, README inside), extracted here at
# configure time by CMake itself (no compression dependency).  Not part
# of the public source: without it the tests that read it skip.
set(GTLU_REAL_BUNDLE "${PROJECT_SOURCE_DIR}/test/data/real/gtlu_real.tar.xz")
set(GTLU_REAL_DATA_DIR "${PROJECT_BINARY_DIR}/real")
if((GTLU_BUILD_TESTS OR GTLU_BUILD_BENCH) AND EXISTS "${GTLU_REAL_BUNDLE}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GTLU_REAL_BUNDLE}")
  file(SHA256 "${GTLU_REAL_BUNDLE}" _gtlu_real_sha)
  set(_gtlu_real_stamp "${GTLU_REAL_DATA_DIR}/.bundle.sha256")
  set(_gtlu_real_old "")
  if(EXISTS "${_gtlu_real_stamp}")
    file(READ "${_gtlu_real_stamp}" _gtlu_real_old)
  endif()
  if(NOT _gtlu_real_old STREQUAL _gtlu_real_sha)
    file(REMOVE_RECURSE "${GTLU_REAL_DATA_DIR}")
    file(ARCHIVE_EXTRACT INPUT "${GTLU_REAL_BUNDLE}" DESTINATION "${GTLU_REAL_DATA_DIR}")
    file(WRITE "${_gtlu_real_stamp}" "${_gtlu_real_sha}")
  endif()
endif()
# T2 matrices too big for the repository (sequences), regenerated by
# tools/gen_cen_dyn_seq.py into this dir; tests skip what is missing.
set(GTLU_REAL_GENERATED_DIR "${PROJECT_BINARY_DIR}/real_generated"
    CACHE PATH "generated real-case matrices (tools/gen_*.py --out)")
if(GTLU_BUILD_TESTS)
  target_compile_definitions(gtlu_tests PRIVATE "GTLU_REAL_DATA_DIR=\"${GTLU_REAL_DATA_DIR}\""
    "GTLU_REAL_GENERATED_DIR=\"${GTLU_REAL_GENERATED_DIR}\"")
endif()

# ---- benchmark ----
if(GTLU_BUILD_BENCH)
  add_subdirectory(bench)  # docs/benchmarks.md
  # the matching module alone, on generated patterns
  add_executable(gtlu_matching_bench bench/matching/bench_matching.cpp)
  target_link_libraries(gtlu_matching_bench PRIVATE gtlu::gtlu)
  target_compile_options(gtlu_matching_bench PRIVATE ${GTLU_WARNING_FLAGS})
  # band LU vs sparse LU (+ RCM): the crossover and the banded index
  add_executable(gtlu_band_bench bench/gtlu_band_bench.cpp)
  target_include_directories(gtlu_band_bench PRIVATE "${PROJECT_SOURCE_DIR}/test")
  target_link_libraries(gtlu_band_bench PRIVATE gtlu::gtlu)
  target_compile_options(gtlu_band_bench PRIVATE ${GTLU_WARNING_FLAGS})
  # the parallel-factor scaling bench (README, "Parallel factor")
  add_executable(gtlu_par_bench bench/gtlu_par_bench.cpp)
  target_link_libraries(gtlu_par_bench PRIVATE gtlu::gtlu)
  target_compile_options(gtlu_par_bench PRIVATE ${GTLU_WARNING_FLAGS})
  # KLU (SuiteSparse, LGPL-2.1) only as a timing reference of the
  # bench, never linked into the library
  option(GTLU_BENCH_KLU "Time KLU as a reference in gtlu_par_bench" OFF)
  if(GTLU_BENCH_KLU)
    find_path(GTLU_KLU_INCLUDE_DIR klu.h PATH_SUFFIXES suitesparse REQUIRED)
    find_library(GTLU_KLU_LIBRARY klu REQUIRED)
    target_include_directories(gtlu_par_bench SYSTEM PRIVATE ${GTLU_KLU_INCLUDE_DIR})
    target_link_libraries(gtlu_par_bench PRIVATE ${GTLU_KLU_LIBRARY})
    target_compile_definitions(gtlu_par_bench PRIVATE GTLU_BENCH_HAS_KLU=1)
  endif()
endif()

# ---- symmetric factorisation benchmark (gtlu::chol) ----
if(GTLU_BUILD_BENCH)
  if(NOT COMMAND CPMAddPackage)
    include(cmake/CPM.cmake)
  endif()
  # JSON index and results (MIT, header-only; the bench only)
  CPMAddPackage(
    NAME nlohmann_json
    GITHUB_REPOSITORY nlohmann/json
    VERSION 3.12.0
    GIT_TAG 65ee68451d8eb2b5f3a30b410476ab83deb3289b # v3.12.0
    DOWNLOAD_ONLY YES)
  add_executable(gtlu_chol_bench bench/gtlu_chol_bench.cpp)
  target_include_directories(gtlu_chol_bench PRIVATE "${PROJECT_SOURCE_DIR}/test")
  target_include_directories(gtlu_chol_bench SYSTEM PRIVATE
    "${nlohmann_json_SOURCE_DIR}/include")
  target_link_libraries(gtlu_chol_bench PRIVATE gtlu::gtlu)
  target_compile_options(gtlu_chol_bench PRIVATE ${GTLU_WARNING_FLAGS})
  target_compile_definitions(gtlu_chol_bench PRIVATE
    "GTLU_BENCH_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}/bench\"")
endif()

# ---- external comparison with a SYSTEM CHOLMOD (opt-in, never in gtlu) ----
option(GTLU_BENCH_CHOLMOD
  "Build gtlu_cholmod_compare against an installed CHOLMOD (a measuring tool; gtlu itself never links it)"
  OFF)
if(GTLU_BENCH_CHOLMOD)
  find_library(GTLU_CHOLMOD_LIBRARY cholmod)
  find_path(GTLU_CHOLMOD_INCLUDE_DIR suitesparse/cholmod.h)
  if(NOT GTLU_CHOLMOD_LIBRARY OR NOT GTLU_CHOLMOD_INCLUDE_DIR)
    message(FATAL_ERROR "GTLU_BENCH_CHOLMOD=ON but no system CHOLMOD was found")
  endif()
  add_executable(gtlu_cholmod_compare bench/gtlu_cholmod_compare.cpp)
  target_include_directories(gtlu_cholmod_compare PRIVATE "${PROJECT_SOURCE_DIR}/test")
  target_include_directories(gtlu_cholmod_compare SYSTEM PRIVATE "${GTLU_CHOLMOD_INCLUDE_DIR}")
  target_link_libraries(gtlu_cholmod_compare PRIVATE gtlu::gtlu "${GTLU_CHOLMOD_LIBRARY}")
  target_compile_options(gtlu_cholmod_compare PRIVATE ${GTLU_WARNING_FLAGS})
endif()

# ---- many right-hand sides / low-rank updates benchmark ----
if(GTLU_BUILD_BENCH AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # perf_event_open (instruction counts): Linux only
  add_executable(gtlu_mrhs_bench bench/gtlu_mrhs_bench.cpp)
  target_link_libraries(gtlu_mrhs_bench PRIVATE gtlu::gtlu)
  target_compile_options(gtlu_mrhs_bench PRIVATE ${GTLU_WARNING_FLAGS})
endif()

# ---- simplex basis LU benchmark (recorded sequences) ----
if(GTLU_BUILD_BENCH)
  if(NOT COMMAND CPMAddPackage)
    include(cmake/CPM.cmake)
  endif()
  # JSON of the recorded-sequence index (MIT, header-only; the bench
  # only, the library stays std-only)
  CPMAddPackage(
    NAME nlohmann_json
    GITHUB_REPOSITORY nlohmann/json
    VERSION 3.12.0
    GIT_TAG 65ee68451d8eb2b5f3a30b410476ab83deb3289b # v3.12.0
    DOWNLOAD_ONLY YES)
  add_executable(gtlu_simplex_bench bench/gtlu_simplex_bench.cpp)
  target_include_directories(gtlu_simplex_bench SYSTEM PRIVATE
    "${nlohmann_json_SOURCE_DIR}/include")
  target_link_libraries(gtlu_simplex_bench PRIVATE gtlu::gtlu)
  target_compile_options(gtlu_simplex_bench PRIVATE ${GTLU_WARNING_FLAGS})
endif()

# ---- SVD references: test support, gtlu_svd_ref, LAPACK cross-check ----
include(cmake/GtluSvd.cmake)

# ---- block-sparse LU benchmark ----
if(GTLU_BUILD_BENCH)
  # block vs scalar (bench/gtlu_block_bench.cpp): the block families of
  # the tests, index files read with nlohmann::json
  if(NOT COMMAND CPMAddPackage)
    include(cmake/CPM.cmake)
  endif()
  CPMAddPackage(
    NAME nlohmann_json
    GITHUB_REPOSITORY nlohmann/json
    VERSION 3.12.0
    GIT_TAG 65ee68451d8eb2b5f3a30b410476ab83deb3289b # v3.12.0
    DOWNLOAD_ONLY YES)
  add_executable(gtlu_block_bench bench/gtlu_block_bench.cpp test/block_cases.cpp)
  target_include_directories(gtlu_block_bench SYSTEM PRIVATE
    "${nlohmann_json_SOURCE_DIR}/include")
  target_link_libraries(gtlu_block_bench PRIVATE gtlu::gtlu)
  # the counting operator new / delete pair is malloc / free: g++ cannot
  # see that the replaced new returns malloc memory
  target_compile_options(gtlu_block_bench PRIVATE ${GTLU_WARNING_FLAGS}
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-mismatched-new-delete>")
endif()

# ---- eigenvalue benchmark ----
if(GTLU_BUILD_BENCH)
  add_executable(gtlu_eig_bench bench/gtlu_eig_bench.cpp
                                test/support/power_cases.cpp)
  target_include_directories(gtlu_eig_bench PRIVATE
                             "${PROJECT_SOURCE_DIR}/test/support")
  target_link_libraries(gtlu_eig_bench PRIVATE gtlu::gtlu)
  target_compile_options(gtlu_eig_bench PRIVATE ${GTLU_WARNING_FLAGS})
  # the structured gallery of feat/quality-tooling, when it is in the tree
  if(EXISTS "${PROJECT_SOURCE_DIR}/bench/support/support.cmake")
    include("${PROJECT_SOURCE_DIR}/bench/support/support.cmake")
    target_link_libraries(gtlu_eig_bench PRIVATE gtlu_bench_support)
    target_compile_definitions(gtlu_eig_bench PRIVATE
                               GTLU_EIG_BENCH_STRUCTURED=1)
  endif()
endif()

# ---- rectangular / least-squares benchmark ----
if(GTLU_BUILD_BENCH)
  # the rectangular / least-squares benchmark (JSON index and output via
  # nlohmann/json: the system package, else CPM)
  find_package(nlohmann_json 3.11 QUIET)
  if(NOT nlohmann_json_FOUND)
    if(NOT COMMAND CPMAddPackage)
      include(cmake/CPM.cmake)
    endif()
    CPMAddPackage(
      NAME nlohmann_json
      GITHUB_REPOSITORY nlohmann/json
      VERSION 3.12.0
      GIT_TAG 65ee68451d8eb2b5f3a30b410476ab83deb3289b # v3.12.0
      DOWNLOAD_ONLY YES)
    add_library(gtlu_nlohmann_json INTERFACE)
    target_include_directories(gtlu_nlohmann_json SYSTEM INTERFACE
      "${nlohmann_json_SOURCE_DIR}/include")
    add_library(nlohmann_json::nlohmann_json ALIAS gtlu_nlohmann_json)
  endif()
  add_executable(gtlu_bench_lsq bench/gtlu_bench_lsq.cpp bench/lsq/lsq_cases.cpp)
  target_include_directories(gtlu_bench_lsq PRIVATE "${PROJECT_SOURCE_DIR}/bench")
  target_link_libraries(gtlu_bench_lsq PRIVATE gtlu::gtlu nlohmann_json::nlohmann_json)
  target_compile_options(gtlu_bench_lsq PRIVATE ${GTLU_WARNING_FLAGS})
  target_compile_definitions(gtlu_bench_lsq PRIVATE
    "GTLU_BENCH_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}/bench\"")
endif()

# ---- comparison with external libraries (opt-in, never in gtlu) ----
if(GTLU_BENCH_COMPARE)
  add_subdirectory(bench/compare)
endif()
