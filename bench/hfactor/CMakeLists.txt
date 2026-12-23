# SPDX-License-Identifier: MIT OR Apache-2.0
#
# lu_replay: recorded simplex linear algebra through HiGHS's HFactor and
# gtlu::BasisLu.  Standalone project, Release -O3 -g:
#   cmake -S bench/hfactor -B build -DGTLU_SOURCE_DIR=<gtopt-lu tree> \
#     -DHIGHS_SOURCE_DIR=<HiGHS tree> -DHIGHS_BUILD_DIR=<its static build>
cmake_minimum_required(VERSION 3.25)
project(gtlu_lu_replay LANGUAGES C CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(GTLU_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." CACHE PATH
  "the gtopt-lu tree to measure")
set(HIGHS_SOURCE_DIR "" CACHE PATH "HiGHS source tree")
set(HIGHS_BUILD_DIR "" CACHE PATH "HiGHS static Release build (lib/libhighs.a)")
foreach(d HIGHS_SOURCE_DIR HIGHS_BUILD_DIR)
  if(NOT IS_DIRECTORY "${${d}}")
    message(FATAL_ERROR "set ${d}")
  endif()
endforeach()
add_compile_options(-g)
foreach(o TESTS BENCH)
  set(GTLU_BUILD_${o} OFF CACHE BOOL "" FORCE)
endforeach()
set(GTLU_INSTALL OFF CACHE BOOL "" FORCE)
set(GTLU_WARNINGS_AS_ERRORS OFF CACHE BOOL "" FORCE)
add_subdirectory("${GTLU_SOURCE_DIR}" gtlu)
find_path(NLOHMANN_JSON_INCLUDE nlohmann/json.hpp REQUIRED)
find_package(Threads REQUIRED)
find_package(ZLIB)
add_executable(lu_replay lu_replay.cpp)
target_compile_features(lu_replay PRIVATE cxx_std_26)
target_include_directories(lu_replay SYSTEM PRIVATE
  "${NLOHMANN_JSON_INCLUDE}" "${HIGHS_SOURCE_DIR}/highs" "${HIGHS_BUILD_DIR}")
target_link_libraries(lu_replay PRIVATE gtlu
  "${HIGHS_BUILD_DIR}/lib/libhighs.a" Threads::Threads ${CMAKE_DL_LIBS})
if(ZLIB_FOUND)
  target_link_libraries(lu_replay PRIVATE ZLIB::ZLIB)
endif()
