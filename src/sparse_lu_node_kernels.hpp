// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_node_kernels.hpp
 * @brief     What the kernels of the node schedule share: a vector of two
 *            doubles, the value layout, the order inside a window
 * @date      Wed Dec 23 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Not installed; included by sparse_lu_nodes.cpp and
 * sparse_lu_nodes_transpose.cpp only.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <compare>
#include <cstddef>
#include <cstdint>

#ifdef __SSE2__
#  include <emmintrin.h>
#endif

#include <gtlu/sparse_lu.hpp>

namespace gtlu::detail::node_kernels
{

// --------------------------------------------------------------------
// two doubles
// --------------------------------------------------------------------
#ifdef __SSE2__
// SSE2 is part of the x86-64 baseline; the #else branch is the portable twin
// NOLINTBEGIN(portability-simd-intrinsics)
struct Two
{
  __m128d v;
};
[[nodiscard]] inline Two load2(const double* p) noexcept
{
  return {_mm_loadu_pd(p)};
}
inline void store2(double* p, Two a) noexcept
{
  _mm_storeu_pd(p, a.v);
}
[[nodiscard]] inline Two twice(double x) noexcept
{
  return {_mm_set1_pd(x)};
}
[[nodiscard]] inline Two make2(double lo, double hi) noexcept
{
  return {_mm_set_pd(hi, lo)};
}
[[nodiscard]] inline double low(Two a) noexcept
{
  return _mm_cvtsd_f64(a.v);
}
[[nodiscard]] inline double high(Two a) noexcept
{
  return _mm_cvtsd_f64(_mm_unpackhi_pd(a.v, a.v));
}
[[nodiscard]] inline Two operator+(Two a, Two b) noexcept
{
  return {_mm_add_pd(a.v, b.v)};
}
[[nodiscard]] inline Two operator-(Two a, Two b) noexcept
{
  return {_mm_sub_pd(a.v, b.v)};
}
[[nodiscard]] inline Two operator*(Two a, Two b) noexcept
{
  return {_mm_mul_pd(a.v, b.v)};
}
[[nodiscard]] inline Two operator/(Two a, Two b) noexcept
{
  return {_mm_div_pd(a.v, b.v)};
}
[[nodiscard]] inline Two magnitude(Two a) noexcept
{
  return {_mm_andnot_pd(_mm_set1_pd(-0.0), a.v)};
}
[[nodiscard]] inline Two larger(Two a, Two b) noexcept
{
  return {_mm_max_pd(a.v, b.v)};
}
[[nodiscard]] inline Two smaller(Two a, Two b) noexcept
{
  return {_mm_min_pd(a.v, b.v)};
}
/// (lo, lo)
[[nodiscard]] inline Two low_twice(Two a) noexcept
{
  return {_mm_unpacklo_pd(a.v, a.v)};
}
/// (a.lo, b.lo) and (a.hi, b.hi)
[[nodiscard]] inline Two lows(Two a, Two b) noexcept
{
  return {_mm_unpacklo_pd(a.v, b.v)};
}
[[nodiscard]] inline Two highs(Two a, Two b) noexcept
{
  return {_mm_unpackhi_pd(a.v, b.v)};
}
/// a > b in both; false for a NaN
[[nodiscard]] inline bool both_above(Two a, Two b) noexcept
{
  return _mm_movemask_pd(_mm_cmpgt_pd(a.v, b.v)) == 3;
}
/// a >= b or c >= d in one of the two
[[nodiscard]] inline bool any_reaches(Two a, Two b, Two c, Two d) noexcept
{
  return _mm_movemask_pd(
             _mm_or_pd(_mm_cmpge_pd(a.v, b.v), _mm_cmpge_pd(c.v, d.v)))
      != 0;
}
// NOLINTEND(portability-simd-intrinsics)
#else
struct Two
{
  double lo;
  double hi;
};
[[nodiscard]] inline Two load2(const double* p) noexcept
{
  return {p[0], p[1]};
}
inline void store2(double* p, Two a) noexcept
{
  p[0] = a.lo;
  p[1] = a.hi;
}
[[nodiscard]] inline Two twice(double x) noexcept
{
  return {x, x};
}
[[nodiscard]] inline Two make2(double lo, double hi) noexcept
{
  return {lo, hi};
}
[[nodiscard]] inline double low(Two a) noexcept
{
  return a.lo;
}
[[nodiscard]] inline double high(Two a) noexcept
{
  return a.hi;
}
[[nodiscard]] inline Two operator+(Two a, Two b) noexcept
{
  return {a.lo + b.lo, a.hi + b.hi};
}
[[nodiscard]] inline Two operator-(Two a, Two b) noexcept
{
  return {a.lo - b.lo, a.hi - b.hi};
}
[[nodiscard]] inline Two operator*(Two a, Two b) noexcept
{
  return {a.lo * b.lo, a.hi * b.hi};
}
[[nodiscard]] inline Two operator/(Two a, Two b) noexcept
{
  return {a.lo / b.lo, a.hi / b.hi};
}
[[nodiscard]] inline Two magnitude(Two a) noexcept
{
  return {std::abs(a.lo), std::abs(a.hi)};
}
[[nodiscard]] inline Two larger(Two a, Two b) noexcept
{
  return {a.lo > b.lo ? a.lo : b.lo, a.hi > b.hi ? a.hi : b.hi};
}
[[nodiscard]] inline Two smaller(Two a, Two b) noexcept
{
  return {a.lo < b.lo ? a.lo : b.lo, a.hi < b.hi ? a.hi : b.hi};
}
/// (lo, lo)
[[nodiscard]] inline Two low_twice(Two a) noexcept
{
  return {a.lo, a.lo};
}
/// (a.lo, b.lo) and (a.hi, b.hi)
[[nodiscard]] inline Two lows(Two a, Two b) noexcept
{
  return {a.lo, b.lo};
}
[[nodiscard]] inline Two highs(Two a, Two b) noexcept
{
  return {a.hi, b.hi};
}
/// a > b in both; false for a NaN
[[nodiscard]] inline bool both_above(Two a, Two b) noexcept
{
  return a.lo > b.lo && a.hi > b.hi;
}
/// a >= b or c >= d in one of the two
[[nodiscard]] inline bool any_reaches(Two a, Two b, Two c, Two d) noexcept
{
  return a.lo >= b.lo || a.hi >= b.hi || c.lo >= d.lo || c.hi >= d.hi;
}
#endif

/// One value per row of a node of `Size` rows.
template<int Size>
struct Lanes;

template<>
struct Lanes<1>
{
  using V = double;
  static V load(const double* p) noexcept { return *p; }
  static void store(double* p, V v) noexcept { *p = v; }
  static V all(double x) noexcept { return x; }
  static V mag(V v) noexcept { return std::abs(v); }
};
template<>
struct Lanes<2>
{
  using V = Two;
  static V load(const double* p) noexcept { return load2(p); }
  static void store(double* p, V v) noexcept { store2(p, v); }
  static V all(double x) noexcept { return twice(x); }
  static V mag(V v) noexcept { return magnitude(v); }
};

/// Values before the U columns of a node: see `NodeFactors`.
inline constexpr std::uint32_t k_head1 = 2;
inline constexpr std::uint32_t k_head2 = 6;

[[nodiscard]] constexpr std::uint32_t even(std::uint32_t n) noexcept
{
  return (n + 1U) & ~1U;
}

/// Entries of A, L and U in one window of the schedule: about half a
/// megabyte of values and indices, a private cache of today's cores.
inline constexpr std::int64_t k_window = 40000;
/// A hash of shapes: only a sort key, equal shapes come together.
[[nodiscard]] inline std::uint64_t hash_in(std::uint64_t h, Index v) noexcept
{
  return (h ^ static_cast<std::uint64_t>(v)) * 0x9e3779b97f4a7c15ULL;
}

/// A node of one level: its size, length and shape, then its row.
struct LevelEntry
{
  std::uint64_t key {0};
  Index id {0};

  auto operator<=>(const LevelEntry&) const = default;
};

/// The nodes [first, last) by (level(id), key(id), id), appended to
/// `out`; `start` is scratch.  The levels are below last - first.
template<class Level, class Key>
void sort_window(Index first,
                 Index last,
                 const Level& level,
                 const Key& key,
                 IndexVector<Index>& start,
                 IndexVector<LevelEntry>& out)
{
  Index levels = 0;
  for (Index id = first; id < last; ++id) {
    levels = std::max(levels, level(id) + 1);
  }
  start.assign(levels + 1, 0);
  for (Index id = first; id < last; ++id) {
    ++start[level(id) + 1];
  }
  const Index base = out.size();
  start[0] = base;
  for (Index l = 0; l < levels; ++l) {
    start[l + 1] += start[l];
  }
  out.resize(base + (last - first));
  for (Index id = first; id < last; ++id) {
    out[start[level(id)]++] = {.key = key(id), .id = id};
  }
  // start[l] is now the end of level l
  for (Index l = 0, at = base; l < levels; ++l) {
    std::sort(out.begin() + at, out.begin() + start[l]);
    at = start[l];
  }
}

}  // namespace gtlu::detail::node_kernels
