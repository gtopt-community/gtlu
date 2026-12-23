// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_nodes.cpp
 * @brief     The fixed-pivot factor and the solves on a flat schedule of
 *            one- and two-row nodes (see sparse_lu_nodes.hpp)
 * @date      Wed Dec 23 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "sparse_lu_nodes.hpp"

#ifdef __SSE2__
#  include <emmintrin.h>
#endif

namespace gtlu::detail
{

namespace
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
constexpr std::uint32_t k_head1 = 2;
constexpr std::uint32_t k_head2 = 6;

[[nodiscard]] constexpr std::uint32_t even(std::uint32_t n) noexcept
{
  return (n + 1U) & ~1U;
}

/// Entries of A, L and U in one window of the schedule: about half a
/// megabyte of values and indices, a private cache of today's cores.
constexpr std::int64_t k_window = 40000;
/// A plan needs one row in four in a node of two: n / 8 pairs.  Below that
/// (chains, bands, scattered patterns) it gains little in the solves and
/// loses in the factor.
constexpr std::int64_t k_min_pairs = 8;
/// Most update positions per entry of L + U: above it (a factor with a
/// large dense part) the position list would outgrow the factor, and there
/// is no plan.
constexpr std::int64_t k_max_targets_per_entry = 16;

[[nodiscard]] Index length(const IndexVector<Index>& ptr, Index i) noexcept
{
  return ptr[i + 1] - ptr[i];
}

/// Rows i and i + 1 are one node of two rows (sorted or ordered rows).
[[nodiscard]] bool two_rows(const BuiltinRows& s, Index i, Index n) noexcept
{
  if (i + 1 >= n) {
    return false;
  }
  const Index left = length(s.l_ptr, i);
  const Index right = length(s.u_ptr, i + 1);
  if (length(s.l_ptr, i + 1) != left + 1 || length(s.u_ptr, i) != right + 1) {
    return false;
  }
  const Index* l0 = s.l_col.data() + s.l_ptr[i];
  const Index* l1 = s.l_col.data() + s.l_ptr[i + 1];
  const Index* u0 = s.u_col.data() + s.u_ptr[i];
  const Index* u1 = s.u_col.data() + s.u_ptr[i + 1];
  if (l1[left] != i || !std::equal(l0, l0 + left, l1)) {
    return false;
  }
  // i + 1 first (sorted) or last (`order_node_rows`)
  return (u0[0] == i + 1 && std::equal(u1, u1 + right, u0 + 1))
      || (u0[right] == i + 1 && std::equal(u1, u1 + right, u0));
}

/// The nodes greedily from the first row: fn(row, size).
template<class Fn>
void for_each_node(const BuiltinRows& s, Index n, const Fn& fn)
{
  for (Index i = 0; i < n;) {
    const Index size = two_rows(s, i, n) ? 2 : 1;
    fn(i, size);
    i += size;
  }
}

/// A hash of shapes: only a sort key, equal shapes come together.
[[nodiscard]] std::uint64_t hash_in(std::uint64_t h, Index v) noexcept
{
  return (h ^ static_cast<std::uint64_t>(v)) * 0x9e3779b97f4a7c15ULL;
}

/// a node under construction, by natural order
struct Draft
{
  LuNode node {};
  /// levels of the forward and the backward sweep inside its window
  Index level {0};
  Index u_level {0};
  std::uint64_t shape {0};
};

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

void add_run(IndexVector<NodeRun>& runs, const LuNode& nd, std::uint16_t len)
{
  if (runs.empty() || runs.back().len != len || runs.back().size != nd.size) {
    runs.push_back({.count = 0, .len = len, .size = nd.size});
  }
  ++runs.back().count;
}

}  // namespace

void order_node_rows(BuiltinRows& s)
{
  const Index n = s.l_ptr.size() - 1;
  for_each_node(s,
                n,
                [&s](Index i, Index size)
                {
                  if (size == 2) {
                    Index* u = s.u_col.data() + s.u_ptr[i];
                    if (u[0] == i + 1) {
                      std::rotate(u, u + 1, u + length(s.u_ptr, i));
                    }
                  }
                });
}

bool build_node_plan(const BuiltinRows& s, Index n, NodePlan& p)
{
  constexpr Index max_len = std::numeric_limits<std::uint16_t>::max() / 2;
  p = NodePlan {};
  Index paired = 0;
  for_each_node(s, n, [&paired](Index, Index size) { paired += size - 1; });
  if (k_min_pairs * paired < n) {
    return false;
  }
  p.n = n;
  const Index* l_ptr = s.l_ptr.data();
  const Index* l_col = s.l_col.data();
  const Index* u_ptr = s.u_ptr.data();
  const Index* u_col = s.u_col.data();
  const Index* a_ptr = s.a_ptr.data();
  // ---- nodes, levels, shapes ----
  IndexVector<Draft> draft;
  draft.reserve(n);
  IndexVector<Index> node_of(n);
  /// the first node of every window, and the end
  IndexVector<Index> windows {0};
  std::int64_t in_window = 0;
  std::int64_t targets = 0;
  std::int64_t entries = 0;
  std::int64_t sources = 0;
  std::int64_t l_cols = 0;
  std::int64_t u_cols = 0;
  bool fits = true;
  for_each_node(
      s,
      n,
      [&](Index i, Index size)
      {
        const Index id = draft.size();
        const Index left = l_ptr[i + 1] - l_ptr[i];
        const Index right = u_ptr[i + size] - u_ptr[i + size - 1];
        const Index a_all = a_ptr[i + size] - a_ptr[i];
        fits = fits && left + right + size <= max_len && a_all <= max_len;
        Draft d;
        d.node.row = i;
        d.node.left = static_cast<std::uint16_t>(left);
        d.node.right = static_cast<std::uint16_t>(right);
        d.node.size = static_cast<std::uint16_t>(size);
        d.shape = hash_in(hash_in(0, right), a_all);
        Index items = 0;
        for (Index q = l_ptr[i]; q < l_ptr[i + 1]; ++items) {
          const Index k = l_col[q];
          const Index from = node_of[k];
          const auto& src = draft[from];
          const bool both = src.node.size == 2 && src.node.row == k;
          if (from >= windows.back()) {
            d.level = std::max(d.level, src.level + 1);
          }
          d.shape = hash_in(
              d.shape,
              (Index {src.node.right} * 4) + src.node.size + (both ? 1 : 0));
          targets += src.node.right;
          q += both ? 2 : 1;  // the first row's U holds the second column
        }
        d.node.items = static_cast<std::uint16_t>(items);
        sources += items;
        l_cols += left;
        u_cols += right;
        const auto own =
            static_cast<std::int64_t>(size) * (left + right + size);
        entries += own;
        for (Index r = 0; r < size; ++r) {
          node_of[i + r] = id;
        }
        draft.push_back(d);
        in_window += own + a_all;
        if (in_window >= k_window) {
          in_window = 0;
          windows.push_back(id + 1);
        }
      });
  if (!fits || targets > k_max_targets_per_entry * entries
      || 4 * entries > std::numeric_limits<Index>::max())
  {
    return false;
  }
  const Index count = draft.size();
  if (windows.back() != count) {
    windows.push_back(count);
  }
  // ---- the two orders ----
  IndexVector<LevelEntry> order;
  IndexVector<LevelEntry> back;
  IndexVector<Index> start;
  order.reserve(count);
  back.reserve(count);
  for (Index w = windows.size() - 1; w-- > 0;) {
    const Index end = windows[w + 1];
    for (Index id = end; id-- > windows[w];) {
      auto& d = draft[id];
      const Index last = d.node.row + d.node.size;
      for (Index q = u_ptr[last - 1]; q < u_ptr[last]; ++q) {
        if (const Index from = node_of[u_col[q]]; from < end) {
          d.u_level = std::max(d.u_level, draft[from].u_level + 1);
        }
      }
    }
    sort_window(
        windows[w],
        end,
        [&draft](Index id) { return draft[id].u_level; },
        [&draft](Index id)
        {
          const auto& nd = draft[id].node;
          return (std::uint64_t {nd.size} << 16U) | nd.right;
        },
        start,
        back);
  }
  for (Index w = 0; w + 1 < windows.size(); ++w) {
    sort_window(
        windows[w],
        windows[w + 1],
        [&draft](Index id) { return draft[id].level; },
        [&draft](Index id)
        {
          const auto& d = draft[id];
          return (std::uint64_t {d.node.size - 1U} << 63U)
              | (std::uint64_t {d.node.left} << 47U) | (d.shape >> 17U);
        },
        start,
        order);
  }
  p.nodes.resize(count);
  p.natural.resize(count);
  p.a_len.resize(n);
  p.a_pos.resize(a_ptr[n]);
  p.a_col.resize(a_ptr[n]);
  p.a_tgt.resize(a_ptr[n]);
  p.sources.resize(static_cast<Index>(sources));
  p.tgt.resize(static_cast<Index>(targets));
  p.l_row.reserve(count);
  p.l_col.resize(static_cast<Index>(l_cols));
  p.u_row.resize(count);
  p.u_col.resize(static_cast<Index>(u_cols));
  // ---- U, in the order of the backward sweep ----
  std::uint32_t u_off = 0;
  Index u_at = 0;
  for (Index t = 0; t < count; ++t) {
    auto& nd = draft[back[t].id].node;
    nd.u_off = u_off;
    nd.u_at = u_at;
    u_off += nd.size == 2 ? k_head2 + (2U * nd.right)
                          : even(k_head1 + std::uint32_t {nd.right});
    p.u_row[t] = nd.row;
    add_run(p.u_runs, nd, nd.right);
    std::copy_n(
        u_col + u_ptr[nd.row + nd.size - 1], nd.right, p.u_col.data() + u_at);
    u_at += nd.right;
  }
  p.u_size = u_off;
  // ---- L and the elimination, in the order of the forward sweep ----
  IndexVector<std::uint16_t> at(n, 0);
  std::uint32_t l_off = 0;
  Index l_at = 0;
  Index longest = 0;
  auto* a_len = p.a_len.data();
  auto* a_pos = p.a_pos.data();
  auto* a_col = p.a_col.data();
  auto* a_tgt = p.a_tgt.data();
  auto* source = p.sources.data();
  auto* tgt = p.tgt.data();
  for (Index t = 0; t < count; ++t) {
    const Index id = order[t].id;
    auto& nd = draft[id].node;
    const Index i = nd.row;
    const Index end = i + nd.size;
    nd.l_off = l_off;
    nd.l_at = l_at;
    l_off += nd.size == 2 ? (2U * nd.left) + 2U : even(nd.left);
    p.natural[id] = t;
    p.nodes[t] = nd;
    if (nd.size == 2 || nd.left > 0) {
      p.l_row.push_back(i);
      add_run(p.l_runs, nd, nd.left);
    }
    // positions of the columns in the work buffer
    std::uint16_t pos = 0;
    const auto place = [&at, &pos, &nd](Index j)
    {
      at[j] = pos;
      pos = static_cast<std::uint16_t>(pos + nd.size);
    };
    for (Index q = l_ptr[i]; q < l_ptr[i + 1]; ++q) {
      p.l_col[l_at++] = l_col[q];
      place(l_col[q]);
    }
    for (Index r = i; r < end; ++r) {
      place(r);
    }
    for (Index q = u_ptr[end - 1]; q < u_ptr[end]; ++q) {
      place(u_col[q]);
    }
    longest = std::max(longest, Index {pos});
    for (Index r = i; r < end; ++r) {
      *a_len++ = static_cast<std::uint16_t>(a_ptr[r + 1] - a_ptr[r]);
      for (Index q = a_ptr[r]; q < a_ptr[r + 1]; ++q) {
        const Index j = s.a_col[q];
        *a_pos++ = s.a_pos[q];
        *a_col++ = j;
        *a_tgt++ = static_cast<std::uint16_t>(at[j] + (r - i));
      }
    }
    for (Index q = l_ptr[i]; q < l_ptr[i + 1];) {
      const Index k = l_col[q];
      const auto& src = draft[node_of[k]].node;
      const bool both = src.size == 2 && src.row == k;
      const auto part = src.size == 2 ? SourceKind::second : SourceKind::single;
      *source++ = {
          .u_off = src.u_off,
          .right = src.right,
          .kind = both ? SourceKind::pair : part,
      };
      const Index* c = u_col + u_ptr[src.row + src.size - 1];
      for (Index m = 0; m < Index {src.right}; ++m) {
        *tgt++ = at[c[m]];
      }
      q += both ? 2 : 1;
    }
  }
  p.l_size = l_off;
  p.work = even(static_cast<std::uint32_t>(longest));
  return true;
}

void create_node_factors(const NodePlan& p, NodeFactors& f)
{
  f.l.assign(static_cast<Index>(p.l_size), 0.0);
  f.u.assign(static_cast<Index>(p.u_size), 0.0);
  f.w.assign(static_cast<Index>(p.work), 0.0);
}

// --------------------------------------------------------------------
// factor
// --------------------------------------------------------------------
namespace
{

/// The cursors of a factor through the lists of its plan.
struct FactorCursor
{
  const std::uint16_t* a_len;
  const Index* a_pos;
  const Index* a_col;
  const std::uint16_t* a_tgt;
  const LuSource* source;
  const std::uint16_t* tgt;
};

/// One node's rows of A in a work buffer, and max_j |a_ij| per row.
struct Loaded
{
  double* w {nullptr};
  std::array<double, 2> a_row {0.0, 0.0};
};

template<bool Scaled>
inline void load_node(const LuNode& nd,
                      FactorCursor& c,
                      const double* values,
                      const double* rs,
                      const double* cs,
                      Loaded& out) noexcept
{
  double* w = out.w;
  const int len = (nd.left + nd.right + nd.size) * nd.size;
  for (int k = 0; k < len; k += 2) {
    store2(w + k, twice(0.0));
  }
  for (int r = 0; r < int {nd.size}; ++r) {
    const int m = *c.a_len++;
    const auto value = [&](int k) noexcept
    {
      const double v = values[c.a_pos[k]];
      return Scaled ? v * (rs[nd.row + r] * cs[c.a_col[k]]) : v;
    };
    Two big = twice(0.0);
    int k = 0;
    for (; k + 1 < m; k += 2) {
      const double v0 = value(k);
      const double v1 = value(k + 1);
      w[c.a_tgt[k]] = v0;
      w[c.a_tgt[k + 1]] = v1;
      big = larger(magnitude(make2(v0, v1)), big);
    }
    double a_row = std::max(low(big), high(big));
    if (k < m) {
      const double v = value(k);
      w[c.a_tgt[k]] = v;
      a_row = std::max(a_row, std::abs(v));
    }
    c.a_pos += m;
    c.a_col += m;
    c.a_tgt += m;
    out.a_row[static_cast<std::size_t>(r)] = a_row;
  }
}

/// The elimination of a node of `Size` rows by its sources.  Returns the
/// bound, per row, of the partial sums of its pivot beyond |a_ii|:
/// sum_k |l_ik| max_j |u_kj|.  A NaN or an infinite multiplier makes it
/// NaN or infinite.
template<int Size>
[[nodiscard]] inline Lanes<Size>::V eliminate(const LuNode& nd,
                                              FactorCursor& c,
                                              double* w,
                                              double* l,
                                              const double* u_all) noexcept
{
  using S = Lanes<Size>;
  auto bound = S::all(0.0);
  double* const row = w;
  const LuSource* const end = c.source + nd.items;
  const std::uint16_t* t = c.tgt;
  for (const LuSource* src = c.source; src != end; ++src) {
    const double* u = u_all + src->u_off;
    const int m = src->right;
    switch (src->kind) {
      case SourceKind::single: {
        const auto li = S::load(w) / S::all(u[0]);
        S::store(l, li);
        bound = bound + (S::mag(li) * S::all(u[1]));
        u += k_head1;
        for (int k = 0; k < m; ++k) {
          double* x = row + t[k];
          S::store(x, S::load(x) - (li * S::all(u[k])));
        }
        w += Size;
        l += Size;
        break;
      }
      case SourceKind::second: {
        const auto li = S::load(w) / S::all(u[1]);
        S::store(l, li);
        bound = bound + (S::mag(li) * S::all(u[5]));
        u += k_head2 + 1;
        for (std::ptrdiff_t k = 0; k < m; ++k) {
          double* x = row + t[k];
          S::store(x, S::load(x) - (li * S::all(u[2 * k])));
        }
        w += Size;
        l += Size;
        break;
      }
      case SourceKind::pair: {
        const auto l0 = S::load(w) / S::all(u[0]);
        const auto l1 =
            (S::load(w + Size) - (l0 * S::all(u[2]))) / S::all(u[1]);
        S::store(l, l0);
        S::store(l + Size, l1);
        bound =
            bound + (S::mag(l0) * S::all(u[4])) + (S::mag(l1) * S::all(u[5]));
        u += k_head2;
        for (std::ptrdiff_t k = 0; k < m; ++k) {
          double* x = row + t[k];
          S::store(x,
                   (S::load(x) - (l0 * S::all(u[2 * k])))
                       - (l1 * S::all(u[(2 * k) + 1])));
        }
        w += std::ptrdiff_t {2} * Size;
        l += std::ptrdiff_t {2} * Size;
        break;
      }
    }
    t += m;
  }
  c.source = end;
  c.tgt = t;
  return bound;
}

/// The factor record with the ties of a sweep by ascending rows: the
/// first row of the largest value.
struct GrowthSearch
{
  NodeGrowth g {};

  /// `u_row` includes the diagonal
  void add(Index i, double a_row, double u_row) noexcept
  {
    g.a_max = a_row > g.a_max ? a_row : g.a_max;
    if (u_row >= g.u_max && (u_row > g.u_max || i < g.u_arg)) {
      g.u_max = u_row;
      g.u_arg = i;
    }
    // u_row / a_row >= row_max (1 - 4 eps) decides whether to divide
    if (a_row > 0.0 && u_row >= g.row_max * a_row * k_below) {
      const double r = u_row / a_row;
      if (r > g.row_max || (r == g.row_max && i < g.row_arg)) {
        g.row_max = r;
        g.row_arg = i;
      }
    }
  }

  /// rows i and i + 1
  void add(Index i, Two a_row, Two u_row) noexcept
  {
    if (any_reaches(u_row,
                    twice(g.u_max),
                    u_row,
                    twice(g.row_max) * a_row * twice(k_below)))
    {
      add(i, low(a_row), low(u_row));
      add(i + 1, high(a_row), high(u_row));
      return;
    }
    g.a_max = std::max({g.a_max, low(a_row), high(a_row)});
  }

  static constexpr double k_below =
      1.0 - (4.0 * std::numeric_limits<double>::epsilon());
};

/// The tests of `factor_row` on a finite row, |d| > tol scale and |d| >
/// c eps magnitude_bound, false also for a NaN: `larger` returns its
/// second operand then.
[[nodiscard]] inline bool pivot_ok(Two ad,
                                   Two scale,
                                   double tol,
                                   Two magnitude_bound) noexcept
{
  return both_above(ad,
                    larger(twice(tol) * scale,
                           twice(k_pivot_roundoff) * magnitude_bound))
      && both_above(twice(std::numeric_limits<double>::infinity()), ad);
}

template<bool Scaled>
[[nodiscard]] bool factor_nodes(const NodePlan& p,
                                NodeFactors& f,
                                const double* values,
                                const double* rs,
                                const double* cs,
                                double tol,
                                NodeGrowth& growth) noexcept
{
  FactorCursor c {
      .a_len = p.a_len.data(),
      .a_pos = p.a_pos.data(),
      .a_col = p.a_col.data(),
      .a_tgt = p.a_tgt.data(),
      .source = p.sources.data(),
      .tgt = p.tgt.data(),
  };
  double* const l_all = f.l.data();
  double* const u_all = f.u.data();
  GrowthSearch track;
  Loaded in {.w = f.w.data()};
  // x - x is NaN exactly for a NaN or an infinite x: one sum over every
  // entry of U decides at the end
  Two bad = twice(0.0);
  double bad1 = 0.0;
  for (const LuNode& nd : p.nodes) {
    load_node<Scaled>(nd, c, values, rs, cs, in);
    double* l = l_all + nd.l_off;
    double* u = u_all + nd.u_off;
    const int m = nd.right;
    if (nd.size == 1) {
      const double a_ii = std::abs(in.w[nd.left]);
      const double bound = eliminate<1>(nd, c, in.w, l, u_all) + a_ii;
      const double* w = in.w + nd.left;
      const double d = *w++;
      double big = 0.0;
      for (int k = 0; k < m; ++k) {
        const double x = w[k];
        const double ax = std::abs(x);
        u[k_head1 + k] = x;
        big = ax > big ? ax : big;
        bad1 += x - x;  // NOLINT(misc-redundant-expression): NaN if not finite
      }
      u[0] = d;
      u[1] = big;
      const double ad = std::abs(d);
      if (!pivot_ok(
              twice(ad), twice(std::max(in.a_row[0], big)), tol, twice(bound)))
      {
        return false;
      }
      track.add(nd.row, in.a_row[0], std::max(ad, big));
      continue;
    }
    const double* w = in.w + (2 * std::ptrdiff_t {nd.left});
    const double a_00 = std::abs(w[0]);
    const double a_11 = std::abs(w[3]);
    const Two bound = eliminate<2>(nd, c, in.w, l, u_all);
    const double d0 = w[0];
    const double u01 = w[2];
    const double l10 = w[1] / d0;
    const double d1 = w[3] - (l10 * u01);
    const double cross = std::abs(l10 * u01);
    l[2 * std::ptrdiff_t {nd.left}] = l10;
    w += 4;
    const Two m10 = make2(0.0, l10);
    Two big = make2(std::abs(u01), 0.0);
    for (int k = 0; k < m; ++k) {
      const Two x = load2(w + (2 * std::ptrdiff_t {k}));
      const Two y = x - (m10 * low_twice(x));
      store2(u + k_head2 + (2 * std::ptrdiff_t {k}), y);
      big = larger(magnitude(y), big);
      bad = bad + (y - y);
    }
    bad1 += u01 - u01;  // NOLINT(misc-redundant-expression): as above
    const Two d = make2(d0, d1);
    const Two ad = magnitude(d);
    const Two a_row = make2(in.a_row[0], in.a_row[1]);
    store2(u, d);
    u[2] = u01;
    store2(u + 4, big);
    // l10 not finite: d1 or the bound is not finite
    if (!pivot_ok(
            ad, larger(a_row, big), tol, bound + make2(a_00, a_11 + cross)))
    {
      return false;
    }
    track.add(nd.row, a_row, larger(ad, big));
  }
  growth = track.g;
  return low(bad) + high(bad) + bad1 == 0.0;
}

}  // namespace

bool node_factor(const NodePlan& p,
                 NodeFactors& f,
                 const double* values,
                 const double* rs,
                 const double* cs,
                 double tol,
                 NodeGrowth& growth) noexcept
{
  growth = NodeGrowth {};
  return rs != nullptr ? factor_nodes<true>(p, f, values, rs, cs, tol, growth)
                       : factor_nodes<false>(p, f, values, rs, cs, tol, growth);
}

// --------------------------------------------------------------------
// solves
// --------------------------------------------------------------------
namespace
{

/// acc - v_1 b[c_1] - v_2 b[c_2] ...: `Len` terms, or `len` when Len < 0.
template<int Len>
[[nodiscard]] inline double minus_dot1(double acc,
                                       const double* v,
                                       const Index* c,
                                       const double* b,
                                       int len) noexcept
{
  const int m = Len < 0 ? len : Len;
  for (int k = 0; k < m; ++k) {
    acc -= v[k] * b[c[k]];
  }
  return acc;
}
template<int Len>
[[nodiscard]] inline Two minus_dot2(
    Two acc, const double* v, const Index* c, const double* b, int len) noexcept
{
  const int m = Len < 0 ? len : Len;
  for (int k = 0; k < m; ++k) {
    acc = acc - (load2(v + (2 * std::ptrdiff_t {k})) * twice(b[c[k]]));
  }
  return acc;
}

/// The cursors of a sweep.
struct SweepCursor
{
  const double* v;
  const Index* col;
  const Index* row;
};

struct Forward
{
  template<int Len, int Size>
  static void run(SweepCursor& s, double* b, Index count, int len) noexcept
  {
    const int m = Len < 0 ? len : Len;
    const auto step = static_cast<std::ptrdiff_t>(
        Size == 2 ? (2U * static_cast<std::uint32_t>(m)) + 2U
                  : even(static_cast<std::uint32_t>(m)));
    for (Index t = 0; t < count; ++t) {
      double* x = b + *s.row++;
      if constexpr (Size == 1) {
        *x = minus_dot1<Len>(*x, s.v, s.col, b, m);
      } else {
        const Two y = minus_dot2<Len>(load2(x), s.v, s.col, b, m);
        x[0] = low(y);
        x[1] = high(y) - (s.v[2 * std::ptrdiff_t {m}] * low(y));
      }
      s.v += step;
      s.col += m;
    }
  }
};

struct Backward
{
  template<int Len, int Size>
  static void run(SweepCursor& s, double* b, Index count, int len) noexcept
  {
    const int m = Len < 0 ? len : Len;
    const auto step = static_cast<std::ptrdiff_t>(
        Size == 2 ? k_head2 + (2U * static_cast<std::uint32_t>(m))
                  : even(k_head1 + static_cast<std::uint32_t>(m)));
    for (Index t = 0; t < count; ++t) {
      double* x = b + *s.row++;
      const double* v = s.v;
      if constexpr (Size == 1) {
        *x = minus_dot1<Len>(*x, v + k_head1, s.col, b, m) / v[0];
      } else {
        const Two y =
            minus_dot2<Len>(make2(x[0], x[1]), v + k_head2, s.col, b, m);
        const double x1 = high(y) / v[1];
        x[1] = x1;
        x[0] = (low(y) - (v[2] * x1)) / v[0];
      }
      s.v += step;
      s.col += m;
    }
  }
};

/// One run with the length as a constant where rows are short.
template<class Sweep, int Size>
inline void sweep_run(SweepCursor& s, double* b, const NodeRun& r) noexcept
{
  switch (r.len) {
    case 0:
      return Sweep::template run<0, Size>(s, b, r.count, 0);
    case 1:
      return Sweep::template run<1, Size>(s, b, r.count, 1);
    case 2:
      return Sweep::template run<2, Size>(s, b, r.count, 2);
    case 3:
      return Sweep::template run<3, Size>(s, b, r.count, 3);
    case 4:
      return Sweep::template run<4, Size>(s, b, r.count, 4);
    case 5:
      return Sweep::template run<5, Size>(s, b, r.count, 5);
    case 6:
      return Sweep::template run<6, Size>(s, b, r.count, 6);
    default:
      return Sweep::template run<-1, Size>(s, b, r.count, r.len);
  }
}

template<class Sweep>
void sweep(const IndexVector<NodeRun>& runs, SweepCursor s, double* b) noexcept
{
  for (const NodeRun& r : runs) {
    if (r.size == 2) {
      sweep_run<Sweep, 2>(s, b, r);
    } else {
      sweep_run<Sweep, 1>(s, b, r);
    }
  }
}

}  // namespace

void node_solve(const NodePlan& p, const NodeFactors& f, double* b) noexcept
{
  sweep<Forward>(p.l_runs,
                 {
                     .v = f.l.data(),
                     .col = p.l_col.data(),
                     .row = p.l_row.data(),
                 },
                 b);
  sweep<Backward>(p.u_runs,
                  {
                      .v = f.u.data(),
                      .col = p.u_col.data(),
                      .row = p.u_row.data(),
                  },
                  b);
}

namespace
{

/// `Lane` columns of the block at `x` (row stride `kb`): acc_r = x_r -
/// sum_k v_{Size k + r} w[c_k] for the rows r of a node, in registers.
template<int Lane, int Size>
inline void block_minus_dot(std::array<std::array<double, Lane>, Size>& acc,
                            const double* v,
                            const Index* c,
                            const double* w,
                            std::ptrdiff_t kb,
                            int len) noexcept
{
  for (int k = 0; k < len; ++k) {
    const double* wc = w + (c[k] * kb);
    for (int r = 0; r < Size; ++r) {
      const double f = v[(Size * k) + r];
      for (int j = 0; j < Lane; ++j) {
        acc[r][j] -= f * wc[j];
      }
    }
  }
}

template<int Lane, int Size>
[[nodiscard]] inline std::array<std::array<double, Lane>, Size> block_rows(
    const double* x, std::ptrdiff_t kb) noexcept
{
  // filled below; zeroes first would cost a store per value
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  std::array<std::array<double, Lane>, Size> acc;
  for (int r = 0; r < Size; ++r) {
    std::copy_n(x + (r * kb), Lane, acc[r].data());
  }
  return acc;
}

template<int KB, int Size>
void block_forward(SweepCursor& s, double* w, const NodeRun& run) noexcept
{
  constexpr int lane = std::min(KB, 8);
  const int m = run.len;
  const auto step = static_cast<std::ptrdiff_t>(Size == 2 ? (2U * run.len) + 2U
                                                          : even(run.len));
  for (Index t = 0; t < run.count; ++t) {
    double* x = w + (std::ptrdiff_t {*s.row++} * KB);
    for (int at = 0; at < KB; at += lane) {
      auto acc = block_rows<lane, Size>(x + at, KB);
      block_minus_dot<lane, Size>(acc, s.v, s.col, w + at, KB, m);
      if constexpr (Size == 2) {
        const double l10 = s.v[2 * std::ptrdiff_t {m}];
        for (int j = 0; j < lane; ++j) {
          acc[1][j] -= l10 * acc[0][j];
        }
      }
      for (int r = 0; r < Size; ++r) {
        std::copy_n(acc[r].data(), lane, x + at + (std::ptrdiff_t {r} * KB));
      }
    }
    s.v += step;
    s.col += m;
  }
}

template<int KB, int Size>
void block_backward(SweepCursor& s, double* w, const NodeRun& run) noexcept
{
  constexpr int lane = std::min(KB, 8);
  constexpr std::uint32_t head = Size == 2 ? k_head2 : k_head1;
  const int m = run.len;
  const auto step = static_cast<std::ptrdiff_t>(
      Size == 2 ? head + (2U * run.len) : even(head + run.len));
  for (Index t = 0; t < run.count; ++t) {
    double* x = w + (std::ptrdiff_t {*s.row++} * KB);
    const double* v = s.v;
    for (int at = 0; at < KB; at += lane) {
      auto acc = block_rows<lane, Size>(x + at, KB);
      block_minus_dot<lane, Size>(acc, v + head, s.col, w + at, KB, m);
      if constexpr (Size == 2) {
        for (int j = 0; j < lane; ++j) {
          acc[1][j] /= v[1];
          acc[0][j] = (acc[0][j] - (v[2] * acc[1][j])) / v[0];
        }
      } else {
        for (int j = 0; j < lane; ++j) {
          acc[0][j] /= v[0];
        }
      }
      for (int r = 0; r < Size; ++r) {
        std::copy_n(acc[r].data(), lane, x + at + (std::ptrdiff_t {r} * KB));
      }
    }
    s.v += step;
    s.col += m;
  }
}

template<int KB>
void forward_block(const NodePlan& p, const NodeFactors& f, double* w) noexcept
{
  SweepCursor lower {
      .v = f.l.data(),
      .col = p.l_col.data(),
      .row = p.l_row.data(),
  };
  for (const NodeRun& r : p.l_runs) {
    r.size == 2 ? block_forward<KB, 2>(lower, w, r)
                : block_forward<KB, 1>(lower, w, r);
  }
}

template<int KB>
void backward_block(const NodePlan& p, const NodeFactors& f, double* w) noexcept
{
  SweepCursor upper {
      .v = f.u.data(),
      .col = p.u_col.data(),
      .row = p.u_row.data(),
  };
  for (const NodeRun& r : p.u_runs) {
    r.size == 2 ? block_backward<KB, 2>(upper, w, r)
                : block_backward<KB, 1>(upper, w, r);
  }
}

}  // namespace

void node_backward_block(const NodePlan& p,
                         const NodeFactors& f,
                         double* w,
                         Index width) noexcept
{
  switch (width) {
    case 1:
      backward_block<1>(p, f, w);
      return;
    case 2:
      backward_block<2>(p, f, w);
      return;
    case 4:
      backward_block<4>(p, f, w);
      return;
    case 8:
      backward_block<8>(p, f, w);
      return;
    case 16:
      backward_block<16>(p, f, w);
      return;
    default:
      backward_block<32>(p, f, w);
      return;
  }
}

void node_solve_block(const NodePlan& p,
                      const NodeFactors& f,
                      double* w,
                      Index width) noexcept
{
  switch (width) {
    case 2:
      forward_block<2>(p, f, w);
      break;
    case 4:
      forward_block<4>(p, f, w);
      break;
    case 8:
      forward_block<8>(p, f, w);
      break;
    case 16:
      forward_block<16>(p, f, w);
      break;
    default:
      forward_block<32>(p, f, w);
      break;
  }
  node_backward_block(p, f, w, width);
}

void node_solve_transpose(const NodePlan& p,
                          const NodeFactors& f,
                          double* b) noexcept
{
  // by ascending, then descending rows: the updates of one unknown come
  // in the order of `solve_rows_transpose`
  const LuNode* nodes = p.nodes.data();
  for (const Index id : p.natural) {
    const LuNode& nd = nodes[id];
    const double* u = f.u.data() + nd.u_off;
    const Index* c = p.u_col.data() + nd.u_at;
    double* x = b + nd.row;
    const int m = nd.right;
    if (nd.size == 1) {
      const double y = x[0] / u[0];
      x[0] = y;
      if (y != 0.0) {
        for (int k = 0; k < m; ++k) {
          b[c[k]] -= u[k_head1 + k] * y;
        }
      }
      continue;
    }
    const double y0 = x[0] / u[0];
    const double y1 = (x[1] - (u[2] * y0)) / u[1];
    x[0] = y0;
    x[1] = y1;
    if (y0 != 0.0 || y1 != 0.0) {
      u += k_head2;
      for (std::ptrdiff_t k = 0; k < m; ++k) {
        b[c[k]] = (b[c[k]] - (u[2 * k] * y0)) - (u[(2 * k) + 1] * y1);
      }
    }
  }
  for (Index t = p.natural.size(); t-- > 0;) {
    const LuNode& nd = nodes[p.natural[t]];
    const double* l = f.l.data() + nd.l_off;
    const Index* c = p.l_col.data() + nd.l_at;
    double* x = b + nd.row;
    const int m = nd.left;
    if (nd.size == 1) {
      const double y = x[0];
      if (y != 0.0) {
        for (int k = 0; k < m; ++k) {
          b[c[k]] -= l[k] * y;
        }
      }
      continue;
    }
    const double x1 = x[1];
    const double x0 = x[0] - (l[2 * std::ptrdiff_t {m}] * x1);
    x[0] = x0;
    if (x0 != 0.0 || x1 != 0.0) {
      for (std::ptrdiff_t k = 0; k < m; ++k) {
        b[c[k]] = (b[c[k]] - (l[(2 * k) + 1] * x1)) - (l[2 * k] * x0);
      }
    }
  }
}

void copy_node_rows(const NodePlan& p,
                    const NodeFactors& f,
                    const BuiltinRows& s,
                    double* l,
                    double* u,
                    double* d) noexcept
{
  for (const LuNode& nd : p.nodes) {
    const double* fl = f.l.data() + nd.l_off;
    const double* fu = f.u.data() + nd.u_off;
    const std::ptrdiff_t size = nd.size;
    const std::ptrdiff_t head = nd.size == 2 ? k_head2 : k_head1;
    for (std::ptrdiff_t r = 0; r < size; ++r) {
      const Index i = nd.row + static_cast<Index>(r);
      double* li = l + s.l_ptr[i];
      double* ui = u + s.u_ptr[i];
      for (std::ptrdiff_t k = 0; k < std::ptrdiff_t {nd.left}; ++k) {
        li[k] = fl[(size * k) + r];
      }
      for (std::ptrdiff_t k = 0; k < std::ptrdiff_t {nd.right}; ++k) {
        ui[k] = fu[head + (size * k) + r];
      }
      d[i] = fu[r];
      if (size == 2 && r == 0) {
        ui[nd.right] = fu[2];
      }
      if (r == 1) {
        li[nd.left] = fl[size * nd.left];
      }
    }
  }
}

void node_pivot_range(const NodePlan& p,
                      const NodeFactors& f,
                      double& lo,
                      double& hi) noexcept
{
  Two least = twice(std::numeric_limits<double>::infinity());
  Two most = twice(0.0);
  for (const LuNode& nd : p.nodes) {
    const double* u = f.u.data() + nd.u_off;
    const Two d = magnitude(nd.size == 2 ? load2(u) : twice(*u));
    least = smaller(d, least);
    most = larger(d, most);
  }
  lo = std::min(low(least), high(least));
  hi = std::max(low(most), high(most));
}

std::size_t node_plan_bytes(const NodePlan& p) noexcept
{
  return (p.nodes.capacity() * sizeof(LuNode))
      + (p.sources.capacity() * sizeof(LuSource))
      + ((p.l_runs.capacity() + p.u_runs.capacity()) * sizeof(NodeRun))
      + ((p.natural.capacity() + p.a_pos.capacity() + p.a_col.capacity()
          + p.l_row.capacity() + p.l_col.capacity() + p.u_row.capacity()
          + p.u_col.capacity())
         * sizeof(Index))
      + ((p.a_len.capacity() + p.a_tgt.capacity() + p.tgt.capacity())
         * sizeof(std::uint16_t));
}

std::size_t node_factor_bytes(const NodeFactors& f) noexcept
{
  return (f.l.capacity() + f.u.capacity() + f.w.capacity()) * sizeof(double);
}

}  // namespace gtlu::detail
