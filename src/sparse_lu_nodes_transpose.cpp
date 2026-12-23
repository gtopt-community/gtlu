// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_nodes_transpose.cpp
 * @brief     Transposed solves on the node factors: schedule and kernels
 * @date      Wed Dec 23 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The factors are stored by rows, so a transposed sweep that walks them
 * updates entry after entry of x in memory.  Here each unknown collects
 * its own terms in a register instead: the columns of L and U, by the
 * two unknowns of a node, as offsets into the values that the factor
 * already holds (nothing is copied after a factor).  The terms keep the
 * order of the row sweep, so the results are the same bits.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include "sparse_lu_nodes.hpp"

#include "sparse_lu_node_kernels.hpp"

namespace gtlu::detail
{

namespace
{

using namespace node_kernels;

/// Every item of a target has a source of one row, of two, or both occur.
enum class Mix : std::uint8_t
{
  singles,
  pairs,
  mixed,
};

/// The cursors of a sweep.
struct TransposeCursor
{
  const TransposeTarget* target;
  const TransposeItem* item;
};

/// a target under construction, by natural order
struct TargetDraft
{
  Index first {0};  ///< its first item in the drafts
  Index level {0};
  std::uint64_t shape {0};
  std::uint16_t items {0};
  Mix mix {Mix::singles};
};

/// `TransposeItem::row` of a source of one row, and back
[[nodiscard]] constexpr Index single(Index row) noexcept
{
  return -1 - row;
}
[[nodiscard]] Index source_row(const TransposeItem& it) noexcept
{
  return it.row < 0 ? single(it.row) : it.row;
}

/// The sweep U^T y = b (`Upper`) or L^T x = y: false when a node has more
/// items than its counter holds.
template<bool Upper>
[[nodiscard]] bool build_sweep(const NodePlan& p, TransposeSweep& s)
{
  const Index count = p.nodes.size();
  const Index* cols = Upper ? p.u_col.data() : p.l_col.data();
  // the stored zero that stands for an entry outside the pattern
  const std::uint32_t none = Upper ? p.u_size : p.l_size;
  IndexVector<Index> node_of(p.n, 0);
  IndexVector<std::uint8_t> second(p.n, 0);
  for (Index id = 0; id < count; ++id) {
    const LuNode& nd = p.nodes[p.natural[id]];
    node_of[nd.row] = id;
    if (nd.size == 2) {
      node_of[nd.row + 1] = id;
      second[nd.row + 1] = 1;
    }
  }
  // the sources in the order of the row sweep; fn(node, k, target, sub)
  const auto each = [&](const auto& fn)
  {
    for (Index t = 0; t < count; ++t) {
      const Index id = Upper ? t : count - 1 - t;
      const LuNode& nd = p.nodes[p.natural[id]];
      const Index* c = cols + (Upper ? nd.u_at : nd.l_at);
      const Index len = Upper ? nd.right : nd.left;
      for (Index k = 0; k < len; ++k) {
        fn(nd, k, node_of[c[k]], second[c[k]]);
      }
    }
  };
  // the items of every target: two entries of one source are one item
  IndexVector<Index> fill(count + 1, 0);
  IndexVector<Index> last(count, -1);
  each(
      [&](const LuNode& nd, Index /*k*/, Index to, std::uint8_t /*sub*/)
      {
        if (last[to] != nd.row) {
          last[to] = nd.row;
          ++fill[to + 1];
        }
      });
  IndexVector<TargetDraft> draft(count);
  for (Index id = 0; id < count; ++id) {
    if (fill[id + 1] > Index {std::numeric_limits<std::uint16_t>::max()}) {
      return false;
    }
    draft[id].items = static_cast<std::uint16_t>(fill[id + 1]);
    draft[id].first = fill[id];
    fill[id + 1] += fill[id];
  }
  IndexVector<TransposeItem> items(fill[count]);
  std::ranges::fill(last, -1);
  each(
      [&](const LuNode& nd, Index k, Index to, std::uint8_t sub)
      {
        if (last[to] != nd.row) {
          last[to] = nd.row;
          items[fill[to]++] = {
              .at = {none, none},
              .row = nd.size == 2 ? nd.row : single(nd.row),
          };
        }
        const std::uint32_t base =
            Upper ? nd.u_off + (nd.size == 2 ? k_head2 : k_head1) : nd.l_off;
        items[fill[to] - 1].at[sub] =
            base + (static_cast<std::uint32_t>(k) * nd.size);
      });
  // levels inside windows of consecutive targets, in sweep order
  IndexVector<LevelEntry> order;
  IndexVector<Index> start;
  order.reserve(count);
  const auto id_at = [count](Index t) { return Upper ? t : count - 1 - t; };
  for (Index from = 0; from < count;) {
    Index to = from;
    std::int64_t entries = 0;
    for (; to < count && entries < k_window; ++to) {
      auto& d = draft[id_at(to)];
      const auto& nd = p.nodes[p.natural[id_at(to)]];
      bool one = false;
      bool two = false;
      std::uint64_t h = 0;
      for (Index q = d.first; q < d.first + d.items; ++q) {
        const Index id = node_of[source_row(items[q])];
        if (const Index t = id_at(id); t >= from) {
          d.level = std::max(d.level, draft[id].level + 1);
        }
        const bool pair = items[q].row >= 0;
        one = one || !pair;
        two = two || pair;
        h = hash_in(h, pair ? 2 : 1);
      }
      d.mix = two ? Mix::pairs : Mix::singles;
      if (one && two) {
        d.mix = Mix::mixed;
      }
      d.shape = (std::uint64_t {nd.size} << 62U)
          | (std::uint64_t {std::to_underlying(d.mix)} << 60U)
          | (std::uint64_t {d.items} << 44U) | (h >> 20U);
      entries += 4 + (std::int64_t {4} * d.items);
    }
    sort_window(
        from,
        to,
        [&](Index t) { return draft[id_at(t)].level; },
        [&](Index t) { return draft[id_at(t)].shape; },
        start,
        order);
    from = to;
  }
  s = TransposeSweep {};
  s.targets.reserve(count);
  s.items.reserve(items.size());
  for (const auto& e : order) {
    const Index id = id_at(e.id);
    const auto& d = draft[id];
    const LuNode& nd = p.nodes[p.natural[id]];
    if (!Upper && nd.size == 1 && d.items == 0) {
      continue;  // x = y
    }
    s.targets.push_back({
        .row = nd.row,
        .diag = Upper ? nd.u_off : nd.l_off + (2U * nd.left),
    });
    const auto len = d.items;
    if (s.runs.empty() || s.runs.back().len != len
        || s.runs.back().size != nd.size
        || s.runs.back().mix != std::to_underlying(d.mix))
    {
      s.runs.push_back({
          .count = 0,
          .len = len,
          .size = static_cast<std::uint8_t>(nd.size),
          .mix = std::to_underlying(d.mix),
      });
    }
    ++s.runs.back().count;
    for (Index q = d.first; q < d.first + d.items; ++q) {
      s.items.push_back(items[q]);
    }
  }
  s.targets.shrink_to_fit();
  s.runs.shrink_to_fit();
  return true;
}

// --------------------------------------------------------------------
// one right-hand side
// --------------------------------------------------------------------

/// `acc` minus the terms of one item.  The rows of a source of two come
/// in the order of the sweep: first the one done first.
template<bool Upper, int Size, bool Pair>
[[nodiscard]] inline Lanes<Size>::V minus_item(typename Lanes<Size>::V acc,
                                               const TransposeItem& it,
                                               const double* v,
                                               const double* b) noexcept
{
  if constexpr (Size == 1) {
    const double* a = v + it.at[0];
    if constexpr (Pair) {
      const double* x = b + it.row;
      constexpr int first = Upper ? 0 : 1;
      return (acc - (a[first] * x[first])) - (a[1 - first] * x[1 - first]);
    } else {
      return acc - (a[0] * b[single(it.row)]);
    }
  } else if constexpr (Pair) {
    const Two x = load2(b + it.row);
    const Two p0 = load2(v + it.at[0]) * x;
    const Two p1 = load2(v + it.at[1]) * x;
    return Upper ? (acc - lows(p0, p1)) - highs(p0, p1)
                 : (acc - highs(p0, p1)) - lows(p0, p1);
  } else {
    return acc - (make2(v[it.at[0]], v[it.at[1]]) * twice(b[single(it.row)]));
  }
}

template<bool Upper, int Size, Mix Kind, int Len>
void run_targets(TransposeCursor& s,
                 const double* v,
                 double* b,
                 const TransposeRun& run) noexcept
{
  using S = Lanes<Size>;
  const int m = Len < 0 ? int {run.len} : Len;
  for (Index t = 0; t < run.count; ++t) {
    const TransposeTarget to = *s.target++;
    double* x = b + to.row;
    auto acc = S::load(x);
    for (int k = 0; k < m; ++k) {
      const TransposeItem& it = s.item[k];
      if constexpr (Kind == Mix::mixed) {
        acc = it.row >= 0 ? minus_item<Upper, Size, true>(acc, it, v, b)
                          : minus_item<Upper, Size, false>(acc, it, v, b);
      } else {
        acc = minus_item<Upper, Size, Kind == Mix::pairs>(acc, it, v, b);
      }
    }
    s.item += m;
    const double* d = v + to.diag;
    if constexpr (Size == 1) {
      *x = Upper ? acc / d[0] : acc;
    } else if constexpr (Upper) {
      const double y0 = low(acc) / d[0];
      store2(x, make2(y0, (high(acc) - (d[2] * y0)) / d[1]));
    } else {
      const double x1 = high(acc);
      store2(x, make2(low(acc) - (d[0] * x1), x1));
    }
  }
}

template<bool Upper, int Size, Mix Kind>
void run_length(TransposeCursor& s,
                const double* v,
                double* b,
                const TransposeRun& run) noexcept
{
  switch (run.len) {
    case 0:
      run_targets<Upper, Size, Kind, 0>(s, v, b, run);
      return;
    case 1:
      run_targets<Upper, Size, Kind, 1>(s, v, b, run);
      return;
    case 2:
      run_targets<Upper, Size, Kind, 2>(s, v, b, run);
      return;
    case 3:
      run_targets<Upper, Size, Kind, 3>(s, v, b, run);
      return;
    case 4:
      run_targets<Upper, Size, Kind, 4>(s, v, b, run);
      return;
    default:
      run_targets<Upper, Size, Kind, -1>(s, v, b, run);
      return;
  }
}

template<bool Upper>
void sweep_one(const TransposeSweep& s, const double* v, double* b) noexcept
{
  TransposeCursor c {.target = s.targets.data(), .item = s.items.data()};
  for (const TransposeRun& r : s.runs) {
    const bool two = r.size == 2;
    const auto mix = static_cast<Mix>(r.mix);
    if (mix == Mix::pairs) {
      two ? run_length<Upper, 2, Mix::pairs>(c, v, b, r)
          : run_length<Upper, 1, Mix::pairs>(c, v, b, r);
    } else if (mix == Mix::singles) {
      two ? run_length<Upper, 2, Mix::singles>(c, v, b, r)
          : run_length<Upper, 1, Mix::singles>(c, v, b, r);
    } else {
      two ? run_targets<Upper, 2, Mix::mixed, -1>(c, v, b, r)
          : run_targets<Upper, 1, Mix::mixed, -1>(c, v, b, r);
    }
  }
}

// --------------------------------------------------------------------
// blocks: x is n x KB by rows
// --------------------------------------------------------------------

template<bool Upper, int KB, int Size>
void block_targets(TransposeCursor& s,
                   const double* v,
                   double* w,
                   const TransposeRun& run) noexcept
{
  constexpr int lane = std::min(KB, 8);
  constexpr int first = Upper ? 0 : 1;
  const int m = run.len;
  for (Index t = 0; t < run.count; ++t) {
    const TransposeTarget to = *s.target++;
    const double* d = v + to.diag;
    double* x = w + (std::ptrdiff_t {to.row} * KB);
    for (int at = 0; at < KB; at += lane) {
      // filled below; zeroes first would cost a store per value
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
      std::array<std::array<double, lane>, Size> acc;
      for (int r = 0; r < Size; ++r) {
        std::copy_n(x + at + (std::ptrdiff_t {r} * KB), lane, acc[r].data());
      }
      for (int k = 0; k < m; ++k) {
        const TransposeItem& it = s.item[k];
        if (it.row >= 0) {
          const double* z = w + (std::ptrdiff_t {it.row} * KB) + at;
          const double* z0 = z + (std::ptrdiff_t {first} * KB);
          const double* z1 = z + (std::ptrdiff_t {1 - first} * KB);
          for (int r = 0; r < Size; ++r) {
            const double f0 = v[it.at[r] + first];
            const double f1 = v[it.at[r] + 1 - first];
            for (int j = 0; j < lane; ++j) {
              acc[r][j] = (acc[r][j] - (f0 * z0[j])) - (f1 * z1[j]);
            }
          }
        } else {
          const double* z = w + (std::ptrdiff_t {single(it.row)} * KB) + at;
          for (int r = 0; r < Size; ++r) {
            const double f = v[it.at[r]];
            for (int j = 0; j < lane; ++j) {
              acc[r][j] -= f * z[j];
            }
          }
        }
      }
      for (int j = 0; j < lane; ++j) {
        if constexpr (Size == 1) {
          if constexpr (Upper) {
            acc[0][j] /= d[0];
          }
        } else if constexpr (Upper) {
          acc[0][j] /= d[0];
          acc[1][j] = (acc[1][j] - (d[2] * acc[0][j])) / d[1];
        } else {
          acc[0][j] -= d[0] * acc[1][j];
        }
      }
      for (int r = 0; r < Size; ++r) {
        std::copy_n(acc[r].data(), lane, x + at + (std::ptrdiff_t {r} * KB));
      }
    }
    s.item += m;
  }
}

template<bool Upper, int KB>
void sweep_block(const TransposeSweep& s, const double* v, double* w) noexcept
{
  TransposeCursor c {.target = s.targets.data(), .item = s.items.data()};
  for (const TransposeRun& r : s.runs) {
    r.size == 2 ? block_targets<Upper, KB, 2>(c, v, w, r)
                : block_targets<Upper, KB, 1>(c, v, w, r);
  }
}

template<int KB>
void solve_block(const TransposePlan& t,
                 const NodeFactors& f,
                 double* w) noexcept
{
  sweep_block<true, KB>(t.upper, f.u.data(), w);
  sweep_block<false, KB>(t.lower, f.l.data(), w);
}

[[nodiscard]] std::size_t sweep_bytes(const TransposeSweep& s) noexcept
{
  return (s.targets.capacity() * sizeof(TransposeTarget))
      + (s.items.capacity() * sizeof(TransposeItem))
      + (s.runs.capacity() * sizeof(TransposeRun));
}

}  // namespace

bool build_transpose_plan(const NodePlan& p, TransposePlan& t)
{
  return build_sweep<true>(p, t.upper) && build_sweep<false>(p, t.lower);
}

void node_solve_transpose(const TransposePlan& t,
                          const NodeFactors& f,
                          double* b) noexcept
{
  sweep_one<true>(t.upper, f.u.data(), b);
  sweep_one<false>(t.lower, f.l.data(), b);
}

void node_solve_transpose_block(const TransposePlan& t,
                                const NodeFactors& f,
                                double* w,
                                Index width) noexcept
{
  switch (width) {
    case 2:
      solve_block<2>(t, f, w);
      return;
    case 4:
      solve_block<4>(t, f, w);
      return;
    case 8:
      solve_block<8>(t, f, w);
      return;
    case 16:
      solve_block<16>(t, f, w);
      return;
    default:
      solve_block<32>(t, f, w);
      return;
  }
}

std::size_t transpose_plan_bytes(const TransposePlan& t) noexcept
{
  return sweep_bytes(t.upper) + sweep_bytes(t.lower);
}

}  // namespace gtlu::detail
