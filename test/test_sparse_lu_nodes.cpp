// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_lu_nodes.cpp
 * @brief     The node schedule of the static factor
 *            (src/sparse_lu_nodes.hpp) against the row kernels
 *
 * `PivotMode::absolute` keeps to the row kernels, with the arithmetic of
 * `relative`: on accepted matrices both must give the same numbers, in
 * every solve and in the growth record.  A matrix the node tests decline
 * is judged by the row kernel, so refusals name the same row.
 */

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/multi_rhs.hpp>
#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

#include "../src/sparse_lu_builtin.hpp"

namespace gtlu::nodes_tests
{
namespace
{

using Vec = std::vector<double>;

[[nodiscard]] constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

struct System
{
  Pattern pattern;
  Vec values;
};

class Builder
{
public:
  explicit Builder(Index n)
      : m_pb_(n)
  {
  }
  void add(Index r, Index c, double v)
  {
    m_pb_.add(r, c);
    m_v_.push_back(v);
  }
  [[nodiscard]] System finish()
  {
    IndexVector<Index> slot;
    System s {.pattern = m_pb_.finish(slot), .values = {}};
    s.values.assign(ux(s.pattern.nnz()), 0.0);
    for (const Index k : indices(slot)) {
      s.values[ux(slot[k])] += m_v_[ux(k)];
    }
    return s;
  }

private:
  RawPatternBuilder m_pb_;
  Vec m_v_;
};

/// A network of `buses` with two equations each (a tree plus `loops`
/// extra branches) and, on every third bus, a chain of `states` device
/// equations before it: rows of one and of two, short and long.
[[nodiscard]] System network(Index buses,
                             Index loops,
                             Index states,
                             std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  const Index devices = (buses + 2) / 3;
  const Index first = devices * states;
  Builder a(first + (2 * buses));
  const auto couple = [&](Index i, Index j)
  {
    for (Index r = 0; r < 2; ++r) {
      for (Index c = 0; c < 2; ++c) {
        a.add(first + (2 * i) + r, first + (2 * j) + c, val(rng));
        a.add(first + (2 * j) + r, first + (2 * i) + c, val(rng));
      }
    }
  };
  for (Index i = 0; i < buses; ++i) {
    for (Index r = 0; r < 2; ++r) {
      a.add(first + (2 * i) + r, first + (2 * i) + r, 12.0 + val(rng));
      a.add(first + (2 * i) + r, first + (2 * i) + 1 - r, val(rng));
    }
    if (i > 0) {
      std::uniform_int_distribution<Index> up(std::max<Index>(0, i - 6), i - 1);
      couple(up(rng), i);
    }
  }
  std::uniform_int_distribution<Index> any(0, buses - 1);
  for (Index k = 0; k < loops; ++k) {
    const Index i = any(rng);
    const Index j = any(rng);
    if (i != j) {
      couple(i, j);
    }
  }
  for (Index d = 0; d < devices; ++d) {
    const Index bus = first + (6 * d);
    for (Index s = 0; s < states; ++s) {
      const Index i = (d * states) + s;
      a.add(i, i, 5.0 + val(rng));
      if (s > 0) {
        a.add(i, i - 1, val(rng));
      }
      a.add(i, bus + (s % 2), val(rng));
      a.add(bus + ((s + 1) % 2), i, val(rng));
    }
  }
  return a.finish();
}

/// `units` of six rows: a pair p, a pair q, a row before and a row after
/// them.  Each couples to one column only of a pair: the first one in the
/// even units, the second one in the odd ones.
[[nodiscard]] System gap_system(Index units, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  Builder a(6 * units);
  for (Index t = 0; t < units; ++t) {
    const Index before = 6 * t;
    const Index p = before + 1;
    const Index q = before + 3;
    const Index after = before + 5;
    const Index side = t % 2;
    for (Index i = before; i <= after; ++i) {
      a.add(i, i, 9.0 + val(rng));
    }
    for (const Index pair : {p, q}) {
      a.add(pair, pair + 1, val(rng));
      a.add(pair + 1, pair, val(rng));
      a.add(before, pair + side, val(rng));  // U, a source of one row
      a.add(after, pair + side, val(rng));  // L, a source of one row
    }
    for (Index r = 0; r < 2; ++r) {
      a.add(p + r, q + side, val(rng));  // U, a source of two rows
      a.add(q + r, p + side, val(rng));  // L, a source of two rows
      a.add(p + r, before, val(rng));
      a.add(q + r, before, val(rng));
      a.add(p + r, after, val(rng));
      a.add(q + r, after, val(rng));
    }
    if (t > 0) {
      a.add(before, before - 1, val(rng));
      a.add(before - 1, before, val(rng));
    }
  }
  return a.finish();
}

[[nodiscard]] System random_system(Index n, Index extra, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::uniform_int_distribution<Index> col(0, n - 1);
  Builder a(n);
  for (Index i = 0; i < n; ++i) {
    a.add(i, i, 9.0 + val(rng));
    for (Index k = 0; k < extra; ++k) {
      a.add(i, col(rng), val(rng));
    }
  }
  return a.finish();
}

[[nodiscard]] System dense_system(Index n, std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  Builder a(n);
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j < n; ++j) {
      a.add(i, j, i == j ? (2.0 * n) + val(rng) : val(rng));
    }
  }
  return a.finish();
}

[[nodiscard]] Vec wave(Index n, double w)
{
  Vec b(ux(n));
  for (Index i = 0; i < n; ++i) {
    b[ux(i)] = std::sin((w * i) + 0.3);
  }
  return b;
}

[[nodiscard]] Numeric numeric(const System& s, const Options& o)
{
  auto sym = analyze(Backend::builtin, s.pattern, o);
  REQUIRE(sym.has_value());
  return Numeric(*sym);
}

[[nodiscard]] Options row_kernel(Options o = {})
{
  o.pivot_mode = PivotMode::absolute;
  return o;
}

/// Every solve of `a` equals the one of `b`; the row views too.
void same_solves(Numeric& a, Numeric& b, Index n)
{
  auto x = wave(n, 0.7);
  auto y = x;
  REQUIRE(a.solve(x));
  REQUIRE(b.solve(y));
  CHECK(x == y);
  x = wave(n, 1.1);
  y = x;
  REQUIRE(a.solve_transpose(x));
  REQUIRE(b.solve_transpose(y));
  CHECK(x == y);

  detail::FactorView va;
  detail::FactorView vb;
  REQUIRE(detail::builtin_factor_view(*a.symbolic(), a.handle(), va));
  REQUIRE(detail::builtin_factor_view(*b.symbolic(), b.handle(), vb));
  const auto same = [](const double* p, const double* q, Index m)
  { return std::equal(p, p + m, q); };
  CHECK(same(va.l, vb.l, va.l_ptr[n]));
  CHECK(same(va.u, vb.u, va.u_ptr[n]));
  CHECK(same(va.d, vb.d, n));

  // one nonzero, by the reach of the row factors
  const Index hot = n / 2;
  Vec e(ux(n), 0.0);
  e[ux(hot)] = 1.0;
  Vec f = e;
  const std::vector<Index> nz {hot};
  REQUIRE(a.solve_sparse(nz, e));
  REQUIRE(b.solve(f));
  CHECK(e == f);

  // a block of right-hand sides
  constexpr Index k = 3;
  Vec m;
  Vec want;
  for (Index c = 0; c < k; ++c) {
    auto col = wave(n, 0.2 + c);
    m.insert(m.end(), col.begin(), col.end());
    REQUIRE(a.solve(col));
    want.insert(want.end(), col.begin(), col.end());
  }
  MultiSolver many(a);
  REQUIRE(many.solve(m, k));
  CHECK(m == want);

  // the transposed solves: by rows at first, then on their own schedule
  const auto* own = detail::builtin_symbolic(*a.symbolic());
  REQUIRE(own != nullptr);
  for (const Index cols : {1, 2, 3, 7, 16, 31}) {
    CAPTURE(cols);
    m.clear();
    want.clear();
    for (Index c = 0; c < cols; ++c) {
      auto col = wave(n, 0.3 + c);
      m.insert(m.end(), col.begin(), col.end());
      REQUIRE(b.solve_transpose(col));
      want.insert(want.end(), col.begin(), col.end());
    }
    REQUIRE(many.solve_transpose(m, cols));
    CHECK(m == want);
  }
  CHECK(own->transposed_ready.load() == own->has_nodes);
  x = wave(n, 1.7);
  y = x;
  REQUIRE(a.solve_transpose(x));
  REQUIRE(b.solve_transpose(y));
  CHECK(x == y);
  e.assign(ux(n), 0.0);
  e[ux(hot)] = 1.0;
  f = e;
  REQUIRE(a.solve_sparse_transpose(nz, e));
  REQUIRE(a.solve_transpose(f));
  CHECK(e == f);
}

void same_as_rows(const System& s, const Options& o)
{
  const Index n = s.pattern.n;
  Options with_growth = o;
  with_growth.growth_limit = 1e12;  // both record the growth
  auto a = numeric(s, with_growth);
  auto b = numeric(s, row_kernel(with_growth));
  Vec v = s.values;
  for (int round = 0; round < 3; ++round) {
    for (std::size_t q = 0; q < v.size(); ++q) {
      v[q] = s.values[q]
          * (1.0 + (0.01 * round * std::cos(static_cast<double>(q))));
    }
    REQUIRE((round == 0 ? a.factor(v) : a.refactor(v)));
    REQUIRE((round == 0 ? b.factor(v) : b.refactor(v)));
    const auto sa = a.stats();
    const auto sb = b.stats();
    CHECK(sa.last_growth == sb.last_growth);
    CHECK(sa.last_row_growth == sb.last_row_growth);
    CHECK(sa.last_row_growth_row == sb.last_row_growth_row);
    CHECK(sa.last_pivot_ratio == sb.last_pivot_ratio);
    same_solves(a, b, n);
  }
}

}  // namespace

TEST_CASE("node schedule: the numbers of the row kernels")
{
  std::vector<std::pair<std::string, System>> cases;
  for (const Index buses : {1, 2, 3, 7, 40, 300}) {
    cases.emplace_back("network " + std::to_string(buses),
                       network(buses, buses / 3, 4, 7U));
  }
  cases.emplace_back("network without devices", network(120, 60, 0, 3U));
  // long enough for several windows of the schedule (40000 entries each)
  const auto wide = network(9000, 40, 5, 5U);
  {
    auto sym = analyze(Backend::builtin, wide.pattern, {});
    REQUIRE(sym.has_value());
    const auto* own = detail::builtin_symbolic(**sym);
    REQUIRE(own != nullptr);
    REQUIRE(own->has_nodes);
    CHECK(own->nodes.l_size + own->nodes.u_size > 120000U);
  }
  cases.emplace_back("windows", wide);
  for (const Index n : {1, 2, 5, 64, 150}) {
    cases.emplace_back("random " + std::to_string(n), random_system(n, 2, 11U));
    cases.emplace_back("diagonal " + std::to_string(n),
                       random_system(n, 0, 13U));
  }
  for (const Index n : {2, 3, 24, 25, 90}) {
    cases.emplace_back("dense " + std::to_string(n), dense_system(n, 17U));
  }
  for (const auto& [name, s] : cases) {
    CAPTURE(name);
    same_as_rows(s, {});
    same_as_rows(s, {.scaling = Scaling::max});
  }
}

TEST_CASE("node schedule: pairs of which a source has one column only")
{
  const auto s = gap_system(30, 41U);
  auto sym = analyze(Backend::builtin, s.pattern, {});
  REQUIRE(sym.has_value());
  const auto* own = detail::builtin_symbolic(**sym);
  REQUIRE(own != nullptr);
  REQUIRE(own->has_nodes);
  detail::TransposePlan t;
  REQUIRE(detail::build_transpose_plan(own->nodes, t));
  // items of targets of two rows: [source of two][absent column]
  const auto gaps = [](const detail::TransposeSweep& w, std::uint32_t zero)
  {
    std::array<std::array<int, 2>, 2> seen {};
    Index at = 0;
    for (const auto& run : w.runs) {
      for (Index q = 0; q < run.count * Index {run.len}; ++q, ++at) {
        const auto& it = w.items[at];
        for (std::size_t c = 0; c < 2 && run.size == 2; ++c) {
          seen.at(it.row >= 0 ? 1 : 0).at(c) += it.at.at(c) == zero ? 1 : 0;
        }
      }
    }
    return seen;
  };
  const auto upper = gaps(t.upper, own->nodes.u_size);
  const auto lower = gaps(t.lower, own->nodes.l_size);
  for (std::size_t c = 0; c < 2; ++c) {
    CAPTURE(c);
    CHECK(upper.at(0).at(c) > 0);
    CHECK(upper.at(1).at(c) > 0);
    // a row of L with the first column has the second: u01 fills it
    CHECK((lower.at(0).at(c) > 0) == (c == 0));
    CHECK((lower.at(1).at(c) > 0) == (c == 0));
  }
  same_as_rows(s, {});
  same_as_rows(s, {.scaling = Scaling::max});
}

TEST_CASE("node schedule: only where rows pair up")
{
  const auto planned = [](const System& s)
  {
    auto sym = analyze(Backend::builtin, s.pattern, {});
    REQUIRE(sym.has_value());
    const auto* own = detail::builtin_symbolic(**sym);
    REQUIRE(own != nullptr);
    return own->has_nodes;
  };
  CHECK(planned(network(40, 12, 4, 7U)));
  CHECK(planned(network(300, 100, 0, 7U)));
  CHECK(planned(dense_system(30, 3U)));
  CHECK(!planned(random_system(200, 0, 3U)));
}

TEST_CASE("node schedule: a refused matrix names the row of the row kernel")
{
  // Two decoupled pairs and a single row; the bad value is written over
  // each entry in turn.
  const auto s = network(9, 3, 2, 23U);
  const Index n = s.pattern.n;
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  constexpr double inf = std::numeric_limits<double>::infinity();
  // the reference: a kernel that never uses the schedule
  Options rows;
  rows.max_threads = 2;
  rows.parallel_min_work = 1e300;
  for (const double bad : {nan, inf, 0.0}) {
    for (Index j = 0; j < n; ++j) {
      for (Index q = s.pattern.col_ptr[j]; q < s.pattern.col_ptr[j + 1]; ++q) {
        auto v = s.values;
        v[ux(q)] = bad;
        if (bad == 0.0) {  // a whole column: singular
          for (Index p = s.pattern.col_ptr[j]; p < s.pattern.col_ptr[j + 1];
               ++p)
          {
            v[ux(p)] = 0.0;
          }
        }
        auto a = numeric(s, {});
        auto b = numeric(s, rows);
        REQUIRE(a.factor(s.values));
        const auto ra = a.refactor(v);
        const auto rb = b.factor(v);
        REQUIRE(!ra);
        REQUIRE(!rb);
        CHECK(ra.error().status == rb.error().status);
        CHECK(ra.error().col == rb.error().col);
        // and the object works on
        REQUIRE(a.refactor(s.values));
        REQUIRE(b.refactor(s.values));
        auto x = wave(n, 0.4);
        auto y = x;
        REQUIRE(a.solve(x));
        REQUIRE(b.solve(y));
        CHECK(x == y);
      }
    }
  }
}

TEST_CASE("node schedule: cancelled pivots are left to the row kernel")
{
  // [[1, 1], [1, 1 + d]]: the second pivot is d, below the roundoff floor
  // of its partial sums for the smallest d
  for (const double d : {1e-3, 1e-9, 1e-11, 1e-13, 1e-15, 0.0}) {
    CAPTURE(d);
    Builder p(2);
    p.add(0, 0, 1.0);
    p.add(0, 1, 1.0);
    p.add(1, 0, 1.0);
    p.add(1, 1, 1.0 + d);
    const auto s = p.finish();
    Options rows;
    rows.max_threads = 2;
    auto a = numeric(s, {});
    auto b = numeric(s, rows);
    const auto ra = a.factor(s.values);
    const auto rb = b.factor(s.values);
    CHECK(ra.has_value() == rb.has_value());
    if (!ra && !rb) {
      CHECK(ra.error().status == rb.error().status);
      CHECK(ra.error().col == rb.error().col);
    }
  }
}

TEST_CASE("node schedule: perturbed pivots and the way back")
{
  const auto s = network(30, 10, 3, 29U);
  const Index n = s.pattern.n;
  // a zero row and column but for a tiny pivot: the row kernel perturbs
  auto tiny = s.values;
  const Index dead = n - 1;
  for (Index j = 0; j < n; ++j) {
    for (Index q = s.pattern.col_ptr[j]; q < s.pattern.col_ptr[j + 1]; ++q) {
      const Index i = s.pattern.row_idx[q];
      if (j == dead) {
        tiny[ux(q)] = 0.0;
      } else if (i == dead) {
        tiny[ux(q)] *= 1e-3;
      }
    }
  }
  auto a = numeric(s,
                   {.refine_max_iter = 1,
                    .pivot_perturbation = true,
                    .perturbation_limit = 2});
  auto want = wave(n, 0.9);
  REQUIRE(a.factor(s.values));
  REQUIRE(a.solve(want));
  for (int round = 0; round < 12; ++round) {
    REQUIRE(a.refactor(tiny));
    CHECK(a.stats().last_perturbations == 1);
    REQUIRE(a.refactor(s.values));
    CHECK(a.stats().last_perturbations == 0);
    auto x = wave(n, 0.9);
    REQUIRE(a.solve(x));
    CHECK(x == want);
  }
}

TEST_CASE("node schedule: refined solves reach the rounding level")
{
  const auto s = network(200, 80, 4, 31U);
  const Index n = s.pattern.n;
  auto a = numeric(s, {.refine_max_iter = 2});
  REQUIRE(a.factor(s.values));
  const auto b = wave(n, 0.6);
  auto x = b;
  REQUIRE(a.solve(s.values, x));
  const auto berr =
      backward_error(s.pattern, s.values, x, b, /*transpose=*/false);
  REQUIRE(berr.has_value());
  CHECK(berr.value_or(1.0) == a.stats().last_berr);
  CHECK(berr.value_or(1.0) <= 1e-15);
}

TEST_CASE("node schedule: one Symbolic, many threads")
{
  constexpr int threads = 8;
  constexpr int rounds = 20;
  const auto s = network(300, 100, 4, 37U);
  const Index n = s.pattern.n;
  auto sym = analyze(Backend::builtin, s.pattern, {});
  REQUIRE(sym.has_value());

  Numeric base(*sym);
  REQUIRE(base.factor(s.values));
  auto want = wave(n, 0.5);
  REQUIRE(base.solve(want));
  auto want_t = wave(n, 0.9);
  REQUIRE(base.solve_transpose(want_t));

  std::vector<int> bad(threads, 0);
  std::barrier start(threads);
  {
    std::vector<std::jthread> pool;
    pool.reserve(threads);
    for (int t = 0; t < threads; ++t) {
      pool.emplace_back(
          [&, t]
          {
            Numeric own(*sym);
            start.arrive_and_wait();
            // the row factors of the shared `base`: copied by the first
            MultiSolver shared(base);
            Vec x = wave(n, 0.5);
            int wrong = shared.solve(x, 1) && x == want ? 0 : 1;
            for (int r = 0; r < rounds; ++r) {
              x = wave(n, 0.5);
              const bool ok = own.refactor(s.values) && own.solve(x);
              wrong += ok && x == want ? 0 : 1;
              // some thread builds the shared transposed schedule
              x = wave(n, 0.9);
              wrong += own.solve_transpose(x) && x == want_t ? 0 : 1;
            }
            bad[static_cast<std::size_t>(t)] = wrong;
          });
    }
  }
  for (const int b : bad) {
    CHECK(b == 0);
  }
}

}  // namespace gtlu::nodes_tests
