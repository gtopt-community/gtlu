// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_quasi_definite.cpp
 * @brief     Supernodal quasi-definite L D L^T (gtlu::qd): reductions,
 *            kernels, threads, replaced pivots, ill-conditioned Newton
 *            systems, invalid input.  Synthetic matrices only
 * @date      Thu Dec 24 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/fgmres.hpp>
#include <gtlu/quasi_definite.hpp>

namespace
{

using gtlu::Index;
namespace qd = gtlu::qd;

std::size_t at(Index i)
{
  return static_cast<std::size_t>(i);
}

/// [-H A^T; A D] by its lower triangle, with a regularisation.
struct Newton
{
  gtlu::Pattern pattern {};
  std::vector<double> values {};
  std::vector<double> reg {};
  Index n1 {0};

  [[nodiscard]] Index n() const { return pattern.n; }
  /// y = (K + S reg) x
  void apply(std::span<const double> x, std::span<double> y) const
  {
    std::ranges::fill(y, 0.0);
    for (Index j = 0; j < n(); ++j) {
      const double s = j < n1 ? -1.0 : 1.0;
      y[at(j)] += s * reg[at(j)] * x[at(j)];
      for (Index q = pattern.col_ptr[j]; q < pattern.col_ptr[j + 1]; ++q) {
        const Index i = pattern.row_idx[q];
        y[at(i)] += values[at(q)] * x[at(j)];
        if (i != j) {
          y[at(j)] += values[at(q)] * x[at(i)];
        }
      }
    }
  }
};

/// Largest componentwise backward error |r| / (|K||x| + |b|).
double backward_error(const Newton& k,
                      const std::vector<double>& x,
                      const std::vector<double>& b)
{
  std::vector<long double> r(b.begin(), b.end());
  std::vector<double> d(b.size());
  std::ranges::transform(b, d.begin(), [](double v) { return std::fabs(v); });
  const auto add = [&](Index i, Index j, double v)
  {
    r[at(i)] -= static_cast<long double>(v) * x[at(j)];
    d[at(i)] += std::fabs(v * x[at(j)]);
  };
  for (Index j = 0; j < k.n(); ++j) {
    add(j, j, (j < k.n1 ? -1.0 : 1.0) * k.reg[at(j)]);
    for (Index q = k.pattern.col_ptr[j]; q < k.pattern.col_ptr[j + 1]; ++q) {
      const Index i = k.pattern.row_idx[q];
      add(i, j, k.values[at(q)]);
      if (i != j) {
        add(j, i, k.values[at(q)]);
      }
    }
  }
  const double top = *std::ranges::max_element(d);
  double worst = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    worst = std::max(worst,
                     std::fabs(static_cast<double>(r[i]))
                         / std::max(d[i], (1e-16 * top) + 1e-300));
  }
  return worst;
}

struct Shape
{
  Index stages {24};
  Index nodes {30};
  Index dense {2};  ///< columns that touch a row of every stage
  double spread {0.0};  ///< H = 10^u, u uniform in [-spread, spread]
  Index empty {0};  ///< columns without a constraint
  Index free {0};  ///< columns with H = 0
  std::uint64_t seed {1};
};

/// The Newton system of a dispatch LP: per stage a meshed network with
/// injections, flows and angles, a storage balance linking the stages, and
/// a few columns that every stage uses.
Newton dispatch(const Shape& s)
{
  std::mt19937_64 rng(s.seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  const Index rows = s.stages * (s.nodes + 1);
  std::vector<std::vector<std::pair<Index, double>>> cols;
  for (Index t = 0; t < s.stages; ++t) {
    const Index base = t * (s.nodes + 1);
    const Index store = base + s.nodes;
    for (Index b = 0; b < s.nodes; ++b) {
      cols.push_back({{base + b, 1.0}});  // injection
      cols.push_back({{base + b, 1.0 + (0.1 * u(rng))}, {store, -0.9}});
      const Index o = base + ((b + 1) % s.nodes);
      cols.push_back({{base + b, -1.0}, {o, 1.0 + (0.01 * u(rng))}});  // flow
      if (b % 5 == 0) {  // angle: a longer column
        std::vector<std::pair<Index, double>> c;
        c.reserve(16);
        for (Index e = 0; e < 7; ++e) {
          c.emplace_back(base + ((b + (3 * e)) % s.nodes), u(rng) * 20.0);
        }
        cols.push_back(c);
      }
    }
    if (t + 1 < s.stages) {
      cols.push_back({{store, -1.0}, {store + s.nodes + 1, 1.0}});
    }
  }
  for (Index d = 0; d < s.dense; ++d) {
    std::vector<std::pair<Index, double>> c;
    c.reserve(16);
    for (Index t = 0; t < s.stages; ++t) {
      c.emplace_back((t * (s.nodes + 1)) + (d % s.nodes), 1.0 + u(rng));
    }
    cols.push_back(c);
  }
  cols.resize(cols.size() + at(s.empty));
  Newton k;
  k.n1 = static_cast<Index>(cols.size());
  k.pattern.n = k.n1 + rows;
  std::vector<Index> ptr {0};
  std::vector<Index> idx;
  for (Index j = 0; j < k.n1; ++j) {
    auto& c = cols[at(j)];
    std::ranges::sort(c);
    idx.push_back(j);
    k.values.push_back(j < s.free ? 0.0 : -std::pow(10.0, s.spread * u(rng)));
    for (std::size_t e = 0; e < c.size(); ++e) {
      if (e > 0 && c[e].first == c[e - 1].first) {
        k.values.back() += c[e].second;
        continue;
      }
      idx.push_back(k.n1 + c[e].first);
      k.values.push_back(c[e].second);
    }
    ptr.push_back(static_cast<Index>(idx.size()));
  }
  for (Index i = 0; i < rows; ++i) {
    idx.push_back(k.n1 + i);
    k.values.push_back(0.0);
    ptr.push_back(static_cast<Index>(idx.size()));
  }
  k.pattern.col_ptr = gtlu::IndexVector<Index>(ptr.begin(), ptr.end());
  k.pattern.row_idx = gtlu::IndexVector<Index>(idx.begin(), idx.end());
  k.reg.assign(at(k.n()), 1e-10);
  std::fill_n(k.reg.begin(), k.n1, 1e-12);
  return k;
}

std::vector<double> random_rhs(Index n, std::uint64_t seed = 7)
{
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> g;
  std::vector<double> b(at(n));
  std::ranges::generate(b, [&] { return g(rng); });
  return b;
}

/// Solve with at most `steps` corrections; the backward error reached.
double refined(qd::Numeric& f,
               const Newton& k,
               const std::vector<double>& b,
               int steps,
               std::vector<double>& x)
{
  x = b;
  REQUIRE(f.solve(x));
  double e = backward_error(k, x, b);
  std::vector<double> r(b.size());
  for (int s = 0; s < steps && e > 1e-15; ++s) {
    k.apply(x, r);
    for (std::size_t i = 0; i < b.size(); ++i) {
      r[i] = b[i] - r[i];
    }
    REQUIRE(f.solve(r));
    std::vector<double> y = x;
    for (std::size_t i = 0; i < b.size(); ++i) {
      y[i] += r[i];
    }
    const double e2 = backward_error(k, y, b);
    if (!(e2 < e)) {
      break;
    }
    x = std::move(y);
    e = e2;
  }
  return e;
}

qd::SymbolicPtr must_analyze(const Newton& k, const qd::Options& o)
{
  auto s = qd::analyze(k.pattern, k.n1, o);
  REQUIRE(s);
  return *s;
}

std::vector<Index> reverse_order(const gtlu::Pattern& p)
{
  std::vector<Index> o(at(p.n));
  std::iota(o.rbegin(), o.rend(), 0);  // NOLINT(modernize-use-ranges)
  return o;
}

}  // namespace

TEST_CASE("quasi-definite: every reduction solves the same system")
{
  const Newton k = dispatch({.spread = 2.0});
  const auto b = random_rhs(k.n());
  for (const Index c : {0, 1, 2, 3, 4, 6, 10, 1000}) {
    CAPTURE(c);
    const auto s = must_analyze(k, {.reduction = c});
    qd::Numeric f(s);
    REQUIRE(f.factor(k.values, k.reg));
    std::vector<double> x;
    CHECK(refined(f, k, b, 3, x) < 1e-13);
    CHECK(f.stats().negative == k.n1);
    CHECK(f.stats().positive == k.n() - k.n1);
    CHECK(f.stats().replaced == 0);
    CHECK(s->eliminated() + s->reduced_n() == k.n());
    CHECK(s->stored_l() >= s->nnz_l());
    if (c == 0) {
      CHECK(s->eliminated() == 0);
    }
    if (c == 1000) {
      CHECK(s->reduced_n() == k.n() - k.n1);
    }
  }
}

TEST_CASE("quasi-definite: merging, panel widths, orders and kernels")
{
  const Newton k = dispatch({.stages = 12, .nodes = 60, .spread = 3.0});
  const auto b = random_rhs(k.n());
  std::vector<double> x;
  for (const double merge : {0.0, 1.0, 3.0}) {
    for (const Index width : {1, 2, 7, 64, 256}) {
      CAPTURE(merge);
      CAPTURE(width);
      qd::Numeric f(must_analyze(
          k, {.reduction = 3, .max_panel = width, .merge = merge}));
      REQUIRE(f.factor(k.values, k.reg));
      CHECK(refined(f, k, b, 4, x) < 1e-13);
    }
  }
  const auto best = must_analyze(k, {.reduction = 3});
  const auto two =
      must_analyze(k, {.reduction = 3, .orderings = {reverse_order}});
  CHECK(two->nnz_l() <= best->nnz_l());
  qd::Numeric f(must_analyze(
      k, {.reduction = 3, .orderings = {reverse_order}, .amd = false}));
  REQUIRE(f.factor(k.values, k.reg));
  CHECK(refined(f, k, b, 4, x) < 1e-13);

  for (const auto simd : {qd::Simd::portable, qd::Simd::avx2, qd::Simd::avx512})
  {
    // 256-wide panels and a dense block reach every size of the kernels
    for (const Index c : {0, 1000}) {
      auto s = qd::analyze(
          k.pattern, k.n1, {.reduction = c, .max_panel = 256, .simd = simd});
      if (!s) {
        CHECK(s.error().status == gtlu::Status::unavailable);
        continue;
      }
      CAPTURE((*s)->kernels());
      qd::Numeric g(*s);
      REQUIRE(g.factor(k.values, k.reg));
      CHECK(refined(g, k, b, 4, x) < 1e-13);
    }
  }
}

TEST_CASE("quasi-definite: dense matrices of every small size")
{
  std::mt19937_64 rng(3);  // NOLINT(bugprone-random-generator-seed)
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> x;
  for (const auto simd : {qd::Simd::portable, qd::Simd::automatic}) {
    for (Index n = 1; n <= 75; ++n) {
      for (const Index n1 : {Index {0}, n / 2}) {
        Newton k;
        k.n1 = n1;
        k.pattern.n = n;
        std::vector<Index> ptr {0};
        std::vector<Index> idx;
        for (Index j = 0; j < n; ++j) {
          for (Index i = j; i < n; ++i) {
            idx.push_back(i);
            const bool same = (i < n1) == (j < n1);
            k.values.push_back(i == j ? (j < n1 ? -n : n) * 1.0
                                      : u(rng) * (same ? 0.5 : 5.0));
          }
          ptr.push_back(static_cast<Index>(idx.size()));
        }
        k.pattern.col_ptr = gtlu::IndexVector<Index>(ptr.begin(), ptr.end());
        k.pattern.row_idx = gtlu::IndexVector<Index>(idx.begin(), idx.end());
        k.reg.assign(at(n), 0.0);
        const auto b = random_rhs(n);
        for (const Index width : {5, 32}) {
          CAPTURE(n);
          CAPTURE(n1);
          CAPTURE(width);
          qd::Numeric f(must_analyze(k, {.max_panel = width, .simd = simd}));
          REQUIRE(f.factor(k.values, {}));
          CHECK(f.stats().negative == n1);
          CHECK(f.stats().replaced == 0);
          CHECK(refined(f, k, b, 2, x) < 1e-13);
        }
      }
    }
  }
}

TEST_CASE("quasi-definite: the same bits for any number of threads")
{
  // large enough for the parallel factor and solve
  const Newton k = dispatch(
      {.stages = 90, .nodes = 150, .dense = 90, .spread = 5.0, .seed = 5});
  const auto b = random_rhs(k.n());
  std::vector<double> first;
  std::vector<double> pivots;
  for (const int threads : {1, 2, 3, 4, 8}) {
    CAPTURE(threads);
    const auto s = must_analyze(k, {.max_threads = threads});
    CHECK(s->flops() > 2e6);
    CHECK(s->stored_l() > 200000);
    qd::Numeric f(s);
    f.set_executor(std::make_shared<gtlu::ThreadPool>(threads));
    for (int rep = 0; rep < 3; ++rep) {
      REQUIRE(f.factor(k.values, k.reg));
      auto x = b;
      REQUIRE(f.solve(x));
      const std::vector<double> d(f.pivots().begin(), f.pivots().end());
      if (first.empty()) {
        first = x;
        pivots = d;
      }
      CHECK(x == first);
      CHECK(d == pivots);
    }
  }
}

TEST_CASE("quasi-definite: late Newton systems with a wide spread")
{
  // H from 1e-9 to 1e9, some free and some empty columns
  for (const std::uint64_t seed : {1, 2, 3, 4, 5, 6}) {
    const Newton k =
        dispatch({.spread = 9.0, .empty = 3, .free = 5, .seed = seed});
    const auto b = random_rhs(k.n(), seed);
    for (const Index c : {0, 4, 10}) {
      CAPTURE(seed);
      CAPTURE(c);
      qd::Numeric f(must_analyze(k, {.reduction = c}));
      REQUIRE(f.factor(k.values, k.reg));
      CHECK(f.stats().negative == k.n1);
      CHECK(f.stats().positive == k.n() - k.n1);
      std::vector<double> x;
      CHECK(refined(f, k, b, 10, x) < 1e-6);
    }
  }
}

TEST_CASE("quasi-definite: 2x2 pivots where a 1x1 would be tiny")
{
  // [0 1; 1 0] blocks up to the regularisation
  Newton k;
  k.n1 = 20;
  k.pattern.n = 40;
  std::vector<Index> ptr {0};
  std::vector<Index> idx;
  for (Index j = 0; j < 40; ++j) {
    idx.push_back(j);
    k.values.push_back(0.0);
    if (j < 20) {
      idx.push_back(20 + j);
      k.values.push_back(1.0 + j);
    }
    ptr.push_back(static_cast<Index>(idx.size()));
  }
  k.pattern.col_ptr = gtlu::IndexVector<Index>(ptr.begin(), ptr.end());
  k.pattern.row_idx = gtlu::IndexVector<Index>(idx.begin(), idx.end());
  k.reg.assign(40, 1e-12);
  const auto b = random_rhs(40);
  qd::Numeric f(must_analyze(k, {.reduction = 0}));
  REQUIRE(f.factor(k.values, k.reg));
  CHECK(f.stats().two_by_two == 20);
  CHECK(f.stats().replaced == 0);
  std::vector<double> x;
  CHECK(refined(f, k, b, 0, x) < 1e-14);
  // static pivots: the same inertia, by way of 1e12
  qd::Numeric g(must_analyze(k, {.reduction = 0, .pivoting = false}));
  REQUIRE(g.factor(k.values, k.reg));
  CHECK(g.stats().two_by_two == 0);
  CHECK(g.stats().negative == 20);
}

TEST_CASE("quasi-definite: singular systems and pivots of the wrong sign")
{
  Newton k = dispatch({.stages = 4, .nodes = 10, .dense = 0});
  // the first constraint has no entry left: a zero row of K
  for (std::size_t q = 0; q < k.values.size(); ++q) {
    if (k.pattern.row_idx[static_cast<Index>(q)] == k.n1) {
      k.values[q] = 0.0;
    }
  }
  std::ranges::fill(k.reg, 0.0);
  qd::Numeric f(must_analyze(k, {.reduction = 4}));
  REQUIRE(f.factor(k.values, k.reg));
  CHECK(f.stats().replaced == 1);
  CHECK(f.pivot_shift()[at(k.n1)] > 0.0);
  CHECK(f.stats().positive == k.n() - k.n1);
  std::vector<double> x = random_rhs(k.n());
  x[at(k.n1)] = 0.0;
  const auto b = x;
  REQUIRE(f.solve(x));
  CHECK(std::ranges::all_of(x, [](double v) { return std::isfinite(v); }));
  CHECK(backward_error(k, x, b) < 1e-10);

  // H of the wrong sign, in an eliminated and in a kept column
  Newton w = dispatch({.stages = 4, .nodes = 10, .dense = 0});
  w.values[0] = 3.0;
  {
    // eliminated: its opposite, not a tiny one that would make the factor
    // grow
    qd::Numeric g(must_analyze(w, {.reduction = 4}));
    REQUIRE(g.factor(w.values, w.reg));
    CHECK(g.stats().replaced == 1);
    CHECK(g.pivots()[0] == doctest::Approx(-3.0));
    CHECK(g.pivot_shift()[0] == doctest::Approx(-6.0));
    CHECK(g.stats().negative == w.n1);
  }
  // kept: far above its roundoff it is what the matrix has, and the factors
  // are those of the matrix
  qd::Numeric g(must_analyze(w, {.reduction = 0, .pivoting = false}));
  REQUIRE(g.factor(w.values, w.reg));
  CHECK(g.stats().replaced == 0);
  CHECK(g.pivots()[0] == doctest::Approx(3.0));
  CHECK(g.stats().negative == w.n1 - 1);
  const auto e = random_rhs(w.n());
  CHECK(refined(g, w, e, 3, x) < 1e-13);
}

TEST_CASE("quasi-definite: the regularisation is not lost in a sum")
{
  // [1 1; 1 1 + g]: 1 + g rounds g to two digits, and the second pivot is g
  Newton k;
  k.pattern.n = 2;
  k.pattern.col_ptr = {0, 2, 3};
  k.pattern.row_idx = {0, 1, 1};
  k.values = {1.0, 1.0, 1.0};
  const double g = 1.23456789e-14;
  k.reg = {0.0, g};
  qd::Numeric f(must_analyze(k, {.permutation = {0, 1}, .pivoting = false}));
  REQUIRE(f.factor(k.values, k.reg));
  CHECK(f.stats().replaced == 0);
  CHECK(f.pivots()[1] == doctest::Approx(g).epsilon(1e-12));

  // of a 2x2 pivot too: [-g 1; 1 g]
  k.n1 = 1;
  k.values = {0.0, 1.0, 0.0};
  k.reg = {g, g};
  qd::Numeric h(must_analyze(k, {.reduction = 0}));
  REQUIRE(h.factor(k.values, k.reg));
  CHECK(h.stats().two_by_two == 1);
  std::vector<double> y {1.0, 2.0};
  const auto b = y;
  REQUIRE(h.solve(y));
  CHECK(backward_error(k, y, b) < 1e-15);
}

TEST_CASE("quasi-definite: pivots lost to cancellation do not blow up")
{
  // Rows coupled through nearly free columns: a a^T / h with h down to
  // 1e-14 swamps what is left of D + Rd, and the errors of the first
  // pivots reach the later ones
  for (const std::uint64_t seed : {11, 12, 13, 14, 15, 16, 17, 18}) {
    Newton k = dispatch(
        {.stages = 30, .nodes = 40, .dense = 5, .spread = 14.0, .seed = seed});
    std::ranges::fill(k.reg, 1e-12);
    const auto b = random_rhs(k.n(), seed);
    for (const bool pivoting : {true, false}) {
      for (const Index c : {2, 4, 1000}) {
        CAPTURE(seed);
        CAPTURE(c);
        CAPTURE(pivoting);
        qd::Numeric f(must_analyze(k, {.reduction = c, .pivoting = pivoting}));
        REQUIRE(f.factor(k.values, k.reg));
        CHECK(f.stats().negative == k.n1);
        double top = 0.0;
        for (const double d : f.pivots()) {
          if (std::isfinite(d)) {  // else one of a 2x2 block
            top = std::max(top, std::fabs(d));
          }
        }
        CHECK(top < 1e22);
        std::vector<double> x = b;
        REQUIRE(f.solve(x));
        CHECK(
            std::ranges::all_of(x, [](double v) { return std::isfinite(v); }));
      }
    }
  }
}

TEST_CASE("quasi-definite: FGMRES on the factor of a perturbed system")
{
  const Newton k = dispatch({.spread = 7.0, .free = 3});
  const auto b = random_rhs(k.n());
  qd::Numeric f(must_analyze(k, {}));
  auto shifted = k.reg;
  for (double& v : shifted) {
    v += 1e-6;
  }
  REQUIRE(f.factor(k.values, shifted));
  std::vector<double> x(b.size(), 0.0);
  gtlu::FgmresWorkspace ws;
  const auto r = gtlu::fgmres(
      b,
      x,
      [&](std::span<const double> v, std::span<double> y)
      {
        k.apply(v, y);
        return true;
      },
      [&](std::span<double> v) { return f.solve(v).has_value(); },
      {.restart = 30, .max_iter = 60, .rtol = 1e-9},
      ws);
  REQUIRE(r);
  CHECK(r->converged);
}

TEST_CASE("quasi-definite: refactors, moves and the reduced pattern")
{
  Newton k = dispatch({});
  const auto s = must_analyze(k, {.reduction = 3});
  qd::Numeric f(s);
  auto x = random_rhs(k.n());
  CHECK_FALSE(f.solve(x));
  REQUIRE(f.factor(k.values, k.reg));
  auto first = random_rhs(k.n());
  REQUIRE(f.solve(first));
  auto other = k.values;
  for (double& v : other) {
    v *= 3.0;
  }
  REQUIRE(f.factor(other, k.reg));
  REQUIRE(f.factor(k.values, k.reg));
  qd::Numeric g(std::move(f));
  auto again = random_rhs(k.n());
  REQUIRE(g.solve(again));
  CHECK(again == first);
  CHECK(g.bytes() > 0);
  CHECK(s->bytes() > 0);

  const auto r = qd::reduced_pattern(k.pattern, k.n1, 3);
  REQUIRE(r);
  CHECK(r->full.n == s->reduced_n());
  // a given order of it
  std::vector<Index> order(at(r->full.n));
  // NOLINTNEXTLINE(modernize-use-ranges)
  std::iota(order.begin(), order.end(), 0);
  qd::Numeric h(must_analyze(k, {.reduction = 3, .permutation = order}));
  REQUIRE(h.factor(k.values, k.reg));
  std::vector<double> y;
  CHECK(refined(h, k, random_rhs(k.n()), 2, y) < 1e-13);
}

TEST_CASE("quasi-definite: a finite system whose factor overflows")
{
  // a^2 / h is beyond the largest double, a and h are not
  const Newton k = dispatch({});
  auto huge = k.values;
  for (Index j = 0; j < k.n(); ++j) {
    for (Index q = k.pattern.col_ptr[j]; q < k.pattern.col_ptr[j + 1]; ++q) {
      if (k.pattern.row_idx[q] != j) {
        huge[at(q)] *= 1e160;
      }
    }
  }
  REQUIRE(std::ranges::all_of(huge, [](double v) { return std::isfinite(v); }));
  for (const Index reduction : {0, 4}) {
    for (const int threads : {1, 4}) {
      CAPTURE(reduction);
      CAPTURE(threads);
      qd::Numeric f(
          must_analyze(k, {.reduction = reduction, .max_threads = threads}));
      REQUIRE(f.factor(k.values, k.reg));
      auto first = random_rhs(k.n());
      REQUIRE(f.solve(first));

      const auto r = f.factor(huge, k.reg);
      REQUIRE_FALSE(r);
      CHECK(r.error().status == gtlu::Status::invalid_value);
      CHECK_FALSE(f.factored());
      auto x = random_rhs(k.n());
      CHECK_FALSE(f.solve(x));

      // nothing is left of it
      REQUIRE(f.factor(k.values, k.reg));
      auto again = random_rhs(k.n());
      REQUIRE(f.solve(again));
      CHECK(again == first);
    }
  }
}

TEST_CASE("quasi-definite: invalid input")
{
  const Newton k = dispatch({.stages = 2, .nodes = 5});
  const auto invalid = [&](const qd::Options& o)
  {
    const auto s = qd::analyze(k.pattern, k.n1, o);
    return !s && s.error().status == gtlu::Status::invalid;
  };
  CHECK(invalid({.reduction = -1}));
  CHECK(invalid({.pivot_threshold = 0.0}));
  CHECK(invalid({.pivot_threshold = 1.0}));
  CHECK(invalid({.max_panel = 0}));
  CHECK(invalid({.max_panel = 257}));
  CHECK(invalid({.merge = -1.0}));
  CHECK(invalid({.max_threads = 0}));
  CHECK(invalid({.permutation = {0}}));
  CHECK(invalid({.reduction = 3, .permutation = {0}}));
  CHECK_FALSE(qd::analyze(k.pattern, -1));
  CHECK_FALSE(qd::analyze(k.pattern, k.n() + 1));
  gtlu::Pattern no_diagonal;
  no_diagonal.n = 2;
  no_diagonal.col_ptr = gtlu::IndexVector<Index> {0, 1, 2};
  no_diagonal.row_idx = gtlu::IndexVector<Index> {1, 1};
  CHECK_FALSE(qd::analyze(no_diagonal, 1));
  CHECK_FALSE(qd::reduced_pattern(no_diagonal, 1, 2));

  qd::Numeric f(must_analyze(k, {}));
  CHECK_FALSE(f.factor(std::vector<double>(3), {}));
  CHECK_FALSE(f.factor(k.values, std::vector<double>(3)));
  for (const std::size_t q : {std::size_t {0}, k.values.size() - 1}) {
    auto bad = k.values;
    bad[q] = std::numeric_limits<double>::quiet_NaN();
    const auto r = f.factor(bad, k.reg);
    REQUIRE_FALSE(r);
    CHECK(r.error().status == gtlu::Status::invalid_value);
    CHECK_FALSE(f.factored());
  }
  REQUIRE(f.factor(k.values, k.reg));
  std::vector<double> small(2);
  CHECK_FALSE(f.solve(small));

  // the empty matrix
  gtlu::Pattern none;
  none.col_ptr = gtlu::IndexVector<Index> {0};
  const auto s = qd::analyze(none, 0);
  REQUIRE(s);
  qd::Numeric e(*s);
  CHECK(e.factor({}, {}));
  CHECK(e.solve({}));
}

TEST_CASE("quasi-definite: double-double factors of every shape")
{
  // no refinement: the solution itself is as good as its rounding
  const Newton k = dispatch({.stages = 12, .nodes = 60, .spread = 3.0});
  const auto b = random_rhs(k.n());
  for (const auto simd : {qd::Simd::portable, qd::Simd::avx2, qd::Simd::avx512})
  {
    if (!qd::analyze(k.pattern, k.n1, {.simd = simd})) {
      continue;  // not on this machine
    }
    for (const Index c : {0, 4, 1000}) {
      for (const Index width : {1, 3, 8, 13, 128}) {
        CAPTURE(c);
        CAPTURE(width);
        qd::NumericDD f(must_analyze(
            k, {.reduction = c, .max_panel = width, .simd = simd}));
        REQUIRE(f.factor(k.values, k.reg));
        CHECK(f.factored());
        std::vector<double> x = b;
        REQUIRE(f.solve(x));
        CHECK(backward_error(k, x, b) < 1e-15);
        CHECK(f.stats().negative == k.n1);
        CHECK(f.stats().positive == k.n() - k.n1);
        CHECK(f.stats().replaced == 0);
        CHECK(f.stats().two_by_two == 0);
        CHECK(f.bytes() > 0);
      }
    }
  }
}

TEST_CASE("quasi-definite: double-double solves what doubles cannot")
{
  // h down to 1e-14 of the entries, and columns with nothing but their
  // regularisation: each of them swamps the rows it is eliminated into
  const Newton k = dispatch({.spread = 14.0, .free = 40});
  const auto b = random_rhs(k.n());
  const auto s = must_analyze(k, {});
  qd::NumericDD f(s);
  REQUIRE(f.factor(k.values, k.reg));
  CHECK(f.stats().negative == k.n1);
  CHECK(f.stats().replaced == 0);
  std::vector<double> x = b;
  REQUIRE(f.solve(x));
  const double accurate = backward_error(k, x, b);
  qd::Numeric g(s);
  REQUIRE(g.factor(k.values, k.reg));
  std::vector<double> y = b;
  REQUIRE(g.solve(y));
  CHECK(accurate < 1e-9);
  CHECK(accurate < 1e-3 * backward_error(k, y, b));
}

TEST_CASE("quasi-definite: double-double, the same bits for any threads")
{
  // large enough for the parallel factor and solve
  const Newton k = dispatch(
      {.stages = 90, .nodes = 150, .dense = 90, .spread = 5.0, .seed = 5});
  const auto b = random_rhs(k.n());
  std::vector<double> first;
  std::vector<double> pivots;
  for (const int threads : {1, 2, 3, 4, 8}) {
    CAPTURE(threads);
    const auto s = must_analyze(k, {.max_threads = threads});
    CHECK(s->stored_l() > 200000);
    qd::NumericDD f(s);
    f.set_executor(std::make_shared<gtlu::ThreadPool>(threads));
    for (int again = 0; again < 2; ++again) {
      REQUIRE(f.factor(k.values, k.reg));
      std::vector<double> x = b;
      REQUIRE(f.solve(x));
      CHECK(backward_error(k, x, b) < 1e-14);
      const std::vector<double> d(f.pivots().begin(), f.pivots().end());
      if (first.empty()) {
        first = x;
        pivots = d;
      }
      CHECK(x == first);
      CHECK(d == pivots);
    }
  }
}

TEST_CASE("quasi-definite: double-double pivots that are lost or wrong")
{
  // rows of the second block without D, in one column each: 0 + a^2 / h,
  // and a row nobody touches
  Newton k;
  k.n1 = 3;
  k.pattern.n = 5;
  k.pattern.col_ptr = {0, 2, 3, 4, 5, 6};
  k.pattern.row_idx = {0, 3, 1, 2, 3, 4};
  k.values = {-2.0, 1.0, 0.0, 3.0, 0.0, 0.0};
  k.reg.assign(5, 0.0);
  qd::NumericDD f(must_analyze(k, {}));
  REQUIRE(f.factor(k.values, k.reg));
  // h = 0 becomes -1, h = +3 its opposite, the empty row 1
  CHECK(f.stats().replaced == 3);
  CHECK(f.stats().max_shift == doctest::Approx(6.0));
  CHECK(f.pivots()[0] == doctest::Approx(-2.0));
  CHECK(f.pivots()[1] == doctest::Approx(-1.0));
  CHECK(f.pivots()[2] == doctest::Approx(-3.0));
  CHECK(f.pivots()[3] == doctest::Approx(0.5));
  CHECK(f.pivots()[4] == doctest::Approx(1.0));
  CHECK(f.pivot_shift()[2] == doctest::Approx(-6.0));

  // a D of the wrong sign is kept as it is, and counted
  k.values[4] = -7.0;
  k.values[5] = 2.0;
  REQUIRE(f.factor(k.values, k.reg));
  CHECK(f.pivots()[3] == doctest::Approx(-6.5));
  CHECK(f.stats().positive == 1);
  CHECK(f.stats().negative == 4);

  // the regularisation goes to the pivot
  k.reg[3] = 0.25;
  k.values[4] = 0.0;
  REQUIRE(f.factor(k.values, k.reg));
  CHECK(f.pivots()[3] == doctest::Approx(0.75));
}

TEST_CASE("quasi-definite: double-double, invalid input")
{
  Newton k = dispatch({.stages = 3, .nodes = 8});
  qd::NumericDD f(must_analyze(k, {}));
  std::vector<double> x(at(k.n()), 1.0);
  CHECK(f.solve(x).error().status == gtlu::Status::invalid);
  CHECK(f.factor(std::vector<double>(3), k.reg).error().status
        == gtlu::Status::invalid);
  CHECK(f.factor(k.values, std::vector<double>(3)).error().status
        == gtlu::Status::invalid);
  for (const double bad : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()})
  {
    for (const std::size_t entry : {std::size_t {0}, k.values.size() - 1}) {
      auto v = k.values;
      v[entry] = bad;
      CHECK(f.factor(v, k.reg).error().status == gtlu::Status::invalid_value);
      CHECK_FALSE(f.factored());
    }
  }
  REQUIRE(f.factor(k.values, {}));
  qd::NumericDD g(std::move(f));
  REQUIRE(g.solve(x));
  std::vector<double> few(2);
  CHECK(g.solve(few).error().status == gtlu::Status::invalid);
  CHECK_FALSE(std::ranges::any_of(x, [](double v) { return std::isnan(v); }));
}
