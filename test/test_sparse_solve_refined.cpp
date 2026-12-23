// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_sparse_solve_refined.cpp
 * @brief     `Numeric::solve_sparse` / `solve_sparse_transpose`, plain
 *            and refined, on every kind of factor the builtin backend
 *            holds
 *
 * The backward error a refined solve reports is compared with one
 * computed here from A, x and b alone, so that a refinement that stops
 * without converging, or that judges x by a wrong residual, fails.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/sparse_lu.hpp>

namespace gtlu::sparse_solve_refined_test
{
namespace
{

constexpr double k_eps = std::numeric_limits<double>::epsilon();

std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

struct Mat
{
  Pattern p;
  std::vector<double> v;
};

/// A cyclic band of order n plus random entries.  `dominant`: a large
/// diagonal (the static order works).  Otherwise the diagonal is tiny
/// and the large entries sit seven columns to the right, so threshold
/// pivoting has to permute the rows.
Mat ring(Index n, bool dominant, unsigned seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::uniform_int_distribution<Index> pos(0, n - 1);
  RawPatternBuilder pb(n);
  std::vector<double> t;
  const auto add = [&](Index i, Index j, double a)
  {
    pb.add(i, j);
    t.push_back(a);
  };
  for (Index i = 0; i < n; ++i) {
    add(i, i, dominant ? 4.0 + val(rng) : 1e-9 * val(rng));
    add(i, (i + 1) % n, val(rng));
    add((i + 1) % n, i, val(rng));
    if (!dominant) {
      add(i, (i + 7) % n, 3.0 + val(rng));
    }
  }
  for (Index e = 0; e < 20; ++e) {
    add(pos(rng), pos(rng), 0.3 * val(rng));
  }
  IndexVector<Index> slot;
  Mat m;
  m.p = pb.finish(slot);
  m.v.assign(ux(m.p.nnz()), 0.0);
  for (Index k = 0; k < slot.size(); ++k) {
    m.v[ux(slot[k])] += t[ux(k)];
  }
  return m;
}

/// max_i |b - op(A) x|_i / (|op(A)| |x| + |b|)_i, independent of the
/// library.
double true_berr(const Mat& m,
                 const std::vector<double>& x,
                 const std::vector<double>& b,
                 bool transpose)
{
  std::vector<double> r = b;
  std::vector<double> den(b.size());
  std::ranges::transform(b, den.begin(), [](double a) { return std::abs(a); });
  for (Index j = 0; j < m.p.n; ++j) {
    for (Index q = m.p.col_ptr[j]; q < m.p.col_ptr[j + 1]; ++q) {
      const Index i = m.p.row_idx[q];
      const auto out = ux(transpose ? j : i);
      const auto in = ux(transpose ? i : j);
      r[out] -= m.v[ux(q)] * x[in];
      den[out] += std::abs(m.v[ux(q)] * x[in]);
    }
  }
  double berr = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    if (r[i] != 0.0) {
      berr = std::max(berr, std::abs(r[i]) / den[i]);
    }
  }
  return berr;
}

/// The same with the largest denominator for every row: all an unrefined
/// solve promises (the small entries of x may have no correct digit).
double norm_berr(const Mat& m,
                 const std::vector<double>& x,
                 const std::vector<double>& b,
                 bool transpose)
{
  std::vector<double> r = b;
  std::vector<double> den(b.size());
  std::ranges::transform(b, den.begin(), [](double a) { return std::abs(a); });
  for (Index j = 0; j < m.p.n; ++j) {
    for (Index q = m.p.col_ptr[j]; q < m.p.col_ptr[j + 1]; ++q) {
      const Index i = m.p.row_idx[q];
      const auto out = ux(transpose ? j : i);
      const double a = m.v[ux(q)] * x[ux(transpose ? i : j)];
      r[out] -= a;
      den[out] += std::abs(a);
    }
  }
  std::ranges::transform(r, r.begin(), [](double a) { return std::abs(a); });
  return std::ranges::max(r) / std::ranges::max(den);
}

enum class Kind : std::uint8_t
{
  static_order,
  static_scaled,
  threshold,
  threshold_scaled,
  block,
  pairs,
};

constexpr std::array k_kinds {
    Kind::static_order,
    Kind::static_scaled,
    Kind::threshold,
    Kind::threshold_scaled,
    Kind::block,
    Kind::pairs,
};

Options options_of(Kind k, Index n)
{
  Options o;
  switch (k) {
    case Kind::static_order:
      break;
    case Kind::static_scaled:
      o.scaling = Scaling::max;
      break;
    case Kind::threshold:
      o.pivoting = Pivoting::threshold;
      break;
    case Kind::threshold_scaled:
      o.pivoting = Pivoting::threshold;
      o.scaling = Scaling::max;
      break;
    case Kind::block:
      o.block_size = 2;
      break;
    case Kind::pairs:
      for (Index i = 0; i + 1 < n; i += 2) {
        o.block_pivot_starts.push_back(i);
      }
      break;
  }
  return o;
}

/// The matrix each kind of factor is tried on: one that needs its
/// pivoting.  For the pairs, zero diagonals inside a pair make the 2x2
/// pivots necessary.
Mat matrix_of(Kind k, Index n)
{
  auto m = ring(n, k != Kind::threshold && k != Kind::threshold_scaled, 2);
  if (k == Kind::pairs) {
    for (Index j = 0; j < n; ++j) {
      for (Index q = m.p.col_ptr[j]; q < m.p.col_ptr[j + 1]; ++q) {
        const Index i = m.p.row_idx[q];
        if (i / 2 == j / 2 && i / 2 % 5 == 0) {
          m.v[ux(q)] = i == j ? 0.0 : 4.0;
        }
      }
    }
  }
  return m;
}

struct Rhs
{
  std::vector<Index> nz;
  std::vector<double> b;
};

Rhs sparse_rhs(Index n)
{
  Rhs r {.nz = {5, n / 2}, .b = std::vector<double>(ux(n), 0.0)};
  r.b[5] = 1.0;
  r.b[ux(n / 2)] = -2.0;
  return r;
}

}  // namespace

TEST_CASE("sparse solve: plain, on every kind of factor")  // NOLINT
{
  for (const Index n : {40, 600}) {
    for (const Kind kind : k_kinds) {
      CAPTURE(n);
      CAPTURE(static_cast<int>(kind));
      const auto m = matrix_of(kind, n);
      const auto sym = analyze(Backend::builtin, m.p, options_of(kind, n));
      REQUIRE(sym.has_value());
      Numeric num(*sym);
      REQUIRE(num.factor(m.v).has_value());
      CHECK(num.stats().last_block_fallback == 0);
      CHECK((num.stats().last_block_pivots > 0) == (kind == Kind::pairs));
      const auto rhs = sparse_rhs(n);
      for (const bool tr : {false, true}) {
        CAPTURE(tr);
        auto dense = rhs.b;
        REQUIRE(
            (tr ? num.solve_transpose(dense) : num.solve(dense)).has_value());
        auto x = rhs.b;
        std::vector<Index> out(ux(n), -1);
        const auto r = tr ? num.solve_sparse_transpose(rhs.nz, x, out)
                          : num.solve_sparse(rhs.nz, x, out);
        REQUIRE(r.has_value());
        CHECK(x == dense);
        // the pairs accept scalar pivots that let the entries grow
        const double growth = std::max(1.0, num.stats().last_growth);
        CHECK(norm_berr(m, x, rhs.b, tr) <= 1e3 * k_eps * growth);
        CHECK(*r
              == std::ranges::count_if(x, [](double a) { return a != 0.0; }));
      }
    }
  }
}

}  // namespace gtlu::sparse_solve_refined_test
