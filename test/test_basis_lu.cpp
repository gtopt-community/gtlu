// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_basis_lu.cpp
 * @brief     BasisLu: Markowitz factor, hypersparse FTRAN / BTRAN,
 *            Forrest–Tomlin and product-form updates, refactor on the
 *            current order, singular bases
 *
 * The matrices imitate LP bases: a share of unit (logical) columns and
 * structural columns with a few entries, kept nonsingular by one larger
 * entry per column on a random permutation.  Every solve is judged
 * against B itself by the normwise backward error
 * ||b − B x||_inf / (||B||_inf ||x||_inf + ||b||_inf) (Rigal–Gaches),
 * after k updates against a fresh factor of the current B as well.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <gtlu/basis_lu.hpp>

using namespace gtlu;

namespace basis_lu_test
{

namespace
{

// The private last step of a factorisation, for the test that repeats it:
// an explicit instantiation may name a private member.
template<auto Member>
struct FinishAccess
{
  friend void finish_again(BasisLu& lu) { (lu.*Member)(); }
};
void finish_again(BasisLu& lu);
template struct FinishAccess<&BasisLu::finish_factor>;

constexpr double k_eps = std::numeric_limits<double>::epsilon();

constexpr std::size_t ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

/// B as a list of columns (slot j = cols[j]), each (row, value) pairs.
struct Col
{
  std::vector<Index> rows;
  std::vector<double> vals;
};

struct Basis
{
  Index m {0};
  std::vector<Col> cols;
  // CSC copy for the factor
  std::vector<Index> col_ptr;
  std::vector<Index> row_idx;
  std::vector<double> values;

  void build()
  {
    col_ptr.assign(ux(m) + 1, 0);
    row_idx.clear();
    values.clear();
    for (Index j = 0; j < m; ++j) {
      const auto& c = cols[ux(j)];
      row_idx.insert(row_idx.end(), c.rows.begin(), c.rows.end());
      values.insert(values.end(), c.vals.begin(), c.vals.end());
      col_ptr[ux(j) + 1] = static_cast<Index>(row_idx.size());
    }
  }
  [[nodiscard]] CscView view() const
  {
    return {
        .n_rows = m,
        .n_cols = m,
        .col_ptr = col_ptr,
        .row_idx = row_idx,
        .values = values,
    };
  }
  /// y = B x (x by slot, y by row)
  void mul(const std::vector<double>& x, std::vector<double>& y) const
  {
    y.assign(ux(m), 0.0);
    for (Index j = 0; j < m; ++j) {
      const auto& c = cols[ux(j)];
      for (std::size_t t = 0; t < c.rows.size(); ++t) {
        y[ux(c.rows[t])] += c.vals[t] * x[ux(j)];
      }
    }
  }
  /// y = B^T x (x by row, y by slot)
  void mul_t(const std::vector<double>& x, std::vector<double>& y) const
  {
    y.assign(ux(m), 0.0);
    for (Index j = 0; j < m; ++j) {
      const auto& c = cols[ux(j)];
      for (std::size_t t = 0; t < c.rows.size(); ++t) {
        y[ux(j)] += c.vals[t] * x[ux(c.rows[t])];
      }
    }
  }
  [[nodiscard]] double norm_inf() const
  {
    std::vector<double> rs(ux(m), 0.0);
    for (const auto& c : cols) {
      for (std::size_t t = 0; t < c.rows.size(); ++t) {
        rs[ux(c.rows[t])] += std::abs(c.vals[t]);
      }
    }
    return *std::ranges::max_element(rs);
  }
};

/// A random column: `nz` entries (distinct rows), one of them `big` on
/// row `diag_row`.
[[nodiscard]] Col random_col(
    Index m, Index nz, Index diag_row, double big, std::mt19937& rng)
{
  std::uniform_int_distribution<Index> row(0, m - 1);
  std::uniform_real_distribution<double> val(0.2, 1.0);
  std::bernoulli_distribution sign(0.5);
  Col c;
  c.rows.push_back(diag_row);
  c.vals.push_back(big);
  while (std::cmp_less(c.rows.size(), nz)) {
    const Index r = row(rng);
    if (std::ranges::find(c.rows, r) != c.rows.end()) {
      continue;
    }
    c.rows.push_back(r);
    c.vals.push_back(sign(rng) ? val(rng) : -val(rng));
  }
  return c;
}

/// An LP-like basis: `logical_share` unit columns, the rest structural
/// with 2..max_nz entries; a random permutation carries the big entries.
[[nodiscard]] Basis random_basis(Index m,
                                 double logical_share,
                                 Index max_nz,
                                 std::uint32_t seed)
{
  std::mt19937 rng(seed);
  std::vector<Index> perm(ux(m));
  std::ranges::iota(perm, 0);
  std::ranges::shuffle(perm, rng);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::uniform_int_distribution<Index> nzd(2, std::max<Index>(2, max_nz));
  Basis b;
  b.m = m;
  for (Index j = 0; j < m; ++j) {
    if (u01(rng) < logical_share) {
      b.cols.push_back({.rows = {perm[ux(j)]}, .vals = {1.0}});
    } else {
      b.cols.push_back(
          random_col(m, std::min(m, nzd(rng)), perm[ux(j)], 2.5, rng));
    }
  }
  b.build();
  return b;
}

/// ||b − B x|| / (||B|| ||x|| + ||b||), x by slot, b by row.
[[nodiscard]] double resid(const Basis& b,
                           const std::vector<double>& x,
                           const std::vector<double>& rhs)
{
  std::vector<double> bx;
  b.mul(x, bx);
  double r = 0.0;
  double xn = 0.0;
  double bn = 0.0;
  for (Index i = 0; i < b.m; ++i) {
    r = std::max(r, std::abs(rhs[ux(i)] - bx[ux(i)]));
    xn = std::max(xn, std::abs(x[ux(i)]));
    bn = std::max(bn, std::abs(rhs[ux(i)]));
  }
  return r / ((b.norm_inf() * xn) + bn);
}

[[nodiscard]] double resid_t(const Basis& b,
                             const std::vector<double>& y,
                             const std::vector<double>& rhs)
{
  std::vector<double> bty;
  b.mul_t(y, bty);
  double r = 0.0;
  double yn = 0.0;
  double bn = 0.0;
  for (Index i = 0; i < b.m; ++i) {
    r = std::max(r, std::abs(rhs[ux(i)] - bty[ux(i)]));
    yn = std::max(yn, std::abs(y[ux(i)]));
    bn = std::max(bn, std::abs(rhs[ux(i)]));
  }
  // ||B^T||_inf = ||B||_1 >= the row bound used: a safe denominator
  return r / ((b.norm_inf() * yn) + bn);
}

void load(SparseVec& v, const std::vector<double>& d)
{
  v.clear();
  for (Index i = 0; i < v.size; ++i) {
    if (d[ux(i)] != 0.0) {
      v.push(i, d[ux(i)]);
    }
  }
}

[[nodiscard]] std::vector<double> dense_of(const SparseVec& v)
{
  return {v.array.begin(), v.array.end()};
}

/// The sparse vector invariant: listed = nonzero, no duplicates.
[[nodiscard]] bool consistent(const SparseVec& v)
{
  std::vector<int> seen(ux(v.size), 0);
  for (Index t = 0; t < v.count; ++t) {
    const Index i = v.index[t];
    if (seen[ux(i)]++ != 0 || v.array[i] == 0.0) {
      return false;
    }
  }
  for (Index i = 0; i < v.size; ++i) {
    if (v.array[i] != 0.0 && seen[ux(i)] == 0) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::vector<double> random_dense(Index m,
                                               Index nz,
                                               std::mt19937& rng)
{
  std::vector<double> d(ux(m), 0.0);
  std::uniform_int_distribution<Index> pos(0, m - 1);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  for (Index t = 0; t < nz; ++t) {
    d[ux(pos(rng))] = val(rng);
  }
  return d;
}

/// One simplex-like step: a random entering column, FTRAN, the leaving
/// slot by the largest |alpha| among a random sample (a ratio test
/// stand-in), update.  Returns the status; `b` follows the update when it
/// was applied.
[[nodiscard]] UpdateStatus simplex_step(BasisLu& lu,
                                        Basis& b,
                                        SparseVec& x,
                                        std::mt19937& rng)
{
  std::uniform_int_distribution<Index> row(0, b.m - 1);
  const Index nz = std::uniform_int_distribution<Index>(1, 4)(rng);
  Col a = random_col(b.m, std::min(b.m, nz), row(rng), 1.0, rng);
  x.clear();
  for (std::size_t t = 0; t < a.rows.size(); ++t) {
    x.push(a.rows[t], a.vals[t]);
  }
  lu.ftran(x, /*save_spike=*/true);
  double amax = 0.0;
  for (Index t = 0; t < x.count; ++t) {
    amax = std::max(amax, std::abs(x.array[x.index[t]]));
  }
  // among the entries >= 0.1 max, one at random
  std::vector<Index> cand;
  for (Index t = 0; t < x.count; ++t) {
    if (std::abs(x.array[x.index[t]]) >= 0.1 * amax) {
      cand.push_back(x.index[t]);
    }
  }
  REQUIRE_FALSE(cand.empty());
  const Index p = cand[ux(std::uniform_int_distribution<Index>(
      0, static_cast<Index>(cand.size()) - 1)(rng))];
  const UpdateStatus st = lu.update(x, p);
  if (st == UpdateStatus::ok || st == UpdateStatus::refactor_needed) {
    b.cols[ux(p)] = std::move(a);
    b.build();
  }
  return st;
}

/// Max backward error of FTRAN and BTRAN on `nrhs` random sparse
/// right-hand sides (sparse and dense paths).
[[nodiscard]] double check_solves(BasisLu& lu,
                                  const Basis& b,
                                  Index nrhs,
                                  std::mt19937& rng)
{
  double worst = 0.0;
  SparseVec v(b.m);
  for (Index k = 0; k < nrhs; ++k) {
    const auto rhs = random_dense(b.m, 1 + (k % 5), rng);
    load(v, rhs);
    lu.ftran(v);
    CHECK(consistent(v));
    worst = std::max(worst, resid(b, dense_of(v), rhs));
    load(v, rhs);
    lu.btran(v);
    CHECK(consistent(v));
    worst = std::max(worst, resid_t(b, dense_of(v), rhs));
    auto d = rhs;
    lu.ftran(std::span<double>(d));
    worst = std::max(worst, resid(b, d, rhs));
    d = rhs;
    lu.btran(std::span<double>(d));
    worst = std::max(worst, resid_t(b, d, rhs));
  }
  return worst;
}

}  // namespace

TEST_CASE("BasisLu: factor and solves on random LP-like bases")  // NOLINT
{
  Index max_kernel = 0;
  for (const Index m : {1, 2, 5, 30, 200, 1000}) {
    for (const double logical : {0.0, 0.5, 0.9}) {
      CAPTURE(m);
      CAPTURE(logical);
      auto b = random_basis(m, logical, 5, static_cast<std::uint32_t>(m));
      BasisLu lu;
      REQUIRE(lu.factor(b.view()).has_value());
      CHECK(lu.factored());
      CHECK(lu.dim() == m);
      CHECK(lu.stats().pivot_ratio > 0.0);
      max_kernel = std::max(max_kernel, lu.stats().kernel_dim);
      // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
      std::mt19937 rng(7);
      // the solves drop values at the drop tolerance (1e-14) inside the
      // triangular stages, as at the end: a few eps more than exact
      CHECK(check_solves(lu, b, 10, rng) <= 4e3 * k_eps);
    }
  }
  // the structural-only bases leave a kernel for the Markowitz search
  CHECK(max_kernel > 100);
}

TEST_CASE("BasisLu: hypersparse and dense sweeps agree")  // NOLINT
{
  auto b = random_basis(2000, 0.6, 4, 11);
  BasisLu hyper(BasisLuOptions {.solve_mode = SolveMode::hypersparse});
  BasisLu dense(BasisLuOptions {.solve_mode = SolveMode::dense});
  BasisLu automatic;
  REQUIRE(hyper.factor(b.view()).has_value());
  REQUIRE(dense.factor(b.view()).has_value());
  REQUIRE(automatic.factor(b.view()).has_value());
  std::mt19937 rng(3);  // NOLINT(bugprone-random-generator-seed) reproducible
  SparseVec vh(b.m);
  SparseVec vd(b.m);
  SparseVec va(b.m);
  Index bitwise = 0;
  const Index trials = 50;
  for (Index k = 0; k < trials; ++k) {
    const auto rhs = random_dense(b.m, 1 + (k % 3), rng);
    for (const bool transpose : {false, true}) {
      load(vh, rhs);
      load(vd, rhs);
      load(va, rhs);
      if (transpose) {
        hyper.btran(vh);
        dense.btran(vd);
        automatic.btran(va);
      } else {
        hyper.ftran(vh);
        dense.ftran(vd);
        automatic.ftran(va);
      }
      CHECK(consistent(vh));
      CHECK(consistent(vd));
      CHECK(vh.count == vd.count);
      double diff = 0.0;
      double scale = 0.0;
      for (Index i = 0; i < b.m; ++i) {
        diff = std::max(diff, std::abs(vh.array[i] - vd.array[i]));
        diff = std::max(diff, std::abs(va.array[i] - vd.array[i]));
        scale = std::max(scale, std::abs(vd.array[i]));
      }
      CHECK(diff <= 1e3 * k_eps * std::max(1.0, scale));
      bitwise += diff == 0.0 ? 1 : 0;
    }
  }
  // the same operations in the same per-entry order on these near-
  // triangular bases: bit-for-bit in (almost) every case
  CHECK(bitwise >= trials);
  CHECK(hyper.stats().hyper_stages > 0);
  CHECK(dense.stats().hyper_stages == 0);
}

TEST_CASE("BasisLu: solve hints keep the kinds of solve apart")  // NOLINT
{
  // the simplex interleaves very sparse solves (the entering column)
  // with dense ones (the DSE row): one shared density average makes the
  // sparse ones sweep densely; a stream per kind keeps them hypersparse
  auto b = random_basis(2000, 0.6, 4, 31);
  BasisLu shared;
  BasisLu streams;
  BasisLu dense(BasisLuOptions {.solve_mode = SolveMode::dense});
  REQUIRE(shared.factor(b.view()).has_value());
  REQUIRE(streams.factor(b.view()).has_value());
  REQUIRE(dense.factor(b.view()).has_value());
  std::mt19937 rng(5);  // NOLINT(bugprone-random-generator-seed) reproducible
  SparseVec vs(b.m);
  SparseVec vt(b.m);
  SparseVec vd(b.m);
  std::int64_t sparse_hyper_shared = 0;
  std::int64_t sparse_hyper_streams = 0;
  for (Index k = 0; k < 60; ++k) {
    const bool sparse_kind = (k % 2) == 0;
    const auto rhs = random_dense(b.m, sparse_kind ? 1 : b.m / 2, rng);
    load(vs, rhs);
    load(vt, rhs);
    load(vd, rhs);
    const auto hs0 = shared.stats().hyper_stages;
    const auto ht0 = streams.stats().hyper_stages;
    shared.ftran(vs);
    streams.ftran(
        vt, /*save_spike=*/false, SolveHint {.stream = sparse_kind ? 1U : 2U});
    dense.ftran(vd);
    if (sparse_kind) {
      sparse_hyper_shared += shared.stats().hyper_stages - hs0;
      sparse_hyper_streams += streams.stats().hyper_stages - ht0;
    }
    double diff = 0.0;
    double scale = 0.0;
    for (Index i = 0; i < b.m; ++i) {
      diff = std::max(diff, std::abs(vs.array[i] - vd.array[i]));
      diff = std::max(diff, std::abs(vt.array[i] - vd.array[i]));
      scale = std::max(scale, std::abs(vd.array[i]));
    }
    CHECK(diff <= 1e3 * k_eps * std::max(1.0, scale));
    CHECK(consistent(vt));
  }
  CHECK(sparse_hyper_streams > sparse_hyper_shared);

  // a caller's expected density replaces the averages: 1 forces the
  // dense sweeps, 0 lets a sparse right-hand side search
  const auto rhs = random_dense(b.m, 1, rng);
  load(vt, rhs);
  auto h0 = streams.stats().hyper_stages;
  streams.ftran(vt, /*save_spike=*/false, SolveHint {.expected_density = 1.0});
  CHECK(streams.stats().hyper_stages == h0);
  load(vt, rhs);
  h0 = streams.stats().hyper_stages;
  streams.btran(vt, SolveHint {.expected_density = 0.0, .stream = 3});
  CHECK(streams.stats().hyper_stages > h0);
  // an out-of-range stream is clamped, not an out-of-bounds access
  load(vt, rhs);
  streams.ftran(vt, /*save_spike=*/false, SolveHint {.stream = 99});
  CHECK(consistent(vt));
}

TEST_CASE("BasisLu: in-solve drop on and off agree")  // NOLINT
{
  auto b = random_basis(1500, 0.3, 5, 21);
  BasisLu on;
  BasisLu off(BasisLuOptions {.drop_in_solves = false});
  REQUIRE(on.factor(b.view()).has_value());
  REQUIRE(off.factor(b.view()).has_value());
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rng(5);
  SparseVec v1(b.m);
  SparseVec v2(b.m);
  for (Index k = 0; k < 40; ++k) {
    const auto rhs = random_dense(b.m, 1 + (k % 7), rng);
    for (const bool transpose : {false, true}) {
      load(v1, rhs);
      load(v2, rhs);
      if (transpose) {
        on.btran(v1);
        off.btran(v2);
      } else {
        on.ftran(v1);
        off.ftran(v2);
      }
      CHECK(consistent(v1));
      CHECK(consistent(v2));
      double diff = 0.0;
      double scale = 0.0;
      for (Index i = 0; i < b.m; ++i) {
        diff = std::max(diff, std::abs(v1.array[i] - v2.array[i]));
        scale = std::max(scale, std::abs(v2.array[i]));
      }
      // only values at the drop level (1e-14 · scale) may differ
      CHECK(diff <= 1e-12 * std::max(1.0, scale));
    }
  }
}

TEST_CASE("BasisLu: cancellation test of the solves")  // NOLINT
{
  auto b = random_basis(1500, 0.3, 6, 23);
  BasisLu on(BasisLuOptions {.update_limit = 30});
  BasisLu off(BasisLuOptions {.update_limit = 30, .roundoff_drop = 0.0});
  REQUIRE(on.factor(b.view()).has_value());
  REQUIRE(off.factor(b.view()).has_value());
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rng(8);
  SparseVec v1(b.m);
  SparseVec v2(b.m);
  std::int64_t nnz_on = 0;
  std::int64_t nnz_off = 0;
  for (Index k = 0; k < 60; ++k) {
    const auto rhs = random_dense(b.m, 1 + (k % 9), rng);
    for (const bool transpose : {false, true}) {
      load(v1, rhs);
      load(v2, rhs);
      if (transpose) {
        on.btran(v1);
        off.btran(v2);
      } else {
        on.ftran(v1);
        off.ftran(v2);
      }
      CHECK(consistent(v1));
      nnz_on += v1.count;
      nnz_off += v2.count;
      double vmax = 0.0;
      for (Index i = 0; i < b.m; ++i) {
        vmax = std::max(vmax, std::abs(v2.array[i]));
      }
      // only roundoff differs: a zeroed entry was roundoff, and so is
      // what it would have added to the others
      bool close = true;
      for (Index i = 0; i < b.m; ++i) {
        close = close && std::abs(v1.array[i] - v2.array[i]) <= 1e-9 * vmax;
      }
      CHECK(close);
    }
  }
  CHECK(nnz_on <= nnz_off);
  // a simplex path with updates keeps the solves accurate
  SparseVec x(b.m);
  for (Index k = 0; k < 80; ++k) {
    if (simplex_step(on, b, x, rng) != UpdateStatus::ok) {
      REQUIRE(on.factor(b.view()).has_value());
    }
  }
  CHECK(check_solves(on, b, 10, rng) < 1e-9);
}

TEST_CASE("BasisLu: an entry small by the data is kept")  // NOLINT
{
  SUBCASE("a right-hand side with a range of 1e20")
  {
    // B = [1 0 0; 1 1 0; 0 0 1], b = (1e10, 1e10, 1e-10): x = (1e10, 0,
    // 1e-10); a floor relative to max |x| (c · eps · 1e10 = 2e-3) would
    // drop x_2, which no cancellation produced; x_1 is an exact
    // cancellation
    Basis b;
    b.m = 3;
    b.cols = {
        {.rows = {0, 1}, .vals = {1.0, 1.0}},
        {.rows = {1}, .vals = {1.0}},
        {.rows = {2}, .vals = {1.0}},
    };
    b.build();
    BasisLu lu;
    REQUIRE(lu.factor(b.view()).has_value());
    for (const bool transpose : {false, true}) {
      // B^T = [1 1 0; 0 1 0; 0 0 1]: b = (1e10, 0, 1e-10) gives the
      // same x
      SparseVec v(3);
      load(v, {1e10, transpose ? 0.0 : 1e10, 1e-10});
      if (transpose) {
        lu.btran(v);
      } else {
        lu.ftran(v);
      }
      CHECK(consistent(v));
      CHECK(v.count == 2);
      CHECK(v.array[0] == doctest::Approx(1e10));
      CHECK(v.array[1] == 0.0);
      CHECK(v.array[2] == doctest::Approx(1e-10).epsilon(1e-12));
    }
  }
  SUBCASE("cancellation residue is dropped")
  {
    // B = [1 0; 1 1], b = (0.1 · 3 · 1e4, 3000): x_1 = 3000 −
    // 3000.0000000000005 = −4.5e-13 (above the absolute drop tolerance),
    // the rounding error of 0.1 · 3, 1.5e-16 relative to the terms:
    // dropped with c = 1e3, kept with c = 0
    Basis b;
    b.m = 2;
    b.cols = {
        {.rows = {0, 1}, .vals = {1.0, 1.0}},
        {.rows = {1}, .vals = {1.0}},
    };
    b.build();
    const double big = 0.1 * 3.0 * 1e4;
    REQUIRE(big != 3000.0);
    for (const double c : {1e3, 0.0}) {
      BasisLu lu(BasisLuOptions {.roundoff_drop = c});
      REQUIRE(lu.factor(b.view()).has_value());
      SparseVec v(2);
      load(v, {big, 3000.0});
      lu.ftran(v);
      CHECK(consistent(v));
      CHECK(v.count == (c > 0.0 ? 1 : 2));
    }
  }
  SUBCASE("HiGHS Factor-zero-col-pivot-tolerance")
  {
    // The scaled [A | I] and basis of the last INVERT HiGHS's unit test
    // makes (matrix range 1e13), with the solves the dual simplex asked
    // for there.  The FTRAN of the entering column has the exact result
    // (-2441406249.99951171875, 0, -0.5, -2^-12, 0): a floor relative to
    // max |x| or to the input (both 2.4e9) dropped -2^-12, and HiGHS then
    // stopped on excessive primal values.  The references come from an
    // exact rational solve.
    const std::vector<Index> cp {0, 4, 8, 11, 14};
    const std::vector<Index> ri {0, 2, 3, 4, 0, 2, 3, 4, 0, 1, 4, 1, 2, 4};
    const std::vector<double> va {
        0x1p-10,
        -512.0,
        1464.84375,
        -1024.0,
        -2328.3064365386963,
        0x1p-12,
        -0.0006984921637922525,
        0x1p-11,
        0x1p-11,
        0.5,
        -2048.0,
        2.384185791015625,
        -2441.40625,
        0x1p-11,
    };
    const CscView a {
        .n_rows = 5,
        .n_cols = 4,
        .col_ptr = cp,
        .row_idx = ri,
        .values = va,
    };
    const std::vector<Index> basic {4, 3, 0, 7, 2};
    struct Solve
    {
      bool transpose;
      std::vector<double> rhs;
      std::vector<double> exact;
    };
    const std::vector<Solve> solves {
        {
            .transpose = true,
            .rhs = {0x1.5954f6b7bc314p-30,
                    0.0,
                    0x1.f57442e321637p-20,
                    0x1.651a1f4496cf2p-30,
                    0x1.3b0df1d1dc09cp-20},
            .exact = {0x1.5954f6b7bc314p-30,
                      0x1.bd1932e904590p-21,
                      0x1.bd19303d3eeb7p-31,
                      0x1.651a1f4496cf2p-30,
                      -0x1.978f3499e67b8p-32},
        },
        {
            .transpose = false,
            .rhs = {0.0, 0.0, 0.0, 0.0, 512.0},
            .exact = {0x1.fffffee1ab3a3p-13,
                      0x1.1e54c5d2668a5p-5,
                      -0x1.555554967226dp-3,
                      0x1.e847feeeeeef8p+7,
                      -0x1.555554967226dp-3},
        },
        {
            .transpose = true,
            .rhs = {0.0, 0.0, 0.0, 4096.0, 0.0},
            .exact = {0.0,
                      0x1.e847feeeeeef8p+22,
                      0x1.e848008888884p+12,
                      4096.0,
                      0x1.e847feeeeeef8p+10},
        },
        {
            .transpose = false,
            .rhs = {-0x1.2309ce54p+31, 0.0, 256.0, -0x1.6e3608p+9, 512.0},
            .exact = {-0x1.2309ce53ffc00p+31, 0.0, -0.5, -0x1p-12, 0.0},
        },
        {
            .transpose = false,
            .rhs = {0.0,
                    0x1.e847feeeeeef9p+22,
                    0x1.e848008888885p+12,
                    4096.0,
                    0x1.e847feeeeeef6p+10},
            .exact = {0x1.e8481f21dce52p+12,
                      0x1.111108682e1d7p+21,
                      -0x1.458569871949cp+23,
                      0x1.d1a96f0368a6cp+33,
                      0x1.458567d8ab5cbp+22},
        },
    };
    for (const double c : {1e3, 1e6}) {
      BasisLu lu(BasisLuOptions {.roundoff_drop = c});
      REQUIRE(lu.factor(a, basic).has_value());
      for (const auto& s : solves) {
        SparseVec v(5);
        load(v, s.rhs);
        if (s.transpose) {
          lu.btran(v);
        } else {
          lu.ftran(v, !s.transpose);
        }
        CHECK(consistent(v));
        for (Index i = 0; i < 5; ++i) {
          const double e = s.exact[ux(i)];
          // every entry to a relative 1e-9 (the basis has a condition
          // number near 1e7), zeros stay zeros
          CHECK(std::abs(v.array[i] - e) <= 1e-9 * std::abs(e));
        }
      }
    }
  }
}

TEST_CASE("BasisLu: search budget bails out to the dense sweeps")  // NOLINT
{
  // a tiny budget makes every hypersparse search stop: the dense sweeps
  // over the work lists must give the same answers as unbounded searches
  auto b = random_basis(2000, 0.5, 4, 13);
  BasisLu tight(BasisLuOptions {.hyper_density = 0.5, .hyper_budget = 1e-3});
  BasisLu hyper(BasisLuOptions {.solve_mode = SolveMode::hypersparse});
  REQUIRE(tight.factor(b.view()).has_value());
  REQUIRE(hyper.factor(b.view()).has_value());
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rng(9);
  SparseVec vt(b.m);
  SparseVec vh(b.m);
  for (Index k = 0; k < 30; ++k) {
    const auto rhs = random_dense(b.m, 1 + (k % 4), rng);
    for (const bool transpose : {false, true}) {
      load(vt, rhs);
      load(vh, rhs);
      if (transpose) {
        tight.btran(vt);
        hyper.btran(vh);
      } else {
        tight.ftran(vt);
        hyper.ftran(vh);
      }
      CHECK(consistent(vt));
      CHECK(vt.count == vh.count);
      double diff = 0.0;
      double scale = 0.0;
      for (Index i = 0; i < b.m; ++i) {
        diff = std::max(diff, std::abs(vt.array[i] - vh.array[i]));
        scale = std::max(scale, std::abs(vh.array[i]));
      }
      CHECK(diff <= 1e3 * k_eps * std::max(1.0, scale));
    }
  }
  CHECK(tight.stats().hyper_bailouts > 0);
  CHECK(hyper.stats().hyper_bailouts == 0);
}

TEST_CASE("BasisLu: dense work lists through Forrest-Tomlin updates")  // NOLINT
{
  // the work lists of the dense sweeps grow with the updates (a new U
  // column, a U row that was empty): dense and hypersparse runs of the
  // same update sequence must keep agreeing
  auto b = random_basis(400, 0.7, 4, 17);
  auto bd = b;
  BasisLu dense(BasisLuOptions {.solve_mode = SolveMode::dense});
  REQUIRE(dense.factor(b.view()).has_value());
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rng(23);
  SparseVec x(b.m);
  Index applied = 0;
  for (Index step = 0; step < 60; ++step) {
    const UpdateStatus st = simplex_step(dense, bd, x, rng);
    if (st == UpdateStatus::ok) {
      ++applied;
    } else {
      REQUIRE(dense.factor(bd.view()).has_value());
    }
    // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
    std::mt19937 r2(static_cast<std::uint32_t>(step));
    CHECK(check_solves(dense, bd, 3, r2) <= 1e5 * k_eps);
  }
  CHECK(applied > 30);
  // right-hand sides that miss every row eta skip the R stage: the
  // solves above still met the residual bound
  CHECK(dense.stats().eta_skips > 0);
}

TEST_CASE(
    "BasisLu: rejected row singletons are parked, pivots found")  // NOLINT
{
  // rows whose only candidates fail the threshold test: the Markowitz
  // search parks them and must still pivot every row (here the small
  // entries sit in a dense block with large entries in the same columns)
  const Index m = 60;
  Basis b;
  b.m = m;
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rng(31);
  std::uniform_real_distribution<double> val(0.5, 1.0);
  for (Index j = 0; j < m; ++j) {
    Col c;
    for (Index i = 0; i < m; ++i) {
      if (i == j || (i + j) % 3 == 0) {
        c.rows.push_back(i);
        // row i < m / 2 has tiny entries off its diagonal
        const bool tiny_row = i < m / 2 && i != j;
        c.vals.push_back(tiny_row ? 1e-6 * val(rng)
                                  : val(rng) + (i == j ? 1.0 : 0.0));
      }
    }
    b.cols.push_back(std::move(c));
  }
  b.build();
  BasisLu lu(BasisLuOptions {.pivot_threshold = 0.5});
  REQUIRE(lu.factor(b.view()).has_value());
  CHECK(lu.stats().rank_deficiency == 0);
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 r2(1);
  CHECK(check_solves(lu, b, 10, r2) <= 1e4 * k_eps);
}

TEST_CASE("BasisLu: pivots moved again and again, all solve modes")  // NOLINT
{
  // few slots replaced many times: values follow a chain of moves in the
  // R stage, and row etas read positions that moved before.  All modes do
  // the same operations in the same order, hence the same bits; the
  // sizes straddle one and several words of the queue's second level.
  for (const Index m : {60, 700, 4500, 9000}) {
    CAPTURE(m);
    // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
    std::mt19937 rng(static_cast<std::uint32_t>(m) + 5);
    auto b = random_basis(m, 0.6, 4, static_cast<std::uint32_t>(m) + 3);
    std::vector<BasisLu> lus;
    lus.reserve(3);
    for (const auto mode :
         {SolveMode::hypersparse, SolveMode::dense, SolveMode::automatic})
    {
      BasisLuOptions opts;
      opts.solve_mode = mode;
      opts.update_limit = 200;
      lus.emplace_back(opts);
    }
    for (auto& lu : lus) {
      REQUIRE(lu.factor(b.view()).has_value());
    }
    std::uniform_int_distribution<Index> hot(0, 7);
    std::uniform_int_distribution<Index> any(0, m - 1);
    std::vector<SparseVec> v(lus.size(), SparseVec(m));
    const auto solve_all = [&](const std::vector<double>& rhs, bool transpose)
    {
      for (std::size_t k = 0; k < lus.size(); ++k) {
        load(v[k], rhs);
        if (transpose) {
          lus[k].btran(v[k]);
        } else {
          lus[k].ftran(v[k]);
        }
        CHECK(consistent(v[k]));
      }
      CHECK(dense_of(v[0]) == dense_of(v[1]));
      CHECK(dense_of(v[0]) == dense_of(v[2]));
      const auto x = dense_of(v[0]);
      CHECK((transpose ? resid_t(b, x, rhs) : resid(b, x, rhs)) < 1e-11);
    };
    Index moves = 0;
    std::vector<Index> hot_rows;
    hot_rows.reserve(8);
    for (Index t = 0; t < 8; ++t) {
      hot_rows.push_back(b.cols[ux(t)].rows.front());
    }
    for (Index step = 0; step < 120; ++step) {
      const Index p = hot(rng);
      auto a = random_col(m, 3, hot_rows[ux(p)], 2.5, rng);
      a.rows.push_back(hot_rows[ux((p + 1) % 8)]);
      a.vals.push_back(0.3);
      if (std::ranges::count(a.rows, a.rows.back()) > 1) {
        continue;
      }
      std::vector<double> rhs(ux(m), 0.0);
      for (std::size_t t = 0; t < a.rows.size(); ++t) {
        rhs[ux(a.rows[t])] = a.vals[t];
      }
      std::vector<UpdateStatus> st;
      st.reserve(lus.size());
      for (std::size_t k = 0; k < lus.size(); ++k) {
        load(v[k], rhs);
        lus[k].ftran(v[k], /*save_spike=*/true);
        if (std::abs(v[k].array[p]) < 1e-3) {
          break;
        }
        st.push_back(lus[k].update(v[k], p));
      }
      if (st.empty()) {
        continue;
      }
      REQUIRE(st.size() == lus.size());
      CHECK(std::ranges::count(st, st.front()) == 3);
      if (st.front() != UpdateStatus::ok) {
        break;
      }
      ++moves;
      b.cols[ux(p)] = std::move(a);
      b.build();
      // unit vectors on the hot rows / slots, and a mixed one
      std::vector<double> e(ux(m), 0.0);
      e[ux(hot_rows[ux(hot(rng))])] = 1.0;
      solve_all(e, /*transpose=*/false);
      e[ux(any(rng))] = -0.5;
      solve_all(e, /*transpose=*/false);
      std::ranges::fill(e, 0.0);
      e[ux(hot(rng))] = 1.0;
      solve_all(e, /*transpose=*/true);
    }
    CHECK(moves > 30);
    CHECK(lus[0].stats().dense_stages == 0);
    CHECK(lus[1].stats().hyper_stages == 0);
  }
}

TEST_CASE("BasisLu: hypersparse bit-for-bit on a triangular chain")  // NOLINT
{
  // lower bidiagonal: every entry of L / U has one predecessor, the
  // operation order is forced
  const Index m = 500;
  Basis b;
  b.m = m;
  for (Index j = 0; j < m; ++j) {
    Col c;
    c.rows.push_back(j);
    c.vals.push_back(1.5 + (0.001 * j));
    if (j + 1 < m) {
      c.rows.push_back(j + 1);
      c.vals.push_back(-0.7);
    }
    b.cols.push_back(c);
  }
  b.build();
  BasisLu hyper(BasisLuOptions {.solve_mode = SolveMode::hypersparse});
  BasisLu dense(BasisLuOptions {.solve_mode = SolveMode::dense});
  REQUIRE(hyper.factor(b.view()).has_value());
  REQUIRE(dense.factor(b.view()).has_value());
  SparseVec vh(m);
  SparseVec vd(m);
  for (const Index at : {0, 17, 250, 499}) {
    vh.clear();
    vd.clear();
    vh.push(at, 1.0);
    vd.push(at, 1.0);
    hyper.ftran(vh);
    dense.ftran(vd);
    CHECK(std::ranges::equal(vh.array, vd.array));
    vh.clear();
    vd.clear();
    vh.push(at, 1.0);
    vd.push(at, 1.0);
    hyper.btran(vh);
    dense.btran(vd);
    CHECK(std::ranges::equal(vh.array, vd.array));
  }
}

TEST_CASE("BasisLu: factor of [A | I] with a basic list")  // NOLINT
{
  // A 4 x 3, basic = {struct 0, logical 1, struct 2, logical 3}
  const std::vector<Index> cp {0, 2, 4, 6};
  const std::vector<Index> ri {0, 2, 1, 3, 2, 0};
  const std::vector<double> va {2.0, 1.0, -1.0, 3.0, 4.0, 1.5};
  const CscView a {
      .n_rows = 4,
      .n_cols = 3,
      .col_ptr = cp,
      .row_idx = ri,
      .values = va,
  };
  const std::vector<Index> basic {0, 3 + 1, 2, 3 + 3};
  BasisLu lu;
  REQUIRE(lu.factor(a, basic).has_value());
  // B = [a0, e1, a2, e3]
  Basis b;
  b.m = 4;
  b.cols = {
      {.rows = {0, 2}, .vals = {2.0, 1.0}},
      {.rows = {1}, .vals = {1.0}},
      {.rows = {2, 0}, .vals = {4.0, 1.5}},
      {.rows = {3}, .vals = {1.0}},
  };
  b.build();
  std::mt19937 rng(1);  // NOLINT(bugprone-random-generator-seed) reproducible
  CHECK(check_solves(lu, b, 8, rng) <= 1e3 * k_eps);
  // bad input
  const std::vector<Index> bad {0, 1, 2, 99};
  const auto r = lu.factor(a, bad);
  REQUIRE_FALSE(r.has_value());
  CHECK(r.error().status == Status::invalid);
}

TEST_CASE("BasisLu: a malformed matrix is refused, not gathered")  // NOLINT
{
  // HiGHS's gtlu_basis restored a corrupted saved INVERT (one col_ptr
  // entry overwritten): the gather sized its storage from the bad
  // col_ptr and wrote past it.  Every malformed view is now an error,
  // and the object stays usable.
  const std::vector<Index> cp {0, 2, 3, 5};
  const std::vector<Index> ri {0, 1, 1, 2, 0};
  const std::vector<double> va {2.0, 1.0, 3.0, 4.0, 1.0};
  const CscView good {
      .n_rows = 3,
      .n_cols = 3,
      .col_ptr = cp,
      .row_idx = ri,
      .values = va,
  };
  BasisLu lu;
  REQUIRE(lu.factor(good).has_value());

  SUBCASE("col_ptr not monotone")
  {
    const std::vector<Index> bad_cp {0, 4, 1, 5};
    const CscView b {
        .n_rows = 3,
        .n_cols = 3,
        .col_ptr = bad_cp,
        .row_idx = ri,
        .values = va,
    };
    const auto r = lu.factor(b);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid);
    CHECK_FALSE(lu.factored());
    const auto rr = lu.refactor(b);
    REQUIRE_FALSE(rr.has_value());
    CHECK(rr.error().status == Status::invalid);
  }
  SUBCASE("col_ptr past the entries")
  {
    const std::vector<Index> bad_cp {0, 2, 3, 9};
    const CscView b {
        .n_rows = 3,
        .n_cols = 3,
        .col_ptr = bad_cp,
        .row_idx = ri,
        .values = va,
    };
    const auto r = lu.factor(b);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid);
  }
  SUBCASE("row index out of range")
  {
    const std::vector<Index> bad_ri {0, 1, 3, 2, 0};
    const CscView b {
        .n_rows = 3,
        .n_cols = 3,
        .col_ptr = cp,
        .row_idx = bad_ri,
        .values = va,
    };
    const auto r = lu.factor(b);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid);
    // [A | I] form: the same bad structural column through a basic list
    const std::vector<Index> basic {0, 1, 2};
    const auto ra = lu.factor(b, basic);
    REQUIRE_FALSE(ra.has_value());
    CHECK(ra.error().status == Status::invalid);
  }
  // still usable afterwards
  REQUIRE(lu.factor(good).has_value());
  CHECK(lu.factored());
}

TEST_CASE(
    "BasisLu: Forrest–Tomlin updates agree with a fresh factor")  // NOLINT
{
  for (const Index m : {10, 100, 800}) {
    for (const UpdateMethod method :
         {UpdateMethod::forrest_tomlin, UpdateMethod::product_form})
    {
      CAPTURE(m);
      CAPTURE(static_cast<int>(method));
      auto b = random_basis(m, 0.5, 4, static_cast<std::uint32_t>(m + 1));
      BasisLu lu(BasisLuOptions {.update = method, .update_limit = 1000});
      REQUIRE(lu.factor(b.view()).has_value());
      std::mt19937 rng(static_cast<std::uint32_t>(
          m));  // NOLINT(bugprone-random-generator-seed)
      SparseVec x(m);
      Index applied = 0;
      for (Index k = 0; k < 60; ++k) {
        const auto st = simplex_step(lu, b, x, rng);
        if (st == UpdateStatus::unstable) {
          REQUIRE(lu.factor(b.view()).has_value());
          continue;
        }
        ++applied;
        if (st == UpdateStatus::refactor_needed) {
          // the update file outgrew the factors (small m): refactor
          REQUIRE(lu.refactor(b.view()).has_value());
          continue;
        }
        REQUIRE(st == UpdateStatus::ok);
        if (k % 10 == 9) {
          CHECK(check_solves(lu, b, 4, rng) <= 1e-12);
        }
      }
      CHECK(applied > 40);
      // end on an updated factor (the last step may have refactored)
      while (lu.updates_since_factor() == 0) {
        const auto st = simplex_step(lu, b, x, rng);
        if (st != UpdateStatus::ok) {
          REQUIRE(lu.factor(b.view()).has_value());
        }
      }
      const double upd = check_solves(lu, b, 10, rng);
      BasisLu fresh;
      REQUIRE(fresh.factor(b.view()).has_value());
      const double ref = check_solves(fresh, b, 10, rng);
      CHECK(upd <= 1e-12);
      CHECK(ref <= 1e3 * k_eps);
      // the same solution from the updated and the fresh factors
      SparseVec v1(m);
      SparseVec v2(m);
      const auto rhs = random_dense(m, 3, rng);
      load(v1, rhs);
      load(v2, rhs);
      lu.ftran(v1);
      fresh.ftran(v2);
      double diff = 0.0;
      double scale = 1.0;
      for (Index i = 0; i < m; ++i) {
        diff = std::max(diff, std::abs(v1.array[i] - v2.array[i]));
        scale = std::max(scale, std::abs(v2.array[i]));
      }
      CHECK(diff <= 1e-9 * scale);
    }
  }
}

TEST_CASE("BasisLu: update limit asks for a refactor")  // NOLINT
{
  auto b = random_basis(200, 0.5, 4, 5);
  BasisLu lu(BasisLuOptions {.update_limit = 5});
  REQUIRE(lu.factor(b.view()).has_value());
  std::mt19937 rng(9);  // NOLINT(bugprone-random-generator-seed) reproducible
  SparseVec x(b.m);
  Index n = 0;
  UpdateStatus st = UpdateStatus::ok;
  while (n < 50) {
    st = simplex_step(lu, b, x, rng);
    if (st == UpdateStatus::unstable) {
      REQUIRE(lu.factor(b.view()).has_value());
      continue;
    }
    ++n;
    if (st == UpdateStatus::refactor_needed) {
      break;
    }
  }
  CHECK(st == UpdateStatus::refactor_needed);
  CHECK(lu.updates_since_factor() == 5);
  // the factors are still valid (the caller may solve before refactoring)
  CHECK(check_solves(lu, b, 4, rng) <= 1e-12);
  REQUIRE(lu.refactor(b.view()).has_value());
  CHECK(lu.updates_since_factor() == 0);
  CHECK(check_solves(lu, b, 4, rng) <= 1e3 * k_eps);
}

TEST_CASE("BasisLu: instability trigger on crafted bad pivots")  // NOLINT
{
  for (const UpdateMethod method :
       {UpdateMethod::forrest_tomlin, UpdateMethod::product_form})
  {
    CAPTURE(static_cast<int>(method));
    auto b = random_basis(50, 0.3, 4, 21);
    BasisLu lu(BasisLuOptions {.update = method});
    REQUIRE(lu.factor(b.view()).has_value());
    std::mt19937 rng(2);  // NOLINT(bugprone-random-generator-seed) reproducible
    SparseVec x(b.m);

    SUBCASE("entering column nearly equal to another basic column")
    {
      // a_q = B e_3 + 1e-14 e_7 (as B x with x = e_3 + 1e-14 B^-1 e_7):
      // replacing slot 7's column makes B nearly singular, alpha_7 tiny
      const Index p = 7;
      std::vector<double> xs(ux(b.m), 0.0);
      xs[3] = 1.0;
      xs[ux(p)] = 1e-14;
      std::vector<double> aq;
      b.mul(xs, aq);
      load(x, aq);
      lu.ftran(x, /*save_spike=*/true);
      CHECK(std::abs(x.array[p]) < 1e-12);
      CHECK(lu.update(x, p) == UpdateStatus::unstable);
      CHECK(lu.stats().unstable_updates == 1);
      CHECK(lu.updates_since_factor() == 0);
      // the factors are unchanged: still those of B
      CHECK(check_solves(lu, b, 4, rng) <= 1e3 * k_eps);
    }
    SUBCASE("FTRAN pivot inconsistent with the update")
    {
      if (method == UpdateMethod::product_form) {
        return;  // PF takes alpha as given: nothing to compare
      }
      const Index p = 11;
      std::vector<double> xs(ux(b.m), 0.0);
      xs[ux(p)] = 1.0;
      xs[4] = 0.5;
      std::vector<double> aq;
      b.mul(xs, aq);
      load(x, aq);
      lu.ftran(x, /*save_spike=*/true);
      REQUIRE(std::abs(x.array[p] - 1.0) < 1e-12);
      x.array[p] *= 1.5;  // a corrupted alpha_p
      CHECK(lu.update(x, p) == UpdateStatus::unstable);
      CHECK(lu.stats().last_update_error > 0.1);
      CHECK(check_solves(lu, b, 4, rng) <= 1e3 * k_eps);
    }
    SUBCASE("update without a saved FTRAN is invalid")
    {
      if (method == UpdateMethod::product_form) {
        return;
      }
      x.clear();
      x.push(0, 1.0);
      lu.ftran(x);
      CHECK(lu.update(x, 0) == UpdateStatus::invalid);
      CHECK(lu.update(x, -1) == UpdateStatus::invalid);
    }
  }
}

TEST_CASE("BasisLu: refactor on the current order")  // NOLINT
{
  auto b = random_basis(400, 0.5, 4, 31);
  BasisLu lu(BasisLuOptions {.update_limit = 1000});
  REQUIRE(lu.factor(b.view()).has_value());
  std::mt19937 rng(17);  // NOLINT(bugprone-random-generator-seed) reproducible
  SparseVec x(b.m);
  for (Index k = 0; k < 30; ++k) {
    if (simplex_step(lu, b, x, rng) == UpdateStatus::unstable) {
      REQUIRE(lu.factor(b.view()).has_value());
    }
  }
  const auto refactors = lu.stats().refactors;
  REQUIRE(lu.refactor(b.view()).has_value());
  CHECK(lu.stats().refactors == refactors + 1);
  CHECK(lu.updates_since_factor() == 0);
  CHECK(check_solves(lu, b, 6, rng) <= 1e3 * k_eps);

  SUBCASE("a reused pivot that fails falls back to a factor")
  {
    // zero the pivot entry of one slot: the old order cannot be kept
    const Index s = 5;
    const Index r = lu.pivot_row(s);
    auto& c = b.cols[ux(s)];
    for (std::size_t t = 0; t < c.rows.size(); ++t) {
      if (c.rows[t] == r) {
        c.vals[t] = 0.0;
      }
    }
    // keep B nonsingular: a new entry on another row
    c.rows.push_back((r + 1) % b.m);
    c.vals.push_back(3.0);
    auto& cc = c;
    // drop duplicates of that row if present
    for (std::size_t t = 0; t + 1 < cc.rows.size(); ++t) {
      if (cc.rows[t] == cc.rows.back()) {
        cc.vals[t] += cc.vals.back();
        cc.rows.pop_back();
        cc.vals.pop_back();
        break;
      }
    }
    b.build();
    SUBCASE("whole-basis forced order: falls back")
    {
      BasisLuOptions o = lu.options();
      o.refactor_triangular = false;
      lu.set_options(o);
      const auto fb = lu.stats().refactor_fallbacks;
      const auto r2 = lu.refactor(b.view());
      if (r2.has_value()) {
        CHECK(lu.stats().refactor_fallbacks == fb + 1);
        CHECK(check_solves(lu, b, 6, rng) <= 1e3 * k_eps);
      } else {
        CHECK(r2.error().status == Status::singular);
      }
    }
    SUBCASE("triangular first: another row of the slot, or a factor")
    {
      const auto r2 = lu.refactor(b.view());
      if (r2.has_value()) {
        CHECK(check_solves(lu, b, 6, rng) <= 1e3 * k_eps);
      } else {
        CHECK(r2.error().status == Status::singular);
      }
    }
  }
}

namespace
{

/// B after `steps` simplex steps from a random LP-like basis, factored
/// (and updated) by `lu`.
void walk(BasisLu& lu, Basis& b, Index steps, std::uint32_t seed)
{
  REQUIRE(lu.factor(b.view()).has_value());
  std::mt19937 rng(seed);
  SparseVec x(b.m);
  for (Index k = 0; k < steps; ++k) {
    const UpdateStatus st = simplex_step(lu, b, x, rng);
    if (st == UpdateStatus::unstable || st == UpdateStatus::refactor_needed) {
      REQUIRE(lu.factor(b.view()).has_value());
    }
  }
}

}  // namespace

TEST_CASE("BasisLu: refactor runs the triangular phase first")  // NOLINT
{
  for (const double logical : {0.2, 0.5, 0.8}) {
    for (const std::uint32_t seed : {3U, 11U, 29U}) {
      CAPTURE(logical);
      CAPTURE(seed);
      auto b = random_basis(500, logical, 5, seed);
      BasisLu lu(BasisLuOptions {.update_limit = 1000});
      walk(lu, b, 80, seed + 1);
      // the same B factored fresh: the singleton phase is the same, so
      // the kernel of the refactor has the size of the fresh one
      BasisLu fresh;
      REQUIRE(fresh.factor(b.view()).has_value());
      const auto refactors = lu.stats().refactors;
      const auto fallbacks = lu.stats().refactor_fallbacks;
      REQUIRE(lu.refactor(b.view()).has_value());
      CHECK(lu.stats().refactors == refactors + 1);
      CHECK(lu.stats().refactor_fallbacks == fallbacks);
      CHECK(lu.stats().kernel_dim == fresh.stats().kernel_dim);
      CHECK(lu.updates_since_factor() == 0);
      CHECK(lu.update_nnz() == 0);
      // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
      std::mt19937 r2(seed);
      CHECK(check_solves(lu, b, 8, r2) <= 1e3 * k_eps);
      // and the two factors solve alike
      SparseVec v1(b.m);
      SparseVec v2(b.m);
      for (Index k = 0; k < 4; ++k) {
        const auto rhs = random_dense(b.m, 3, r2);
        load(v1, rhs);
        load(v2, rhs);
        lu.ftran(v1);
        fresh.ftran(v2);
        for (Index i = 0; i < b.m; ++i) {
          CHECK(v1.array[i]
                == doctest::Approx(v2.array[i]).epsilon(1e-9).scale(1.0));
        }
      }
      // Forrest-Tomlin updates on the refactor stay exact
      SparseVec x(b.m);
      Index applied = 0;
      for (Index k = 0; k < 60; ++k) {
        const UpdateStatus st = simplex_step(lu, b, x, r2);
        if (st == UpdateStatus::ok) {
          ++applied;
        } else {
          REQUIRE(lu.refactor(b.view()).has_value());
        }
        if (k % 10 == 9) {
          CHECK(check_solves(lu, b, 3, r2) <= 1e5 * k_eps);
        }
      }
      CHECK(applied > 40);
    }
  }
}

TEST_CASE("BasisLu: refactor modes agree on [A | I] bases")  // NOLINT
{
  // the refactor of a factor that went through updates, triangular first
  // and whole-basis forced: both factor the current B; FTRAN and BTRAN
  // agree with a fresh factor
  for (const bool triangular : {true, false}) {
    CAPTURE(triangular);
    auto b = random_basis(300, 0.6, 4, 41);
    BasisLu lu(BasisLuOptions {.refactor_triangular = triangular,
                               .update_limit = 500});
    walk(lu, b, 50, 43);
    REQUIRE(lu.refactor(b.view()).has_value());
    // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
    std::mt19937 r2(5);
    CHECK(check_solves(lu, b, 8, r2) <= 1e3 * k_eps);
    // a second refactor in a row (the order of the first one reused)
    REQUIRE(lu.refactor(b.view()).has_value());
    CHECK(check_solves(lu, b, 4, r2) <= 1e3 * k_eps);
  }
}

TEST_CASE("BasisLu: kernel compaction under heavy fill")  // NOLINT
{
  // a structural basis (no logicals) with a large kernel, tight storage
  // and a stale pivot order: the kernel lines grow by fill and compact
  // several times; a compaction gives every live line its length + 4,
  // which may exceed the old end of the arrays (a regression: it wrote
  // past them)
  for (const std::uint32_t seed : {5U, 9U, 13U}) {
    CAPTURE(seed);
    auto b = random_basis(250, 0.0, 9, seed);
    BasisLu lu(BasisLuOptions {
        .pivot_threshold = 0.9,
        .search_limit = 1,
        .update_limit = 1000,
        .update_fill_limit = 1e9,
        .storage_headroom = 1.0,
    });
    walk(lu, b, 120, seed + 7);
    REQUIRE(lu.refactor(b.view()).has_value());
    // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
    std::mt19937 r2(seed);
    CHECK(check_solves(lu, b, 6, r2) <= 1e6 * k_eps);
    REQUIRE(lu.factor(b.view()).has_value());
    CHECK(check_solves(lu, b, 6, r2) <= 1e6 * k_eps);
  }
}

TEST_CASE("BasisLu: dense U sweep entries through many updates")  // NOLINT
{
  // the packed entries of the FTRAN U dense sweep follow the column
  // removals, the replaced columns and the compactions of U: a dense-only
  // and a hypersparse-only factor of one update sequence keep solving
  // within roundoff; tight storage forces the compactions early
  auto b = random_basis(300, 0.5, 5, 61);
  auto bh = b;
  const BasisLuOptions base {
      .update_limit = 100000,
      .update_fill_limit = 1e9,
      .storage_headroom = 1.0,
  };
  BasisLuOptions od = base;
  od.solve_mode = SolveMode::dense;
  BasisLuOptions oh = base;
  oh.solve_mode = SolveMode::hypersparse;
  BasisLu dense(od);
  BasisLu hyper(oh);
  REQUIRE(dense.factor(b.view()).has_value());
  REQUIRE(hyper.factor(bh.view()).has_value());
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rd(71);
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rh(71);
  SparseVec xd(b.m);
  SparseVec xh(b.m);
  Index applied = 0;
  for (Index step = 0; step < 400; ++step) {
    const UpdateStatus sd = simplex_step(dense, b, xd, rd);
    const UpdateStatus sh = simplex_step(hyper, bh, xh, rh);
    REQUIRE(sd == sh);
    if (sd != UpdateStatus::ok) {
      REQUIRE(dense.factor(b.view()).has_value());
      REQUIRE(hyper.factor(bh.view()).has_value());
    } else {
      ++applied;
    }
    // Updates without end lose digits by chance: with none of these
    // factors, about half the seeds of this path miss the bounds below.
    // 100 updates (the default limit) keep them on every seed tried.
    if (step % 100 == 99) {
      REQUIRE(dense.factor(b.view()).has_value());
      REQUIRE(hyper.factor(bh.view()).has_value());
    }
    if (step % 25 == 23) {
      // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
      std::mt19937 c1(static_cast<std::uint32_t>(step));
      // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
      std::mt19937 c2(static_cast<std::uint32_t>(step));
      // the random updates lose some digits; a stale entry would lose
      // them all
      CHECK(check_solves(dense, b, 3, c1) <= 1e7 * k_eps);
      CHECK(check_solves(hyper, bh, 3, c2) <= 1e7 * k_eps);
      // and the dense sweep of one factor solves as its hypersparse one
      const auto rhs = random_dense(b.m, 4, c1);
      load(xd, rhs);
      load(xh, rhs);
      dense.ftran(xd);
      dense.set_options(oh);
      dense.ftran(xh);
      dense.set_options(od);
      double xmax = 0.0;
      double dmax = 0.0;
      for (Index i = 0; i < b.m; ++i) {
        xmax = std::max(xmax, std::abs(xh.array[i]));
        dmax = std::max(dmax, std::abs(xd.array[i] - xh.array[i]));
      }
      CHECK(dmax <= 1e-8 * std::max(xmax, 1.0));
    }
  }
  CHECK(applied > 300);
  CHECK(dense.stats().dense_by_stage[1] > 0);
  CHECK(hyper.stats().hyper_stages > 0);
}

TEST_CASE("BasisLu: singular bases")  // NOLINT
{
  auto b = random_basis(60, 0.4, 4, 41);
  b.cols[9] = b.cols[20];  // two equal columns
  b.build();
  SUBCASE("reported")
  {
    BasisLu lu;
    const auto r = lu.factor(b.view());
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::singular);
    CHECK_FALSE(lu.factored());
    REQUIRE(lu.deficient_slots().size() == 1);
    CHECK(lu.deficient_rows().size() == 1);
    const Index s = lu.deficient_slots()[0];
    CHECK((s == 9 || s == 20));
  }
  SUBCASE("replaced by logicals")
  {
    BasisLu lu(BasisLuOptions {.replace_singular = true});
    REQUIRE(lu.factor(b.view()).has_value());
    CHECK(lu.stats().rank_deficiency == 1);
    REQUIRE(lu.deficient_slots().size() == 1);
    const Index s = lu.deficient_slots()[0];
    const Index r = lu.deficient_rows()[0];
    b.cols[ux(s)] = {.rows = {r}, .vals = {1.0}};
    b.build();
    std::mt19937 rng(4);  // NOLINT(bugprone-random-generator-seed) reproducible
    CHECK(check_solves(lu, b, 6, rng) <= 1e3 * k_eps);
  }
}

TEST_CASE("BasisLu: a reused object matches a fresh one")  // NOLINT
{
  // the factor resets only what it needs: an object that went through
  // other sizes, updates, parking and a singular basis must give the
  // same factors, bit for bit, as a fresh one
  auto singular = random_basis(400, 0.3, 5, 73);
  singular.cols[7] = singular.cols[30];
  singular.build();
  struct Case
  {
    Basis b;
    bool ok;
  };
  std::vector<Case> cases;
  cases.push_back({
      .b = random_basis(300, 0.4, 5, 71),
      .ok = true,
  });
  cases.push_back({
      .b = random_basis(500, 0.2, 6, 72),
      .ok = true,
  });
  cases.push_back({
      .b = singular,
      .ok = false,
  });
  cases.push_back({
      .b = random_basis(400, 0.3, 5, 74),
      .ok = true,
  });
  cases.push_back({
      .b = random_basis(400, 0.1, 6, 75),
      .ok = true,
  });
  cases.push_back({
      .b = random_basis(300, 0.4, 5, 71),
      .ok = true,
  });
  // fixed solve modes: `automatic` follows the density history of the
  // object, which a fresh one does not have
  for (const auto& [replace, mode] :
       {
           std::pair {false, SolveMode::dense},
           std::pair {false, SolveMode::hypersparse},
           std::pair {true, SolveMode::dense},
           std::pair {true, SolveMode::hypersparse},
       })
  {
    CAPTURE(replace);
    CAPTURE(static_cast<int>(mode));
    const BasisLuOptions o {
        .replace_singular = replace,
        .update_limit = 15,
        .solve_mode = mode,
    };
    BasisLu reused(o);
    for (std::size_t c = 0; c < cases.size(); ++c) {
      CAPTURE(c);
      auto b1 = cases[c].b;
      auto b2 = cases[c].b;
      BasisLu fresh(o);
      const bool r1 = reused.factor(b1.view()).has_value();
      const bool r2 = fresh.factor(b2.view()).has_value();
      REQUIRE(r1 == r2);
      CHECK(r1 == (cases[c].ok || replace));
      CHECK(reused.deficient_slots().size() == fresh.deficient_slots().size());
      if (!r1) {
        continue;
      }
      if (!cases[c].ok) {
        // the replaced slots are logicals now, in both
        for (std::size_t t = 0; t < fresh.deficient_slots().size(); ++t) {
          const Col e {
              .rows = {fresh.deficient_rows()[t]},
              .vals = {1.0},
          };
          b1.cols[ux(fresh.deficient_slots()[t])] = e;
          b2.cols[ux(fresh.deficient_slots()[t])] = e;
        }
        b1.build();
        b2.build();
      }
      CHECK(reused.l_nnz() == fresh.l_nnz());
      CHECK(reused.u_nnz() == fresh.u_nnz());
      // the same simplex path on both, then the same solves
      // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
      std::mt19937 g1(static_cast<std::uint32_t>(c) + 5);
      auto g2 = g1;
      SparseVec x1(b1.m);
      SparseVec x2(b2.m);
      for (Index k = 0; k < 40; ++k) {
        const UpdateStatus s1 = simplex_step(reused, b1, x1, g1);
        const UpdateStatus s2 = simplex_step(fresh, b2, x2, g2);
        REQUIRE(s1 == s2);
        if (s1 != UpdateStatus::ok) {
          REQUIRE(reused.factor(b1.view()).has_value());
          REQUIRE(fresh.factor(b2.view()).has_value());
        }
      }
      SparseVec v1(b1.m);
      SparseVec v2(b2.m);
      for (Index k = 0; k < 12; ++k) {
        const auto rhs = random_dense(b1.m, 1 + (k % 6), g1);
        for (const bool transpose : {false, true}) {
          load(v1, rhs);
          load(v2, rhs);
          if (transpose) {
            reused.btran(v1);
            fresh.btran(v2);
          } else {
            reused.ftran(v1);
            fresh.ftran(v2);
          }
          bool same = v1.count == v2.count;
          for (Index i = 0; same && i < b1.m; ++i) {
            same = v1.array[i] == v2.array[i];
          }
          CHECK(same);
        }
      }
      // the refactor on the current order, too
      CHECK(reused.refactor(b1.view()).has_value());
      CHECK(fresh.refactor(b2.view()).has_value());
      CHECK(reused.l_nnz() == fresh.l_nnz());
      CHECK(reused.u_nnz() == fresh.u_nnz());
    }
  }
}

TEST_CASE("BasisLu: no growth of memory in the steady state")  // NOLINT
{
  auto b0 = random_basis(500, 0.5, 4, 51);
  BasisLu lu(BasisLuOptions {.update_limit = 1000});
  std::size_t bytes = 0;
  for (int cycle = 0; cycle < 3; ++cycle) {
    auto b = b0;
    REQUIRE(lu.factor(b.view()).has_value());
    std::mt19937 rng(77);  // NOLINT(bugprone-random-generator-seed)
                           // reproducible  // the same path every cycle
    SparseVec x(b.m);
    SparseVec v(b.m);
    for (Index k = 0; k < 40; ++k) {
      if (simplex_step(lu, b, x, rng) == UpdateStatus::unstable) {
        REQUIRE(lu.factor(b.view()).has_value());
      }
      const auto rhs = random_dense(b.m, 2, rng);
      load(v, rhs);
      lu.btran(v);
    }
    if (cycle == 1) {
      bytes = lu.memory_bytes();
    } else if (cycle == 2) {
      CHECK(lu.memory_bytes() == bytes);
    }
  }
}

TEST_CASE("BasisLu: the first update copies no pivot array")  // NOLINT
{
  // the factor keeps room for the positions the updates append: what an
  // update adds is the size of its own spike and eta, not of the basis
  const auto b0 = random_basis(20000, 0.9, 3, 57);
  auto b = b0;
  BasisLu lu(BasisLuOptions {.update_limit = 500});
  REQUIRE(lu.factor(b.view()).has_value());
  const auto bytes = lu.memory_bytes();
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rng(7);
  SparseVec x(b.m);
  REQUIRE(simplex_step(lu, b, x, rng) == UpdateStatus::ok);
  CHECK(lu.memory_bytes() < bytes + ux(b.m));
}

TEST_CASE("BasisLu: the row eta from the BTRAN of the leaving row")  // NOLINT
{
  // an update takes its row eta from a BTRAN of its slot when that ran on
  // the current factors, else it eliminates the row: the same factors
  // up to rounding.  The columns are in units of 1e-3 to 1e3, so a drop
  // in the BTRAN would show in an eta of a large pivot
  for (const double y : {1.0, -4.0, 1e-9}) {
    CAPTURE(y);
    auto b = random_basis(800, 0.6, 4, 71);
    for (Index j = 0; j < b.m; ++j) {
      for (double& a : b.cols[ux(j)].vals) {
        a *= std::array {1e3, 1e-3, 1.0}[ux(j % 3)];
      }
    }
    b.build();
    BasisLu with(BasisLuOptions {.update_limit = 400});
    BasisLu without(BasisLuOptions {.update_limit = 400});
    REQUIRE(with.factor(b.view()).has_value());
    REQUIRE(without.factor(b.view()).has_value());
    // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
    std::mt19937 rng(3);
    std::uniform_int_distribution<Index> any(0, b.m - 1);
    SparseVec x(b.m);
    SparseVec z(b.m);
    SparseVec row(b.m);
    Index applied = 0;
    for (Index step = 0; step < 200; ++step) {
      auto a = random_col(b.m, 3, any(rng), 2.0, rng);
      x.clear();
      z.clear();
      for (std::size_t t = 0; t < a.rows.size(); ++t) {
        x.push(a.rows[t], a.vals[t]);
        z.push(a.rows[t], a.vals[t]);
      }
      with.ftran(x, /*save_spike=*/true);
      without.ftran(z, /*save_spike=*/true);
      Index p = x.index[0];
      for (Index t = 0; t < x.count; ++t) {
        p = std::abs(x.array[x.index[t]]) > std::abs(x.array[p]) ? x.index[t]
                                                                 : p;
      }
      // every fourth step a BTRAN of another slot comes last, and every
      // fifth none: a row kept from before must not be taken
      if (step % 5 != 0) {
        row.clear();
        row.push(p, y);
        with.btran(row);
        if (step % 4 == 0) {
          row.clear();
          row.push((p + 1) % b.m, y);
          with.btran(row);
        }
      }
      REQUIRE(with.update(x, p) == UpdateStatus::ok);
      REQUIRE(without.update(z, p) == UpdateStatus::ok);
      ++applied;
      b.cols[ux(p)] = std::move(a);
    }
    b.build();
    CHECK(applied == 200);
    CHECK(with.stats().max_update_error <= 1e-10);
    // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
    std::mt19937 r1(5);
    // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
    std::mt19937 r2(5);
    const double e1 = check_solves(with, b, 20, r1);
    const double e2 = check_solves(without, b, 20, r2);
    CHECK(e1 <= std::max(100.0 * e2, 1e3 * k_eps));
  }
}

TEST_CASE("BasisLu: a sparse FTRAN late in an update run")  // NOLINT
{
  // only the row etas a right-hand side reaches cost work, not the whole
  // update file
  auto b = random_basis(3000, 0.7, 4, 61);
  BasisLu lu(BasisLuOptions {
      .update_limit = 1000,
      .update_fill_limit = 100.0,
      .solve_mode = SolveMode::hypersparse,
  });
  REQUIRE(lu.factor(b.view()).has_value());
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rng(11);
  SparseVec x(b.m);
  Index applied = 0;
  for (Index k = 0; k < 600; ++k) {
    applied += simplex_step(lu, b, x, rng) == UpdateStatus::ok ? 1 : 0;
  }
  REQUIRE(applied > 500);
  const std::int64_t file = lu.update_nnz() + applied;
  Index reached = 0;
  Index cheap = 0;
  SparseVec v(b.m);
  for (Index i = 0; i < b.m; i += 7) {
    v.clear();
    v.push(i, 1.0);
    // in this mode only the R stage counts sweep work
    const auto w0 = lu.stats().sweep_work;
    lu.ftran(v);
    const auto w = lu.stats().sweep_work - w0;
    reached += w > 0 ? 1 : 0;
    cheap += w > 0 && w < file / 4 ? 1 : 0;
  }
  CHECK(reached > 20);
  CHECK(2 * cheap > reached);
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 r2(5);
  CHECK(check_solves(lu, b, 10, r2) <= 1e-9);
}

TEST_CASE("BasisLu: storage headroom")  // NOLINT
{
  std::size_t prev = 0;
  for (const double headroom : {1.0, 1.25, 3.0}) {
    CAPTURE(headroom);
    auto b = random_basis(600, 0.5, 4, 61);
    BasisLu lu(BasisLuOptions {
        .update_limit = 20,
        .storage_headroom = headroom,
    });
    REQUIRE(lu.factor(b.view()).has_value());
    REQUIRE(lu.factor(b.view()).has_value());  // the eta file's room
    // more room the larger the headroom; another factor of the same
    // basis fits in what the first ones left
    const std::size_t bytes = lu.memory_bytes();
    CHECK(bytes > prev);
    prev = bytes;
    REQUIRE(lu.factor(b.view()).has_value());
    CHECK(lu.memory_bytes() == bytes);
    // the same solves and updates, whatever the room
    // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
    std::mt19937 rng(9);
    SparseVec x(b.m);
    Index refactors = 0;
    for (Index k = 0; k < 90; ++k) {
      if (simplex_step(lu, b, x, rng) != UpdateStatus::ok) {
        REQUIRE(lu.factor(b.view()).has_value());
        ++refactors;
      }
    }
    CHECK(refactors >= 3);
    CHECK(check_solves(lu, b, 10, rng) < 1e-9);
  }
}

TEST_CASE("BasisLu: solves on adopted caller storage")  // NOLINT
{
  auto b = random_basis(800, 0.4, 5, 31);
  BasisLu lu;
  REQUIRE(lu.factor(b.view()).has_value());
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rng(12);
  SparseVec ref(b.m);
  SparseVec v;
  // the caller's buffers (HVector style: index and array of size m)
  SparseVec::Storage mine {
      .index = std::vector<Index>(ux(b.m), 0),
      .array = std::vector<double>(ux(b.m), 0.0),
      .count = 0,
  };
  for (Index k = 0; k < 30; ++k) {
    const auto rhs = random_dense(b.m, 1 + (k % 5), rng);
    for (const bool transpose : {false, true}) {
      // fill the caller storage directly, as a simplex code would
      mine.count = 0;
      for (Index i = 0; i < b.m; ++i) {
        if (rhs[ux(i)] != 0.0) {
          mine.array[ux(i)] = rhs[ux(i)];
          mine.index[ux(mine.count++)] = i;
        }
      }
      const double* a0 = mine.array.data();
      const Index* i0 = mine.index.data();
      v.adopt(std::move(mine));
      CHECK(v.size == b.m);
      CHECK(v.array.data() == a0);  // adopted, not copied
      CHECK(v.index.data() == i0);
      load(ref, rhs);
      if (transpose) {
        lu.btran(v);
        lu.btran(ref);
      } else {
        lu.ftran(v);
        lu.ftran(ref);
      }
      mine = v.release();
      CHECK(v.size == 0);
      CHECK(v.array.size() == 0);
      REQUIRE(mine.array.size() == ux(b.m));
      REQUIRE(mine.index.size() >= ux(b.m));
      CHECK(mine.count == ref.count);
      bool same = true;
      for (Index i = 0; i < b.m; ++i) {
        same = same && mine.array[ux(i)] == ref.array[i];
      }
      CHECK(same);
      // the caller clears its vector for the next use
      for (Index t = 0; t < mine.count; ++t) {
        mine.array[ux(mine.index[ux(t)])] = 0.0;
      }
    }
  }
  // a short index list is lengthened on adoption
  SparseVec w;
  w.adopt({
      .index = {},
      .array = std::vector<double>(10, 0.0),
      .count = 0,
  });
  CHECK(w.size == 10);
  CHECK(w.index.size() == 10);
}

TEST_CASE("BasisLu: work estimates")  // NOLINT
{
  auto b = random_basis(1200, 0.3, 6, 47);
  BasisLu lu(BasisLuOptions {.update_limit = 50});
  REQUIRE(lu.factor(b.view()).has_value());
  const auto f0 = lu.stats().factor_work;
  // at least B read once and every pivot recorded
  CHECK(f0 >= b.m);
  CHECK(lu.stats().solve_work_since_factor == 0);
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rng(3);
  SparseVec v(b.m);
  // a unit vector costs less than a dense right-hand side
  load(v, random_dense(b.m, 1, rng));
  lu.btran(v);
  const auto w_sparse = lu.stats().last_solve_work;
  CHECK(w_sparse > 0);
  std::vector<double> full(ux(b.m), 1.0);
  load(v, full);
  lu.btran(v);
  const auto w_dense = lu.stats().last_solve_work;
  CHECK(w_dense >= b.m);
  CHECK(w_dense > w_sparse);
  CHECK(lu.stats().solve_work_since_factor == w_sparse + w_dense);
  CHECK(lu.stats().solve_work == w_sparse + w_dense);
  // updates add their work; a factor resets the count and sets its own
  SparseVec x(b.m);
  for (Index k = 0; k < 10; ++k) {
    REQUIRE(simplex_step(lu, b, x, rng) == UpdateStatus::ok);
  }
  CHECK(lu.stats().solve_work_since_factor
        > w_sparse + w_dense + (10 * lu.stats().last_solve_work / 10));
  REQUIRE(lu.factor(b.view()).has_value());
  CHECK(lu.stats().solve_work_since_factor == 0);
  CHECK(lu.stats().factor_work > 0);
  // the factor of a basis is costed above the solves with it
  CHECK(lu.stats().factor_work > 10 * w_sparse);
  // update(slot, alpha) counts the saved spike as update(x, slot)
  // counts x: both share the eta and U-edit work
  BasisLu l1(BasisLuOptions {.update_limit = 50});
  BasisLu l2(BasisLuOptions {.update_limit = 50});
  REQUIRE(l1.factor(b.view()).has_value());
  REQUIRE(l2.factor(b.view()).has_value());
  SparseVec x1(b.m);
  SparseVec x2(b.m);
  load(x1, random_dense(b.m, 3, rng));
  for (Index i = 0; i < b.m; ++i) {
    if (x1.array[i] != 0.0) {
      x2.push(i, x1.array[i]);
    }
  }
  l1.ftran(x1, /*save_spike=*/true);
  l2.ftran(x2, /*save_spike=*/true);
  Index p = 0;
  for (Index t = 0; t < x1.count; ++t) {
    if (std::abs(x1.array[x1.index[t]]) > std::abs(x1.array[p])) {
      p = x1.index[t];
    }
  }
  const auto s1 = l1.stats().solve_work_since_factor;
  const auto s2 = l2.stats().solve_work_since_factor;
  REQUIRE(l1.update(x1, p) == UpdateStatus::ok);
  REQUIRE(l2.update(p, x2.array[p]) == UpdateStatus::ok);
  const auto w1 = l1.stats().solve_work_since_factor - s1;
  const auto w2 = l2.stats().solve_work_since_factor - s2;
  CHECK(w2 > w1 - x1.count);  // the spike is counted (it is not empty)
}

TEST_CASE("BasisLu: update of a scaled entering column")  // NOLINT
{
  auto b = random_basis(700, 0.4, 5, 53);
  BasisLu lu(BasisLuOptions {.update_limit = 200});
  BasisLu ref(BasisLuOptions {.update_limit = 200});
  REQUIRE(lu.factor(b.view()).has_value());
  REQUIRE(ref.factor(b.view()).has_value());
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rng(17);
  std::uniform_int_distribution<Index> row(0, b.m - 1);
  SparseVec x(b.m);
  SparseVec y(b.m);
  Index applied = 0;
  for (Index k = 0; k < 40; ++k) {
    const double scale = (k % 2 == 0) ? -0.125 : 3.0;
    Col a = random_col(b.m, 3, row(rng), 1.0, rng);
    // the spike of a, the pivot of scale * a from the caller's own solve
    x.clear();
    for (std::size_t t = 0; t < a.rows.size(); ++t) {
      x.push(a.rows[t], a.vals[t]);
    }
    lu.ftran(x, /*save_spike=*/true);
    Col sa = a;
    for (auto& v : sa.vals) {
      v *= scale;
    }
    y.clear();
    for (std::size_t t = 0; t < sa.rows.size(); ++t) {
      y.push(sa.rows[t], sa.vals[t]);
    }
    ref.ftran(y, /*save_spike=*/true);
    // a slot with a large pivot
    Index p = -1;
    double amax = 0.0;
    for (Index t = 0; t < y.count; ++t) {
      if (std::abs(y.array[y.index[t]]) > amax) {
        amax = std::abs(y.array[y.index[t]]);
        p = y.index[t];
      }
    }
    REQUIRE(p >= 0);
    const UpdateStatus s1 = lu.update(p, y.array[p], scale);
    const UpdateStatus s2 = ref.update(y, p);
    REQUIRE(s1 == s2);
    if (s1 == UpdateStatus::ok) {
      b.cols[ux(p)] = std::move(sa);
      b.build();
      ++applied;
    } else {
      REQUIRE(lu.factor(b.view()).has_value());
      REQUIRE(ref.factor(b.view()).has_value());
    }
  }
  CHECK(applied > 30);
  CHECK(check_solves(lu, b, 10, rng) < 1e-9);
  CHECK(check_solves(ref, b, 10, rng) < 1e-9);
  // no saved spike, or a product-form factor: invalid
  CHECK(lu.update(0, 1.0, 2.0) == UpdateStatus::invalid);
  BasisLu pf(BasisLuOptions {.update = UpdateMethod::product_form});
  REQUIRE(pf.factor(b.view()).has_value());
  CHECK(pf.update(0, 1.0, 1.0) == UpdateStatus::invalid);
}

TEST_CASE("BasisLu: sparse vector helpers")  // NOLINT
{
  SparseVec v(10);
  v.push(3, 1.0);
  v.push(7, 1e-20);
  v.drop_small(1e-14);
  CHECK(v.count == 1);
  CHECK(v.array[7] == 0.0);
  v.array[5] = 2.0;
  v.count = -1;
  v.rebuild_index();
  CHECK(v.count == 2);
  v.clear();
  CHECK(v.count == 0);
  CHECK(std::ranges::all_of(v.array, [](double a) { return a == 0.0; }));
  CHECK(update_status_name(UpdateStatus::unstable) == "unstable");
}

// A caller's vector longer than m (a simplex code that deleted rows keeps
// its work vectors at the old length; HiGHS' HVector after cut rows were
// removed): the solves used to return the right-hand side untouched.
TEST_CASE("BasisLu: longer vectors, entries below m, are solved")  // NOLINT
{
  const Index m = 400;
  const Index extra = 16;
  auto b = random_basis(m, 0.5, 4, 23);
  for (const SolveMode mode :
       {SolveMode::automatic, SolveMode::hypersparse, SolveMode::dense})
  {
    CAPTURE(static_cast<int>(mode));
    BasisLu lu(BasisLuOptions {.solve_mode = mode});
    REQUIRE(lu.factor(b.view()).has_value());
    // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
    std::mt19937 rng(5);
    for (int rep = 0; rep < 20; ++rep) {
      const Index nz = rep % 2 == 0 ? 1 : 30;
      const auto d = random_dense(m, nz, rng);
      for (const bool transpose : {false, true}) {
        for (const bool listed : {true, false}) {
          CAPTURE(rep);
          CAPTURE(transpose);
          CAPTURE(listed);
          SparseVec ref(m);
          load(ref, d);
          SparseVec big(m + extra);
          auto d_big = d;
          d_big.resize(ux(m + extra), 0.0);
          load(big, d_big);  // entries below m only
          if (!listed) {
            big.count = -1;
          }
          const auto mism0 = lu.stats().size_mismatches;
          const auto over0 = lu.stats().oversized_solves;
          if (transpose) {
            lu.btran(ref);
            lu.btran(big);
          } else {
            lu.ftran(ref);
            lu.ftran(big);
          }
          CHECK(lu.last_solve_ok());
          CHECK(big.size == m + extra);
          CHECK(lu.stats().size_mismatches == mism0);
          CHECK(lu.stats().oversized_solves == over0 + 1);
          std::vector<double> x(ux(m), 0.0);
          for (Index i = 0; i < m; ++i) {
            x[ux(i)] = big.array[i];
            CHECK(big.array[i] == ref.array[i]);
          }
          for (Index i = m; i < m + extra; ++i) {
            CHECK(big.array[i] == 0.0);
          }
          if (big.count >= 0) {
            CHECK(consistent(big));
          }
          const double r = transpose ? resid_t(b, x, d) : resid(b, x, d);
          CHECK(r <= 1e3 * k_eps);
        }
      }
    }
  }
}

TEST_CASE("BasisLu: the HiGHS pattern, an adopted longer storage")  // NOLINT
{
  // HighsGtluBasisBackend moves an HVector's arrays into a SparseVec:
  // the vector's size is that of the storage, not of the basis
  const Index m = 300;
  auto b = random_basis(m, 0.7, 3, 29);
  BasisLu lu;
  REQUIRE(lu.factor(b.view()).has_value());
  for (Index r = 0; r < m; r += 37) {
    CAPTURE(r);
    std::vector<double> e(ux(m), 0.0);
    e[ux(r)] = 1.0;
    SparseVec v;
    SparseVec::Storage st;
    st.array.assign(ux(m) + 9, 0.0);
    st.index.assign(ux(m) + 9, 0);
    st.array[ux(r)] = 1.0;
    st.index[0] = r;
    st.count = 1;
    v.adopt(std::move(st));
    REQUIRE(v.size == m + 9);
    lu.btran(v);
    CHECK(lu.last_solve_ok());
    std::vector<double> y(ux(m), 0.0);
    for (Index i = 0; i < m; ++i) {
      y[ux(i)] = v.array[i];
    }
    CHECK(resid_t(b, y, e) <= 1e3 * k_eps);
  }
}

TEST_CASE("BasisLu: a wrong-size vector is refused, never ignored")  // NOLINT
{
  const Index m = 120;
  auto b = random_basis(m, 0.5, 4, 31);
  BasisLu lu(BasisLuOptions {.assert_size_mismatch = false});
  REQUIRE(lu.factor(b.view()).has_value());
  std::int64_t refused = 0;
  const auto expect_refused =
      [&](const SparseVec& before, const SparseVec& after)
  {
    ++refused;
    CHECK_FALSE(lu.last_solve_ok());
    CHECK(lu.stats().size_mismatches == refused);
    CHECK(after.size == before.size);
    CHECK(after.count == before.count);
    for (Index i = 0; i < before.size; ++i) {
      CHECK(after.array[i] == before.array[i]);
    }
  };
  SUBCASE("shorter than m")
  {
    for (const bool transpose : {false, true}) {
      SparseVec v(m - 1);
      v.push(3, 1.5);
      const SparseVec before = v;
      transpose ? lu.btran(v) : lu.ftran(v);
      expect_refused(before, v);
    }
  }
  SUBCASE("longer than m, a listed entry past m")
  {
    for (const bool transpose : {false, true}) {
      SparseVec v(m + 4);
      v.push(2, 1.0);
      v.push(m + 1, 2.0);
      const SparseVec before = v;
      transpose ? lu.btran(v) : lu.ftran(v);
      expect_refused(before, v);
    }
  }
  SUBCASE("longer than m, unlisted with a nonzero past m")
  {
    SparseVec v(m + 4);
    v.array[5] = 1.0;
    v.array[m + 2] = 1.0;
    v.count = -1;
    const SparseVec before = v;
    lu.ftran(v);
    expect_refused(before, v);
  }
  SUBCASE("dense: short, and long with a nonzero tail")
  {
    std::vector<double> s(ux(m) - 2, 1.0);
    const auto s0 = s;
    lu.ftran(std::span<double>(s));
    CHECK_FALSE(lu.last_solve_ok());
    CHECK(s == s0);
    std::vector<double> l(ux(m) + 3, 1.0);
    const auto l0 = l;
    lu.btran(std::span<double>(l));
    CHECK_FALSE(lu.last_solve_ok());
    CHECK(l == l0);
    CHECK(lu.stats().size_mismatches == 2);
  }
  SUBCASE("dense: long with a zero tail is solved")
  {
    std::vector<double> d(ux(m) + 3, 0.0);
    std::vector<double> rhs(ux(m), 0.0);
    for (Index i = 0; i < m; i += 7) {
      d[ux(i)] = rhs[ux(i)] = 1.0 + (0.1 * static_cast<double>(i));
    }
    lu.ftran(std::span<double>(d));
    CHECK(lu.last_solve_ok());
    CHECK(lu.stats().size_mismatches == 0);
    const std::vector<double> x(d.begin(), d.begin() + m);
    CHECK(resid(b, x, rhs) <= 1e3 * k_eps);
    CHECK(d[ux(m)] == 0.0);
  }
  SUBCASE("update with a vector of the wrong size")
  {
    SparseVec v(m);
    v.push(0, 1.0);
    lu.ftran(v, /*save_spike=*/true);
    SparseVec w(m + 1);
    w.push(0, 1.0);
    CHECK(lu.update(w, 0) == UpdateStatus::invalid);
    CHECK(lu.stats().size_mismatches == 1);
  }
}

namespace
{

/// A full m x m basis of random entries in [-1, 1]; `deficient`: its last
/// column is a combination of the others, so its rank is m - 1.
[[nodiscard]] Basis full_basis(Index m, bool deficient, std::mt19937& rng)
{
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  Basis b;
  b.m = m;
  std::vector<double> last(ux(m), 0.0);
  for (Index j = 0; j < m; ++j) {
    Col c;
    for (Index i = 0; i < m; ++i) {
      const double v = val(rng);
      last[ux(i)] += v * (static_cast<double>(j % 3) - 0.7);
      c.rows.push_back(i);
      c.vals.push_back(v);
    }
    b.cols.push_back(std::move(c));
  }
  if (deficient) {
    auto& c = b.cols.back();
    for (Index i = 0; i < m; ++i) {
      last[ux(i)] -= c.vals[ux(i)] * (static_cast<double>((m - 1) % 3) - 0.7);
      c.vals[ux(i)] = last[ux(i)];
    }
  }
  b.build();
  return b;
}

/// D_r B D_c with the diagonals given.
void scale_basis(Basis& b,
                 const std::vector<double>& row,
                 const std::vector<double>& col)
{
  for (Index j = 0; j < b.m; ++j) {
    auto& c = b.cols[ux(j)];
    for (std::size_t t = 0; t < c.rows.size(); ++t) {
      c.vals[t] *= row[ux(c.rows[t])] * col[ux(j)];
    }
  }
  b.build();
}

}  // namespace

TEST_CASE("BasisLu: singular or not, whatever the units of B")  // NOLINT
{
  const Index m = 12;
  for (const double scale : {1e-12, 1e-6, 1.0, 1e3, 1e6, 1e9, 1e12}) {
    CAPTURE(scale);
    std::mt19937 rng(1);  // NOLINT(bugprone-random-generator-seed) reproducible
    Index accepted = 0;
    Index refused = 0;
    for (Index t = 0; t < 100; ++t) {
      for (const bool deficient : {true, false}) {
        auto b = full_basis(m, deficient, rng);
        scale_basis(b,
                    std::vector<double>(ux(m), scale),
                    std::vector<double>(ux(m), 1.0));
        BasisLu lu;
        const bool ok = lu.factor(b.view()).has_value();
        accepted += ok && deficient ? 1 : 0;
        refused += !ok && !deficient ? 1 : 0;
      }
    }
    CHECK(accepted == 0);
    CHECK(refused == 0);
    // kappa = 1
    Basis eye;
    eye.m = 3;
    for (Index j = 0; j < 3; ++j) {
      eye.cols.push_back({.rows = {j}, .vals = {scale}});
    }
    eye.build();
    BasisLu lu;
    CHECK(lu.factor(eye.view()).has_value());
  }
}

TEST_CASE("BasisLu: scaled rows and columns keep their pivots")  // NOLINT
{
  // powers of two: the scaled basis has the same rounding as the first
  std::mt19937 rng(8);  // NOLINT(bugprone-random-generator-seed) reproducible
  std::uniform_int_distribution<int> expo(-40, 40);
  for (const bool by_row : {false, true}) {
    for (const UpdateMethod method :
         {UpdateMethod::forrest_tomlin, UpdateMethod::product_form})
    {
      for (const bool triangular : {true, false}) {
        CAPTURE(by_row);
        CAPTURE(static_cast<int>(method));
        CAPTURE(triangular);
        auto b = random_basis(80, 0.3, 5, 17);
        std::vector<double> d(ux(b.m));
        std::ranges::generate(d, [&] { return std::ldexp(1.0, expo(rng)); });
        const std::vector<double> one(ux(b.m), 1.0);
        scale_basis(b, by_row ? d : one, by_row ? one : d);
        BasisLu lu(BasisLuOptions {
            .refactor_triangular = triangular,
            .update = method,
        });
        REQUIRE(lu.factor(b.view()).has_value());
        REQUIRE(lu.refactor(b.view()).has_value());
      }
    }
  }
}

TEST_CASE("BasisLu: updates of a basis in small or large units")  // NOLINT
{
  for (const UpdateMethod method :
       {UpdateMethod::forrest_tomlin, UpdateMethod::product_form})
  {
    for (const double scale : {0x1p-40, 1.0, 0x1p40}) {
      CAPTURE(static_cast<int>(method));
      CAPTURE(scale);
      auto b = random_basis(60, 0.3, 4, 23);
      scale_basis(b,
                  std::vector<double>(ux(b.m), scale),
                  std::vector<double>(ux(b.m), 1.0));
      // no absolute drop and no fill limit: this test is about the pivots
      BasisLu lu(BasisLuOptions {
          .update = method,
          .update_fill_limit = 1e6,
          .drop_tolerance = 0.0,
      });
      REQUIRE(lu.factor(b.view()).has_value());
      std::mt19937 rng(6);  // NOLINT(bugprone-random-generator-seed)
      SparseVec x(b.m);
      for (Index p = 0; p < 20; ++p) {
        // slot p: twice its column
        Col a = b.cols[ux(p)];
        for (double& v : a.vals) {
          v *= 2.0;
        }
        x.clear();
        for (std::size_t t = 0; t < a.rows.size(); ++t) {
          x.push(a.rows[t], a.vals[t]);
        }
        lu.ftran(x, /*save_spike=*/true);
        REQUIRE(lu.update(x, p) == UpdateStatus::ok);
        b.cols[ux(p)] = std::move(a);
        b.build();
      }
      CHECK(check_solves(lu, b, 4, rng) <= 1e-12);
      // a column of the basis enters in another slot: singular
      const Col& dup = b.cols[30];
      x.clear();
      for (std::size_t t = 0; t < dup.rows.size(); ++t) {
        x.push(dup.rows[t], dup.vals[t]);
      }
      lu.ftran(x, /*save_spike=*/true);
      CHECK(lu.update(x, 5) == UpdateStatus::unstable);
      // the refused update leaves nothing behind for the next one
      x.clear();
      for (std::size_t t = 0; t < dup.rows.size(); ++t) {
        x.push(dup.rows[t], 2.0 * dup.vals[t]);
      }
      lu.ftran(x, /*save_spike=*/true);
      REQUIRE(lu.update(x, 30) == UpdateStatus::ok);
      for (double& v : b.cols[30].vals) {
        v *= 2.0;
      }
      b.build();
      CHECK(check_solves(lu, b, 4, rng) <= 1e-12);
    }
  }
}

TEST_CASE("BasisLu: a solve without a factor says so")  // NOLINT
{
  auto good = random_basis(20, 0.3, 4, 3);
  auto bad = good;
  bad.cols[4] = bad.cols[7];
  bad.build();
  const auto refused = [&](BasisLu& lu)
  {
    const std::vector<double> rhs(ux(good.m), 1.5);
    SparseVec v(good.m);
    for (const bool transpose : {false, true}) {
      CAPTURE(transpose);
      load(v, rhs);
      transpose ? lu.btran(v) : lu.ftran(v);
      CHECK_FALSE(lu.last_solve_ok());
      CHECK(dense_of(v) == rhs);
      auto d = rhs;
      transpose ? lu.btran(std::span<double>(d))
                : lu.ftran(std::span<double>(d));
      CHECK_FALSE(lu.last_solve_ok());
      CHECK(d == rhs);
    }
  };
  BasisLu lu;
  refused(lu);  // never factored
  REQUIRE(lu.factor(good.view()).has_value());
  SparseVec v(good.m);
  v.push(2, 1.0);
  lu.ftran(v);
  CHECK(lu.last_solve_ok());
  REQUIRE_FALSE(lu.factor(bad.view()).has_value());
  refused(lu);  // the factor failed
}

TEST_CASE("BasisLu: NaN and Inf in B are refused")  // NOLINT
{
  const auto good = random_basis(40, 0.3, 4, 13);
  constexpr double inf = std::numeric_limits<double>::infinity();
  for (const double x : {std::numeric_limits<double>::quiet_NaN(), inf, -inf}) {
    for (const Index slot : {0, 17, 39}) {
      CAPTURE(x);
      CAPTURE(slot);
      auto b = good;
      b.cols[ux(slot)].vals.back() = x;
      b.build();
      BasisLu lu;
      const auto r = lu.factor(b.view());
      REQUIRE_FALSE(r.has_value());
      CHECK(r.error().status == Status::invalid_value);
      CHECK(r.error().col.has_value());
      CHECK_FALSE(lu.factored());
      // a refactor, and back to a good matrix
      REQUIRE(lu.factor(good.view()).has_value());
      const auto r2 = lu.refactor(b.view());
      REQUIRE_FALSE(r2.has_value());
      CHECK(r2.error().status == Status::invalid_value);
      CHECK_FALSE(lu.factored());
      REQUIRE(lu.refactor(good.view()).has_value());
      std::mt19937 rng(4);  // NOLINT(bugprone-random-generator-seed)
      CHECK(check_solves(lu, good, 2, rng) <= 1e3 * k_eps);
    }
  }
}

TEST_CASE("BasisLu: a row twice in a column is refused")  // NOLINT
{
  // slot 0 = 1 + 1 on row 0; summed it would be 2, and x = (1, 1)
  const std::vector<Index> ptr {0, 3, 4};
  const std::vector<Index> idx {0, 0, 1, 1};
  const std::vector<double> val {1.0, 1.0, 1.0, 3.0};
  const CscView b {
      .n_rows = 2,
      .n_cols = 2,
      .col_ptr = ptr,
      .row_idx = idx,
      .values = val,
  };
  BasisLu lu;
  const auto r = lu.factor(b);
  REQUIRE_FALSE(r.has_value());
  CHECK(r.error().status == Status::invalid);
  CHECK_FALSE(lu.factored());
  // through [A | I], and in a refactor
  const std::vector<Index> basic {1, 0};
  CHECK_FALSE(lu.factor(b, basic).has_value());
  const std::vector<Index> logicals {2, 3};
  REQUIRE(lu.factor(b, logicals).has_value());
  CHECK_FALSE(lu.refactor(b, basic).has_value());
  // the same row in different columns is no duplicate
  auto good = random_basis(50, 0.2, 6, 19);
  CHECK(lu.factor(good.view()).has_value());
}

TEST_CASE("BasisLu: logicals and duplicate rows of [A | I]")  // NOLINT
{
  // A (4 x 3): column 0 holds the adjacent rows 1, 2, 3 (each the first
  // or the last entry of its row), column 1 the rows 0, 1, column 2 rows
  // 2, 3; the logicals are the columns 3..6
  const std::vector<Index> ptr {
      0,
      3,
      5,
      7,
  };
  std::vector<Index> idx {
      1,
      2,
      3,
      0,
      1,
      2,
      3,
  };
  const std::vector<double> val {
      2.0,
      3.0,
      4.0,
      5.0,
      6.0,
      7.0,
      -8.0,
  };
  const auto view = [&]
  {
    return CscView {
        .n_rows = 4,
        .n_cols = 3,
        .col_ptr = ptr,
        .row_idx = idx,
        .values = val,
    };
  };
  for (const bool triangular : {true, false}) {
    CAPTURE(triangular);
    BasisLu lu(BasisLuOptions {
        .refactor_triangular = triangular,
    });
    const std::vector<Index> basic {
        0,
        5,
        1,
        2,
    };  // logical of row 2
    REQUIRE(lu.factor(view(), basic).has_value());
    for (int round = 0; round < 2; ++round) {
      // B x = B * (1, 2, 3, 4)
      std::vector<double> v {
          15.0,
          20.0,
          33.0,
          -28.0,
      };
      lu.ftran(v);
      for (Index s = 0; s < 4; ++s) {
        CHECK(v[ux(s)] == doctest::Approx(static_cast<double>(s + 1)));
      }
      REQUIRE(lu.refactor(view(), basic).has_value());
    }
    // the same logical twice is singular: one slot and one row are left
    const std::vector<Index> same {
        0,
        5,
        5,
        2,
    };
    const auto bad = lu.factor(view(), same);
    REQUIRE_FALSE(bad.has_value());
    CHECK(bad.error().status == Status::singular);
    CHECK(lu.deficient_slots().size() == 1);
    REQUIRE(lu.deficient_rows().size() == 1);
    CHECK(lu.deficient_rows()[0] == 0);
    CHECK_FALSE(lu.factored());
    // a row twice in a column, next to each other or not, whether its
    // row belongs to a logical or not
    for (const auto& rows :
         {
             std::vector<Index> {
                 2,
                 2,
                 3,
                 0,
                 1,
                 2,
                 3,
             },
             std::vector<Index> {
                 1,
                 2,
                 1,
                 0,
                 1,
                 2,
                 3,
             },
             std::vector<Index> {
                 1,
                 3,
                 3,
                 0,
                 1,
                 2,
                 3,
             },
         })
    {
      const auto good = std::exchange(idx, rows);
      const auto dup = lu.factor(view(), basic);
      REQUIRE_FALSE(dup.has_value());
      CHECK(dup.error().status == Status::invalid);
      CHECK_FALSE(lu.factored());
      idx = good;
    }
    REQUIRE(lu.factor(view(), basic).has_value());
  }
}

TEST_CASE("BasisLu: another update method asked for between updates")  // NOLINT
{
  constexpr auto ft = UpdateMethod::forrest_tomlin;
  constexpr auto pf = UpdateMethod::product_form;
  for (const UpdateMethod first : {ft, pf}) {
    CAPTURE(static_cast<int>(first));
    const UpdateMethod second = first == ft ? pf : ft;
    auto b = random_basis(60, 0.3, 4, 29);
    // no fill limit: every update answers ok
    BasisLu lu(BasisLuOptions {.update = first, .update_fill_limit = 1e6});
    REQUIRE(lu.factor(b.view()).has_value());
    std::mt19937 rng(12);  // NOLINT(bugprone-random-generator-seed)
    SparseVec x(b.m);
    const auto steps = [&](Index n)
    {
      for (Index k = 0; k < n; ++k) {
        REQUIRE(simplex_step(lu, b, x, rng) == UpdateStatus::ok);
      }
    };
    steps(6);
    REQUIRE(lu.update_nnz() > 0);
    auto o = lu.options();
    o.update = second;
    lu.set_options(o);
    // the updates made stay readable, and more of them follow
    CHECK(check_solves(lu, b, 4, rng) <= 1e-12);
    steps(4);
    CHECK(check_solves(lu, b, 4, rng) <= 1e-12);
    // the next factor takes the method asked for
    REQUIRE(lu.factor(b.view()).has_value());
    steps(6);
    CHECK(check_solves(lu, b, 4, rng) <= 1e-12);
    // no update live: the change is immediate, a spike saved before it
    // belongs to the other method
    REQUIRE(lu.factor(b.view()).has_value());
    x.clear();
    x.push(3, 1.0);
    lu.ftran(x, /*save_spike=*/true);
    o.update = first;
    lu.set_options(o);
    steps(4);
    CHECK(check_solves(lu, b, 4, rng) <= 1e-12);
  }
}

TEST_CASE("BasisLu: the drop tolerance judges z / d, not z")  // NOLINT
{
  // diag(1, 1e-10) with a coupling: x_1 = 9e-15 / 1e-10 is no zero
  Basis b;
  b.m = 3;
  b.cols = {
      {.rows = {0}, .vals = {1.0}},
      {.rows = {1}, .vals = {1e-10}},
      {.rows = {0, 2}, .vals = {0.5, 1.0}},
  };
  b.build();
  for (const SolveMode mode :
       {SolveMode::automatic, SolveMode::dense, SolveMode::hypersparse})
  {
    CAPTURE(static_cast<int>(mode));
    BasisLu lu(BasisLuOptions {.solve_mode = mode});
    REQUIRE(lu.factor(b.view()).has_value());
    for (const bool transpose : {false, true}) {
      CAPTURE(transpose);
      SparseVec v(3);
      v.push(0, 1.0);
      v.push(1, 9e-15);
      transpose ? lu.btran(v) : lu.ftran(v);
      CHECK(v.array[1] == doctest::Approx(9e-5));
      CHECK(consistent(v));
      std::vector<double> d {1.0, 9e-15, 0.0};
      transpose ? lu.btran(std::span<double>(d))
                : lu.ftran(std::span<double>(d));
      CHECK(d[1] == doctest::Approx(9e-5));
      // a result at the tolerance is still dropped
      v.clear();
      v.push(0, 1.0);
      v.push(1, 1e-25);
      transpose ? lu.btran(v) : lu.ftran(v);
      CHECK(v.array[1] == 0.0);
      CHECK(consistent(v));
    }
  }
}

TEST_CASE("BasisLu: default drops on a basis in small units")  // NOLINT
{
  // B and b in units of 2^-40: x is that of the unscaled system, and the
  // entries of the updated U are no smaller next to their pivots
  const double scale = 0x1p-40;
  for (const UpdateMethod method :
       {UpdateMethod::forrest_tomlin, UpdateMethod::product_form})
  {
    CAPTURE(static_cast<int>(method));
    auto b = random_basis(150, 0.3, 5, 37);
    scale_basis(b,
                std::vector<double>(ux(b.m), scale),
                std::vector<double>(ux(b.m), 1.0));
    BasisLu lu(BasisLuOptions {.update = method});
    REQUIRE(lu.factor(b.view()).has_value());
    std::mt19937 rng(15);  // NOLINT(bugprone-random-generator-seed)
    std::uniform_real_distribution<double> mult(-1.0, 1.0);
    SparseVec x(b.m);
    for (Index p = 0; p < 30; ++p) {
      // slot p: its column plus parts of two others
      std::vector<double> xs(ux(b.m), 0.0);
      xs[ux(p)] = 2.0;
      xs[ux(p + 40)] = mult(rng);
      xs[ux(p + 80)] = mult(rng);
      std::vector<double> aq;
      b.mul(xs, aq);
      load(x, aq);
      lu.ftran(x, /*save_spike=*/true);
      REQUIRE(lu.update(x, p) == UpdateStatus::ok);
      Col c;
      for (Index i = 0; i < b.m; ++i) {
        if (aq[ux(i)] != 0.0) {
          c.rows.push_back(i);
          c.vals.push_back(aq[ux(i)]);
        }
      }
      b.cols[ux(p)] = std::move(c);
      b.build();
    }
    for (Index k = 0; k < 6; ++k) {
      auto rhs = random_dense(b.m, 5, rng);
      for (double& a : rhs) {
        a *= scale;
      }
      SparseVec v(b.m);
      load(v, rhs);
      lu.ftran(v);
      CHECK(resid(b, dense_of(v), rhs) <= 1e-12);
    }
    CHECK(check_solves(lu, b, 4, rng) <= 1e-12);
  }
}

TEST_CASE("BasisLu: stored zeros and values near the overflow")
{
  // column 1 stores a zero in row 0 and in row 2: no entry of the factor
  const std::vector<Index> ptr {
      0,
      2,
      5,
      7,
  };
  const std::vector<Index> idx {
      0,
      1,
      0,
      1,
      2,
      1,
      2,
  };
  std::vector<double> val {
      2.0,
      1.0,
      0.0,
      4.0,
      -0.0,
      1.0,
      5.0,
  };
  const CscView b {
      .n_rows = 3,
      .n_cols = 3,
      .col_ptr = ptr,
      .row_idx = idx,
      .values = val,
  };
  BasisLu lu;
  REQUIRE(lu.factor(b).has_value());
  CHECK(lu.l_nnz() + lu.u_nnz() == 2);  // beside the diagonal
  std::vector<double> x {
      2.0,
      6.0,
      5.0,
  };
  lu.ftran(std::span<double> {x});
  CHECK(x[0] == doctest::Approx(1.0));
  CHECK(x[1] == doctest::Approx(1.0));
  CHECK(x[2] == doctest::Approx(1.0));

  // finite values whose sum is not: accepted; one Inf or NaN among them:
  // refused, with its place
  for (double& v : val) {
    v *= 3e307;
  }
  REQUIRE(lu.factor(b).has_value());
  for (const double bad :
       {
           std::numeric_limits<double>::infinity(),
           std::numeric_limits<double>::quiet_NaN(),
       })
  {
    std::vector<double> v2 = val;
    v2[5] = bad;
    const auto r = lu.factor(CscView {
        .n_rows = 3,
        .n_cols = 3,
        .col_ptr = ptr,
        .row_idx = idx,
        .values = v2,
    });
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().status == Status::invalid_value);
  }
}

TEST_CASE("BasisLu: a small pivot alone in its row costs no accuracy")
{
  // column 0 = (p, 1, 1), row 0 has no other entry: for p above a
  // hundredth of the threshold it is a pivot of the triangular phase, and
  // B x = b is solved to rounding whatever the multipliers 1 / p
  for (const double p :
       {
           0.5,
           0.05,
           2e-3,
           1e-4,
           1e-8,
       })
  {
    const std::vector<Index> ptr {
        0,
        3,
        5,
        7,
    };
    const std::vector<Index> idx {
        0,
        1,
        2,
        1,
        2,
        1,
        2,
    };
    const std::vector<double> val {
        p,
        1.0,
        1.0,
        3.0,
        1.0,
        1.0,
        2.0,
    };
    BasisLu lu;
    REQUIRE(lu.factor(CscView {
                          .n_rows = 3,
                          .n_cols = 3,
                          .col_ptr = ptr,
                          .row_idx = idx,
                          .values = val,
                      })
                .has_value());
    CHECK((lu.stats().kernel_dim == 2) == (p > 1e-3));
    const std::vector<double> x0 {
        1.0,
        -2.0,
        3.0,
    };
    std::vector<double> x(3, 0.0);
    std::vector<double> ax(3, 0.0);
    for (std::size_t j = 0; j < 3; ++j) {
      for (Index q = ptr[j]; q < ptr[j + 1]; ++q) {
        x[ux(idx[ux(q)])] += val[ux(q)] * x0[j];
      }
    }
    const std::vector<double> rhs = x;
    lu.ftran(std::span<double> {x});
    for (std::size_t j = 0; j < 3; ++j) {
      for (Index q = ptr[j]; q < ptr[j + 1]; ++q) {
        ax[ux(idx[ux(q)])] += val[ux(q)] * x[j];
      }
    }
    for (std::size_t i = 0; i < 3; ++i) {
      CHECK(std::abs(ax[i] - rhs[i]) <= 1e-13);
    }
  }
}

TEST_CASE("BasisLu: refactor on the order of another basis")
{
  // same size, nothing else in common: whether the old order is walked to
  // the end or given up, the factors are those of the new basis
  Index fallbacks = 0;
  for (const std::uint32_t seed :
       {
           5U,
           17U,
           41U,
           71U,
       })
  {
    CAPTURE(seed);
    const auto first = random_basis(600, 0.6, 4, seed);
    const auto second = random_basis(600, 0.2, 5, seed + 1);
    BasisLu lu;
    REQUIRE(lu.factor(first.view()).has_value());
    REQUIRE(lu.refactor(second.view()).has_value());
    CHECK(lu.stats().refactors + lu.stats().refactor_fallbacks == 1);
    fallbacks += static_cast<Index>(lu.stats().refactor_fallbacks);
    // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
    std::mt19937 rng(seed);
    CHECK(check_solves(lu, second, 6, rng) <= 1e4 * k_eps);
  }
  CHECK(fallbacks > 0);
}

TEST_CASE("BasisLu: finishing a factor twice changes nothing")
{
  // the step rewrites the recorded rows and slots as pivot positions, in
  // place: a second pass would read positions as rows and slots
  const auto basis = random_basis(400, 0.3, 5, 29);
  const auto solves = [&](BasisLu& lu)
  {
    std::vector<double> x(ux(basis.m));
    for (std::size_t i = 0; i < x.size(); ++i) {
      x[i] = 1.0 + static_cast<double>(i % 7);
    }
    std::vector<double> y = x;
    lu.ftran(std::span<double>(x));
    lu.btran(std::span<double>(y));
    x.insert(x.end(), y.begin(), y.end());
    return x;
  };
  BasisLu lu;
  REQUIRE(lu.factor(basis.view()).has_value());
  const auto once = solves(lu);
  finish_again(lu);
  CHECK(lu.factored());
  CHECK(solves(lu) == once);

  REQUIRE(lu.refactor(basis.view()).has_value());
  const auto again = solves(lu);
  finish_again(lu);
  CHECK(solves(lu) == again);
  // NOLINTNEXTLINE(bugprone-random-generator-seed) reproducible
  std::mt19937 rng(29);
  CHECK(check_solves(lu, basis, 6, rng) <= 1e4 * k_eps);
}

}  // namespace basis_lu_test
