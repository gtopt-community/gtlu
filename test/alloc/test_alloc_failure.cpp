// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_alloc_failure.cpp
 * @brief     A failed allocation leaves every object usable: the call
 *            repeated with memory available gives the right answer
 *
 * Its own executable: it replaces the global operator new, to let the
 * k-th allocation of a call fail, for every k until the call needs fewer
 * than k allocations.  Run under AddressSanitizer it also shows that no
 * workspace of a partial size is used.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <print>
#include <random>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <gtlu/basis_lu.hpp>
#include <gtlu/sparse_lu.hpp>

namespace
{
/// Allocations until one fails; negative: none fails.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
long g_countdown {-1};
}  // namespace

// NOLINTBEGIN(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory,misc-use-internal-linkage)
void* operator new(std::size_t n)
{
  if (g_countdown >= 0) {
    --g_countdown;
    if (g_countdown < 0) {
      throw std::bad_alloc();
    }
  }
  if (void* p = std::malloc(n == 0 ? 1 : n)) {
    return p;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t n)
{
  return operator new(n);
}
void operator delete(void* p) noexcept
{
  std::free(p);
}
void operator delete[](void* p) noexcept
{
  std::free(p);
}
void operator delete(void* p, std::size_t /*n*/) noexcept
{
  std::free(p);
}
void operator delete[](void* p, std::size_t /*n*/) noexcept
{
  std::free(p);
}
// NOLINTEND(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory,misc-use-internal-linkage)

namespace
{

using namespace gtlu;

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
int g_failures {0};

void check(bool ok, std::string_view what, long k)
{
  if (!ok) {
    ++g_failures;
    std::println(stderr, "FAIL {} (allocation {})", what, k);
  }
}

/// Runs `call` with its k-th allocation failing; true when one did.  What
/// the call returns (a refusal, when the library caught the failure) is
/// not of interest: the state it leaves is.
template<class F>
bool fails_at(long k, F&& call)
{
  g_countdown = k;
  try {
    [[maybe_unused]] const bool ok = std::forward<F>(call)();
  } catch (const std::bad_alloc&) {
    g_countdown = -1;
    return true;
  }
  const bool hit = g_countdown < 0;  // caught by the library: a Status
  g_countdown = -1;
  return hit;
}

std::size_t uz(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

struct Matrix
{
  Pattern p;
  std::vector<double> v;
};

/// A permuted diagonal of large entries (on the diagonal itself without
/// `permuted`) plus a few small ones per column: nonsingular, with fill.
Matrix matrix(Index n, Index extra, bool permuted, unsigned seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> val(-1.0, 1.0);
  std::uniform_int_distribution<Index> pos(0, n - 1);
  std::vector<Index> perm(uz(n));
  for (Index i = 0; i < n; ++i) {
    perm[uz(i)] = i;
  }
  if (permuted) {
    std::ranges::shuffle(perm, rng);
  }
  RawPatternBuilder pb(n);
  std::vector<double> t;
  const auto add = [&](Index i, Index j, double a)
  {
    pb.add(i, j);
    t.push_back(a);
  };
  for (Index j = 0; j < n; ++j) {
    add(j, j, permuted ? 0.01 : 0.0);  // the blocks need the diagonal
    add(perm[uz(j)], j, 6.0 + val(rng));
    for (Index e = 0; e < extra; ++e) {
      add(pos(rng), j, val(rng));
    }
  }
  IndexVector<Index> slot;
  Matrix m;
  m.p = pb.finish(slot);
  m.v.assign(uz(m.p.nnz()), 0.0);
  for (Index k = 0; k < slot.size(); ++k) {
    m.v[uz(slot[k])] += t[uz(k)];
  }
  return m;
}

/// max_i |b - op(A) x|_i / (|op(A)| |x| + |b|)_i is at the rounding level
bool solved(const Matrix& m,
            const std::vector<double>& x,
            const std::vector<double>& b,
            bool transpose)
{
  const auto berr = backward_error(m.p, m.v, x, b, transpose);
  return berr.has_value() && *berr <= 1e-10;
}

CscView view(const Matrix& m)
{
  return {
      .n_rows = m.p.n,
      .n_cols = m.p.n,
      .col_ptr = m.p.col_ptr,
      .row_idx = m.p.row_idx,
      .values = m.v,
  };
}

bool basis_solves(BasisLu& lu, const Matrix& m)
{
  bool ok = true;
  for (const bool transpose : {false, true}) {
    const std::vector<double> b(uz(m.p.n), 1.0);
    auto x = b;
    transpose ? lu.btran(std::span<double>(x)) : lu.ftran(std::span<double>(x));
    ok = ok && lu.last_solve_ok() && solved(m, x, b, transpose);
    SparseVec v(m.p.n);
    v.push(3, 1.0);
    std::vector<double> e(uz(m.p.n), 0.0);
    e[3] = 1.0;
    transpose ? lu.btran(v) : lu.ftran(v);
    ok = ok && solved(m, {v.array.begin(), v.array.end()}, e, transpose);
  }
  return ok;
}

/// A factor of a larger basis than the one held, failing at every
/// allocation, then repeated.
void basis_factor(const BasisLuOptions& opts, std::string_view what)
{
  const auto small = matrix(30, 3, /*permuted=*/true, 5);
  const auto large = matrix(80, 4, /*permuted=*/true, 6);
  bool hit = true;
  for (long k = 0; hit; ++k) {
    BasisLu lu(opts);
    check(lu.factor(view(small)).has_value(), what, k);
    hit = fails_at(k, [&] { return lu.factor(view(large)).has_value(); });
    if (hit) {
      check(!lu.factored(), what, k);
      std::vector<double> b(uz(large.p.n), 1.0);
      lu.ftran(std::span<double>(b));  // refused
      check(!lu.last_solve_ok(), what, k);
      check(lu.factor(view(large)).has_value(), what, k);
    }
    check(basis_solves(lu, large), what, k);
    // the same storage, a refactor and a smaller basis
    check(lu.refactor(view(large)).has_value(), what, k);
    check(basis_solves(lu, large), what, k);
    check(lu.factor(view(small)).has_value(), what, k);
    check(basis_solves(lu, small), what, k);
  }
}

/// Updates that double the columns of B one by one: a failed one drops
/// the factors, a factor of the current B follows.
void basis_update(const BasisLuOptions& opts, std::string_view what)
{
  bool hit = true;
  for (long k = 0; hit; ++k) {
    auto m = matrix(60, 4, /*permuted=*/true, 7);
    BasisLu lu(opts);
    check(lu.factor(view(m)).has_value(), what, k);
    SparseVec x(m.p.n);
    Index done = 0;
    hit = fails_at(
        k,
        [&]
        {
          for (; done < 40; ++done) {
            const Index j = done;
            x.clear();
            for (Index q = m.p.col_ptr[j]; q < m.p.col_ptr[j + 1]; ++q) {
              x.push(m.p.row_idx[q], 2.0 * m.v[uz(q)]);
            }
            lu.ftran(x, /*save_spike=*/true);
            if (lu.update(x, j) != UpdateStatus::ok) {
              return false;
            }
            for (Index q = m.p.col_ptr[j]; q < m.p.col_ptr[j + 1]; ++q) {
              m.v[uz(q)] *= 2.0;
            }
          }
          return true;
        });
    if (hit) {
      check(!lu.factored(), what, k);
      check(lu.factor(view(m)).has_value(), what, k);
    } else {
      check(done == 40, what, k);
    }
    check(basis_solves(lu, m), what, k);
  }
}

bool numeric_solves(Numeric& num, const Matrix& m)
{
  bool ok = true;
  const std::vector<Index> nz {3, 40};
  for (const bool transpose : {false, true}) {
    std::vector<double> b(uz(m.p.n), 1.0);
    auto x = b;
    ok = ok
        && (transpose ? num.solve_transpose(m.v, x) : num.solve(m.v, x))
               .has_value()
        && solved(m, x, b, transpose);
    b.assign(uz(m.p.n), 0.0);
    b[3] = 1.0;
    b[40] = -1.0;
    x = b;
    ok = ok
        && (transpose ? num.solve_sparse_transpose(m.v, nz, x)
                      : num.solve_sparse(m.v, nz, x))
               .has_value()
        && solved(m, x, b, transpose);
  }
  return ok;
}

/// The first factor, then the first solves, each failing at every
/// allocation and then repeated.
void numeric(Options opts, bool permuted, std::string_view what)
{
  opts.refine_max_iter = 3;
  const auto m = matrix(100, 3, permuted, 11);
  const auto sym = analyze(Backend::builtin, m.p, opts);
  check(sym.has_value(), what, -1);
  if (!sym) {
    return;
  }
  bool hit = true;
  for (long k = 0; hit; ++k) {
    Numeric num(*sym);
    hit = fails_at(k, [&] { return num.factor(m.v).has_value(); });
    if (hit) {
      check(num.factor(m.v).has_value(), what, k);
    }
    check(numeric_solves(num, m), what, k);
    check(num.refactor(m.v).has_value(), what, k);
    check(numeric_solves(num, m), what, k);
  }
  hit = true;
  for (long k = 0; hit; ++k) {
    Numeric num(*sym);
    check(num.factor(m.v).has_value(), what, k);
    hit = fails_at(k, [&] { return numeric_solves(num, m); });
    check(numeric_solves(num, m), what, k);
  }
}

}  // namespace

int main()  // NOLINT(bugprone-exception-escape)
{
  for (const auto update :
       {UpdateMethod::forrest_tomlin, UpdateMethod::product_form})
  {
    for (const bool triangular : {true, false}) {
      const BasisLuOptions o {
          .refactor_triangular = triangular,
          .update = update,
          .storage_headroom = 1.0,
      };
      basis_factor(o, "BasisLu factor");
      basis_update(o, "BasisLu update");
    }
  }
  Options o;
  numeric(o, /*permuted=*/false, "static order");
  o.max_threads = 2;
  o.parallel_min_work = 0.0;
  o.pivot_perturbation = true;
  numeric(o, /*permuted=*/false, "static order, parallel");
  o = {};
  o.pivoting = Pivoting::threshold;
  numeric(o, /*permuted=*/true, "threshold");
  o.scaling = Scaling::max;
  o.threshold_row_test = true;
  numeric(o, /*permuted=*/true, "threshold, scaled, row test");
  o = {};
  o.threshold_fallback = true;
  numeric(o, /*permuted=*/true, "threshold fallback");
  o = {};
  o.block_size = 2;
  numeric(o, /*permuted=*/false, "block path");
  if (g_failures == 0) {
    std::println(stderr, "ok   every failed allocation was recovered from");
  }
  return g_failures == 0 ? 0 : 1;
}
