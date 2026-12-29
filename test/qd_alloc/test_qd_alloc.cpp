// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_qd_alloc.cpp
 * @brief     The quasi-definite LDL^T allocates nothing after the first
 *            factor and solve
 *
 * Its own executable (`gtlu_qd_alloc_test`): it replaces the global
 * operator new / delete with counting versions, which must not leak
 * into the main test binary.
 */

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <new>
#include <print>
#include <random>
#include <vector>

#include <gtlu/executor.hpp>
#include <gtlu/quasi_definite.hpp>

namespace
{
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<std::size_t> g_allocs {0};
}  // namespace

// NOLINTBEGIN(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory,misc-new-delete-overloads)
void* operator new(std::size_t n)
{
  ++g_allocs;
  if (void* p = std::malloc(n == 0 ? 1 : n)) {
    return p;
  }
  throw std::bad_alloc {};
}
// std::stable_sort takes its buffer from this one: from the same heap as
// the others, which AddressSanitizer checks
void* operator new(std::size_t n, const std::nothrow_t& /*tag*/) noexcept
{
  ++g_allocs;
  return std::malloc(n == 0 ? 1 : n);
}
void operator delete(void* p) noexcept
{
  std::free(p);
}
void operator delete(void* p, std::size_t /*n*/) noexcept
{
  std::free(p);
}
// NOLINTEND(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory,misc-new-delete-overloads)

namespace
{
using namespace gtlu;

/// [-H A^T; A 0] for a grid of m rows: short columns between neighbours,
/// and every tenth column longer, so that some are kept
struct System
{
  Pattern lower;
  std::vector<double> values;
  std::vector<double> reg;
  Index n1 {0};
};

System grid(Index side)
{
  // the same matrix in every run
  // NOLINTNEXTLINE(bugprone-random-generator-seed)
  std::mt19937_64 rng(3);
  std::uniform_real_distribution<double> u(0.1, 1.0);
  const Index m = side * side;
  System s;
  s.n1 = 3 * m;
  std::vector<Index> ptr {0};
  std::vector<Index> rows;
  for (Index j = 0; j < s.n1; ++j) {
    rows.push_back(j);
    s.values.push_back(-u(rng));
    const Index i = j % m;
    const Index far = j < 2 * m ? 1 : side;
    const Index step = j < m ? 0 : far;
    rows.push_back(s.n1 + i);
    s.values.push_back(u(rng));
    const int more = j % 10 == 0 ? 6 : 1;
    for (int k = 1; k <= more && step > 0 && i + (k * step) < m; ++k) {
      rows.push_back(s.n1 + i + (k * step));
      s.values.push_back(-u(rng));
    }
    ptr.push_back(static_cast<Index>(rows.size()));
  }
  for (Index i = 0; i < m; ++i) {
    rows.push_back(s.n1 + i);
    s.values.push_back(0.0);
    ptr.push_back(static_cast<Index>(rows.size()));
  }
  s.lower.n = s.n1 + m;
  s.lower.col_ptr = IndexVector<Index>(ptr.begin(), ptr.end());
  s.lower.row_idx = IndexVector<Index>(rows.begin(), rows.end());
  s.reg.assign(static_cast<std::size_t>(s.lower.n), 1e-10);
  return s;
}

template<class Factor>
int run(const System& s, int threads)
{
  auto symbolic = qd::analyze(s.lower, s.n1, {.max_threads = threads});
  if (!symbolic) {
    std::println(stderr, "FAIL: {}", symbolic.error().message);
    return 1;
  }
  Factor f(*symbolic);
  if (threads > 1) {
    f.set_executor(std::make_shared<ThreadPool>(threads));
  }
  std::vector<double> x(static_cast<std::size_t>(s.lower.n), 1.0);
  const std::size_t start = g_allocs;
  bool ok = f.factor(s.values, s.reg).has_value() && f.solve(x).has_value();
  const std::size_t before = g_allocs;
  for (int rep = 0; rep < 5; ++rep) {
    ok = f.factor(s.values, s.reg).has_value() && f.solve(x).has_value() && ok;
  }
  const std::size_t after = g_allocs;
  std::println(
      "{} threads: {} allocations in the first factor and solve, "
      "{} in the next 5",
      threads,
      before - start,
      after - before);
  if (!ok || after != before) {
    std::println(stderr, "FAIL with {} threads", threads);
    return 1;
  }
  return 0;
}

}  // namespace

int main()
try {
  const System s = grid(60);
  const int failures = run<qd::Numeric>(s, 1) + run<qd::Numeric>(s, 4)
      + run<qd::NumericDD>(s, 1) + run<qd::NumericDD>(s, 4);
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
} catch (const std::exception& e) {
  (void)std::fputs(e.what(), stderr);
  return EXIT_FAILURE;
}
