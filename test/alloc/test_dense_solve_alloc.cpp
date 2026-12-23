// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_dense_solve_alloc.cpp
 * @brief     Allocations of `Numeric::solve` / `solve_transpose` on the
 *            node schedule (a global operator new counter)
 *
 * Its own executable: replacing operator new here cannot reach the
 * doctest suite.  After the first factor, refactors and ordinary solves
 * allocate nothing, from the first call on.  Transposed solves build a
 * schedule of their own once per `Symbolic`, in the solve that brings the
 * columns asked for to 16: nothing before it and nothing after it.
 */

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <print>
#include <vector>

#include <gtlu/sparse_lu.hpp>

namespace
{
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::atomic<long> g_allocs {0};
}  // namespace

// NOLINTBEGIN(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory,misc-use-internal-linkage)
void* operator new(std::size_t n)
{
  g_allocs.fetch_add(1, std::memory_order_relaxed);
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

using gtlu::Index;

/// A ring of buses with two equations each, coupled by full 2 x 2 blocks:
/// every row pairs up, so the factor has the node schedule.
struct Ring
{
  gtlu::Pattern pattern;
  std::vector<double> values;
};

[[nodiscard]] Ring make_ring(Index buses)
{
  Ring r;
  r.pattern.n = 2 * buses;
  r.pattern.col_ptr.push_back(0);
  for (Index j = 0; j < 2 * buses; ++j) {
    const Index bus = j / 2;
    for (Index i = 0; i < 2 * buses; ++i) {
      const Index gap = std::abs((i / 2) - bus);
      if (gap > 1 && gap != buses - 1) {
        continue;
      }
      r.pattern.row_idx.push_back(i);
      r.values.push_back(i == j ? 9.0 : 1.0 / (2.0 + ((i + (3 * j)) % 7)));
    }
    r.pattern.col_ptr.push_back(static_cast<Index>(r.values.size()));
  }
  return r;
}

[[nodiscard]] int run()
{
  const auto ring = make_ring(60);
  auto sym = gtlu::analyze(gtlu::Backend::builtin, ring.pattern, {});
  if (!sym) {
    return 2;
  }
  gtlu::Numeric lu(*sym);
  if (!lu.factor(ring.values)) {
    return 2;
  }
  std::vector<double> x(static_cast<std::size_t>(ring.pattern.n), 1.0);
  int failed = 0;
  const auto count =
      [&](const char* what, bool transpose, int solves, long most)
  {
    const long before = g_allocs.load();
    bool ok = true;
    for (int k = 0; k < solves; ++k) {
      ok = ok && lu.refactor(ring.values).has_value();
      ok = ok && (transpose ? lu.solve_transpose(x) : lu.solve(x)).has_value();
      ok = ok
          && (transpose ? lu.solve_transpose(ring.values, x)
                        : lu.solve(ring.values, x))
                 .has_value();
    }
    const long n = g_allocs.load() - before;
    std::println("{}: {} allocations", what, n);
    if (!ok || n > most || (most > 0 && n == 0)) {
      std::println(stderr, "{}: expected at most {}", what, most);
      failed = 1;
    }
  };
  count("ordinary solves from the first one", false, 20, 0);
  // each round asks for two transposed columns
  count("the first 14 transposed solves", true, 7, 0);
  count("the 16th builds the schedule", true, 1, 64);
  count("transposed solves after it", true, 20, 0);
  count("ordinary solves after it", false, 20, 0);
  // the schedule belongs to the symbolic object: a new numeric finds it
  gtlu::Numeric other(*sym);
  if (!other.factor(ring.values)) {
    return 2;
  }
  const long before = g_allocs.load();
  if (!other.solve(x) || !other.solve_transpose(x)) {
    return 2;
  }
  if (g_allocs.load() != before) {
    std::println(stderr, "a second numeric object allocates in its solves");
    failed = 1;
  }
  return failed;
}

}  // namespace

int main()
{
  try {
    return run();
  } catch (...) {
    return 3;
  }
}
