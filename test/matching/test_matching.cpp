// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      test_matching.cpp
 * @brief     Tests of the matching module; standard library only.
 *
 * Optimality is checked in two ways that share nothing with the solver:
 *  - small patterns: exhaustive enumeration of the reachable row subsets;
 *  - any size: a vertex cover as large as the matching (Koenig).
 */
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <numeric>
#include <string>

#include <gtlu/matching/matching.hpp>

#include "patterns.hpp"

#ifndef GTLU_NO_ALLOCATION_COUNT  // see CMakeLists.txt
namespace
{
std::size_t g_allocations = 0;

void* counted_alloc(std::size_t size)
{
  ++g_allocations;
  if (void* p = std::malloc(size == 0 ? 1 : size))
  {
    return p;
  }
  throw std::bad_alloc {};
}
}  // namespace

void* operator new(std::size_t size) { return counted_alloc(size); }
void* operator new[](std::size_t size) { return counted_alloc(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace
{

using namespace gtlu::matching;
using patterns::from_columns;
using patterns::Owned;

std::size_t g_checks = 0;
std::size_t g_failures = 0;
std::size_t g_cases = 0;

void check(bool good, const char* text, int line)
{
  ++g_checks;
  if (!good)
  {
    ++g_failures;
    if (g_failures <= 20)
    {
      std::printf("  FAILED line %d: %s\n", line, text);
    }
  }
}
#define CHECK(...) check(static_cast<bool>(__VA_ARGS__), #__VA_ARGS__, __LINE__)

template<class I>
std::size_t u(I i)
{
  return static_cast<std::size_t>(i);
}

/// Largest set of distinct rows that the columns can pick, by enumerating
/// every reachable set.  Up to 16 rows.
template<class I>
int brute_force(const Owned<I>& a)
{
  std::vector<char> reachable(std::size_t {1} << u(a.rows), 0);
  reachable[0] = 1;
  for (std::size_t c = 0; c < u(a.cols); ++c)
  {
    const auto before = reachable;
    for (std::size_t used = 0; used < before.size(); ++used)
    {
      if (before[used] == 0)
      {
        continue;
      }
      for (std::size_t k = u(a.ptr[c]); k < u(a.ptr[c + 1]); ++k)
      {
        const std::size_t bit = std::size_t {1} << u(a.idx[k]);
        if ((used & bit) == 0)
        {
          reachable[used | bit] = 1;
        }
      }
    }
  }
  int best = 0;
  for (std::size_t used = 0; used < reachable.size(); ++used)
  {
    if (reachable[used] != 0)
    {
      best = std::max(best, std::popcount(used));
    }
  }
  return best;
}

template<class I>
bool is_valid(const Owned<I>& a, const Matching<I>& r)
{
  if (!r.ok() || r.row_of_col.size() != u(a.cols) ||
      r.col_of_row.size() != u(a.rows))
  {
    return false;
  }
  I pairs = 0;
  for (std::size_t c = 0; c < u(a.cols); ++c)
  {
    const I row = r.row_of_col[c];
    if (row == -1)
    {
      continue;
    }
    if (row < 0 || row >= a.rows || u(r.col_of_row[u(row)]) != c)
    {
      return false;
    }
    const auto first = a.idx.begin() + static_cast<std::ptrdiff_t>(a.ptr[c]);
    const auto last = a.idx.begin() + static_cast<std::ptrdiff_t>(a.ptr[c + 1]);
    if (std::find(first, last, row) == last)
    {
      return false;
    }
    ++pairs;
  }
  const auto matched_rows =
      std::ranges::count_if(r.col_of_row, [](I c) { return c != -1; });
  return pairs == r.cardinality && matched_rows == pairs &&
         std::ranges::all_of(r.col_of_row,
                             [&](I c) { return c >= -1 && c < a.cols; });
}

/// Weak duality: any vertex cover is at least as large as any matching, so
/// a cover of equal size proves the matching maximum.
template<class I>
bool has_certificate(const Owned<I>& a, const Matching<I>& r)
{
  std::vector<char> col_seen(u(a.cols), 0);
  std::vector<char> row_seen(u(a.rows), 0);
  std::vector<std::size_t> todo;
  for (std::size_t c = 0; c < u(a.cols); ++c)
  {
    if (r.row_of_col[c] == -1)
    {
      col_seen[c] = 1;
      todo.push_back(c);
    }
  }
  while (!todo.empty())
  {
    const std::size_t c = todo.back();
    todo.pop_back();
    for (std::size_t k = u(a.ptr[c]); k < u(a.ptr[c + 1]); ++k)
    {
      const std::size_t row = u(a.idx[k]);
      row_seen[row] = 1;
      const I next = r.col_of_row[row];
      if (next != -1 && col_seen[u(next)] == 0)
      {
        col_seen[u(next)] = 1;
        todo.push_back(u(next));
      }
    }
  }
  // Cover: rows seen and columns not seen.
  for (std::size_t c = 0; c < u(a.cols); ++c)
  {
    for (std::size_t k = u(a.ptr[c]); k < u(a.ptr[c + 1]); ++k)
    {
      if (col_seen[c] != 0 && row_seen[u(a.idx[k])] == 0)
      {
        return false;
      }
    }
  }
  const auto cover = std::ranges::count(col_seen, char {0}) +
                     std::ranges::count(row_seen, char {1});
  return cover == r.cardinality;
}

/// Everything that must hold for any well-formed pattern.
template<class I>
Matching<I> verify(const Owned<I>& a, Workspace<I>& ws)
{
  auto r = maximum_matching(a.view(), ws);
  const bool valid = is_valid(a, r);
  CHECK(valid);
  if (valid)
  {
    CHECK(has_certificate(a, r));
  }
  const auto fresh = maximum_matching(a.view());
  CHECK(fresh.row_of_col == r.row_of_col);
  CHECK(fresh.col_of_row == r.col_of_row);
  const auto rank = structural_rank(a.view(), ws);
  CHECK(rank.ok());
  CHECK(rank.cardinality == r.cardinality);
  return r;
}

template<class I>
Matching<I> verify(const Owned<I>& a)
{
  Workspace<I> ws;
  return verify(a, ws);
}

template<class I>
bool is_identity(const Matching<I>& r)
{
  for (std::size_t c = 0; c < r.row_of_col.size(); ++c)
  {
    if (r.row_of_col[c] != (c < r.col_of_row.size() ? static_cast<I>(c) : -1))
    {
      return false;
    }
  }
  return true;
}

template<class I>
void hand_cases()
{
  using V = std::vector<I>;
  {
    const auto r = verify(from_columns<I>(3, {{0}, {1}, {2}}));
    CHECK(r.cardinality == 3);
    CHECK(r.row_of_col == V {0, 1, 2});
  }
  {  // permutation: a single perfect matching
    const auto r = verify(from_columns<I>(3, {{2}, {0}, {1}}));
    CHECK(r.row_of_col == V {2, 0, 1});
    CHECK(r.col_of_row == V {1, 2, 0});
  }
  {  // greedy start is wrong, one swap repairs it
    const auto r = verify(from_columns<I>(2, {{0, 1}, {0}}));
    CHECK(r.row_of_col == V {1, 0});
  }
  {  // the search has to step back out of a dead end
    const auto r =
        verify(from_columns<I>(5, {{0, 1}, {1}, {2, 3}, {3, 4}, {0, 2}}));
    CHECK(r.cardinality == 5);
  }
}

template<class I>
void singular_cases()
{
  using V = std::vector<I>;
  CHECK(verify(from_columns<I>(3, {{0}, {}, {2}})).cardinality == 2);
  CHECK(verify(from_columns<I>(3, {{0}, {0}, {0}})).cardinality == 1);
  CHECK(verify(from_columns<I>(3, {{0, 1}, {0, 1}, {0, 1}})).cardinality == 2);
  // Hall violator: columns 1..3 share rows {1, 2}
  CHECK(verify(from_columns<I>(4, {{0, 1, 2, 3}, {1, 2}, {1, 2}, {1, 2}}))
            .cardinality == 3);
  const auto zero = verify(from_columns<I>(3, {{}, {}, {}}));
  CHECK(zero.cardinality == 0);
  CHECK(zero.row_of_col == V {-1, -1, -1});
  CHECK(zero.col_of_row == V {-1, -1, -1});
}

template<class I>
void rectangular_cases()
{
  using V = std::vector<I>;
  const auto wide = verify(from_columns<I>(2, {{0}, {0, 1}, {1}, {0}}));
  CHECK(wide.cardinality == 2);
  CHECK(wide.row_of_col == V {0, 1, -1, -1});
  const auto tall = verify(from_columns<I>(4, {{3}, {3, 0}}));
  CHECK(tall.cardinality == 2);
  CHECK(tall.row_of_col == V {3, 0});
  CHECK(tall.col_of_row == V {1, -1, -1, 0});
  // full rank only through columns past the diagonal
  CHECK(verify(from_columns<I>(2, {{}, {}, {0}, {0, 1}})).cardinality == 2);
}

template<class I>
void empty_cases()
{
  const auto no_ptr = maximum_matching(Pattern<I> {});
  CHECK(no_ptr.ok());
  CHECK(no_ptr.cardinality == 0);
  CHECK(verify(Owned<I> {0}).cardinality == 0);
  const auto rows_only = verify(Owned<I> {3});
  CHECK(rows_only.col_of_row == std::vector<I> {-1, -1, -1});
  CHECK(verify(from_columns<I>(0, {{}, {}})).cardinality == 0);
}

template<class I>
void duplicate_cases()
{
  CHECK(verify(from_columns<I>(2, {{0, 0, 0}, {0, 0}})).cardinality == 1);
  CHECK(verify(from_columns<I>(3, {{0, 1, 0, 1}, {0, 0}, {1, 2, 2, 1}}))
            .cardinality == 3);
}

template<class I>
void identity_cases()
{
  // The diagonal comes last in each column and other choices come first.
  for (const auto& [m, n] : {std::pair<I, I> {6, 6}, {6, 9}, {9, 6}})
  {
    Owned<I> a {m};
    for (I c = 0; c < n; ++c)
    {
      for (I r = m; r-- > 0;)
      {
        if (r != c)
        {
          a.entry(r);
        }
      }
      if (c < m)
      {
        a.entry(c);
      }
      a.close_column();
    }
    CHECK(is_identity(verify(a)));
  }
  std::mt19937_64 gen {7};
  for (int t = 0; t < 500; ++t)
  {
    const I n = static_cast<I>(1 + gen() % 40);
    Owned<I> a {n};
    for (I c = 0; c < n; ++c)
    {
      const std::uint64_t before = gen() % 4;
      for (std::uint64_t d = 0; d < before; ++d)
      {
        a.entry(static_cast<I>(gen() % static_cast<std::uint64_t>(n)));
      }
      a.entry(c);
      a.close_column();
    }
    CHECK(is_identity(verify(a)));
  }
}

template<class I>
void long_paths()
{
  constexpr I n = 1'200'000;
  const auto open = patterns::chain<I>(n);
  const auto r = verify(open);
  CHECK(r.cardinality == n);
  // the only perfect matching: every column moved off the diagonal
  bool shifted = r.row_of_col.back() == 0;
  for (std::size_t c = 0; c + 1 < u(n); ++c)
  {
    shifted = shifted && u(r.row_of_col[c]) == c + 1;
  }
  CHECK(shifted);
  CHECK(verify(patterns::chain<I>(n, false)).cardinality == n - 1);
  const auto steps = patterns::staircase<I>(20'000);
  CHECK(verify(steps).cardinality == steps.cols);
}

template<class I>
void malformed_cases()
{
  using V = std::vector<I>;
  const auto status_of = [](I m, I n, const V& ptr, const V& idx)
  {
    const Pattern<I> p {.rows = m, .cols = n, .col_ptr = ptr, .row_idx = idx};
    const auto full = maximum_matching(p);
    const auto rank = structural_rank(p);
    CHECK(full.status == rank.status);
    CHECK(full.status == validate(p));
    if (!full.ok())
    {
      CHECK(full.cardinality == 0 && rank.cardinality == 0);
      CHECK(full.row_of_col.empty() && full.col_of_row.empty());
    }
    return full.status;
  };
  constexpr I big = std::numeric_limits<I>::max();
  constexpr I low = std::numeric_limits<I>::min();
  CHECK(status_of(-1, 1, {0, 0}, {}) == Status::negative_dimension);
  CHECK(status_of(1, low, {0, 0}, {}) == Status::negative_dimension);
  CHECK(status_of(2, 2, {0, 1}, {0}) == Status::col_ptr_size);
  CHECK(status_of(2, 2, {0, 1, 1, 1}, {0}) == Status::col_ptr_size);
  CHECK(status_of(2, 2, {}, {}) == Status::col_ptr_size);
  CHECK(status_of(2, big, {0, 1}, {0}) == Status::col_ptr_size);
  CHECK(status_of(2, 2, {1, 1, 2}, {0, 1}) == Status::col_ptr_start);
  CHECK(status_of(2, 2, {-1, 1, 2}, {0, 1}) == Status::col_ptr_start);
  CHECK(status_of(2, 2, {0, 2, 1}, {0, 1}) == Status::col_ptr_decreasing);
  CHECK(status_of(2, 2, {0, big, 1}, {0}) == Status::col_ptr_decreasing);
  CHECK(status_of(2, 2, {0, 0, low}, {0}) == Status::col_ptr_decreasing);
  CHECK(status_of(2, 2, {0, 1, 3}, {0, 1}) == Status::row_idx_size);
  CHECK(status_of(2, 1, {0, big}, {0, 1}) == Status::row_idx_size);
  CHECK(status_of(2, 2, {0, 1, 2}, {0, 2}) == Status::row_out_of_range);
  CHECK(status_of(2, 2, {0, 1, 2}, {-1, 0}) == Status::row_out_of_range);
  CHECK(status_of(2, 1, {0, 1}, {big}) == Status::row_out_of_range);
  CHECK(status_of(0, 1, {0, 1}, {0}) == Status::row_out_of_range);
  if constexpr (sizeof(I) == 8)
  {  // must not be cut to 32 bits
    CHECK(status_of(2, 1, {0, 1}, {(I {1} << 32) + 1}) ==
          Status::row_out_of_range);
  }
  // spare capacity past col_ptr[cols] is not part of the pattern
  CHECK(status_of(2, 1, {0, 1}, {0, 99}) == Status::ok);

  const auto a = from_columns<I>(2, {{0}, {1}});
  Workspace<I> ws;
  V rows(1, 77);
  V cols(2, 77);
  CHECK(maximum_matching<I>(a.view(), rows, cols, ws).status ==
        Status::output_size);
  CHECK(rows == V {77} && cols == V {77, 77});
  for (int s = 0; s <= static_cast<int>(Status::output_size); ++s)
  {
    CHECK(!describe(static_cast<Status>(s)).empty());
    CHECK(describe(static_cast<Status>(s)) != "unknown status");
  }
}

template<class I>
void random_small()
{
  std::mt19937_64 gen {20240511};
  Workspace<I> ws;  // reused on purpose: old contents must not matter
  std::size_t below_full = 0;
  for (int t = 0; t < 20'000; ++t)
  {
    const I m = static_cast<I>(gen() % 9);
    const I n = static_cast<I>(gen() % 9);
    const std::uint64_t density = 5 + gen() % 60;
    Owned<I> a {m};
    for (I c = 0; c < n; ++c)
    {
      for (I r = 0; r < m; ++r)
      {
        if (gen() % 100 < density)
        {
          a.entry(r);
          if (gen() % 8 == 0)
          {
            a.entry(static_cast<I>(gen() % static_cast<std::uint64_t>(m)));
          }
        }
      }
      std::shuffle(a.idx.begin() + static_cast<std::ptrdiff_t>(a.ptr.back()),
                   a.idx.end(), gen);
      a.close_column();
    }
    const auto r = verify(a, ws);
    CHECK(r.cardinality == brute_force(a));
    below_full += r.cardinality < std::min(m, n) ? 1U : 0U;
  }
  // the sample must hold both kinds in quantity
  CHECK(below_full > 2'000 && below_full < 18'000);
}

/// Every pattern up to 3 x 4 and 4 x 3.
template<class I>
void exhaustive_tiny()
{
  Workspace<I> ws;
  for (const auto& [m, n] : {std::pair<I, I> {3, 3}, {3, 4}, {4, 3}})
  {
    for (unsigned bits = 0; bits < (1U << u(m * n)); ++bits)
    {
      Owned<I> a {m};
      for (I c = 0; c < n; ++c)
      {
        for (I r = 0; r < m; ++r)
        {
          if (((bits >> u(c * m + r)) & 1U) != 0)
          {
            a.entry(r);
          }
        }
        a.close_column();
      }
      CHECK(verify(a, ws).cardinality == brute_force(a));
    }
  }
}

template<class I>
void random_medium()
{
  std::mt19937_64 gen {99};
  Workspace<I> ws;
  for (int t = 0; t < 1'500; ++t)
  {
    const I m = static_cast<I>(1 + gen() % 400);
    const I n = static_cast<I>(1 + gen() % 400);
    const auto a = patterns::random_uniform<I>(
        m, n, static_cast<int>(1 + gen() % 5), gen());
    const auto r = verify(a, ws);
    CHECK(verify(patterns::transpose(a), ws).cardinality == r.cardinality);
  }
  for (const int degree : {2, 3, 4})
  {
    verify(patterns::random_uniform<I>(200'000, 200'000, degree, 5), ws);
  }
}

/// Hopeless regions on both sides next to a part that needs many phases,
/// which is where searching from the rows and discarding matter.
template<class I>
void hopeless_regions()
{
  Workspace<I> ws;
  for (const auto& [size, stairs] :
       {std::pair<I, I> {4, 60}, {60, 2'000}, {2'000, 6'000}})
  {
    const auto a = patterns::hopeless_blocks<I>(size, stairs);
    const auto r = verify(a, ws);
    CHECK(r.cardinality < a.cols && r.cardinality < a.rows);
    CHECK(verify(patterns::transpose(a), ws).cardinality == r.cardinality);
  }
  std::mt19937_64 gen {3};
  for (int t = 0; t < 1'000; ++t)
  {  // live and hopeless parts, connected
    const I n = static_cast<I>(20 + gen() % 100);
    auto a = patterns::staircase<I>(n);
    for (I c = 0; c < n / 4; ++c)
    {
      a.entry(static_cast<I>(gen() % static_cast<std::uint64_t>(a.rows)));
      a.entry(static_cast<I>(gen() % static_cast<std::uint64_t>(a.rows)));
      a.close_column();
    }
    a.rows += static_cast<I>(gen() % 20);
    const auto r = verify(a, ws);
    CHECK(verify(patterns::transpose(a), ws).cardinality == r.cardinality);
  }
}

#ifndef GTLU_NO_ALLOCATION_COUNT
template<class I>
void no_allocation()
{
  const auto a = patterns::random_uniform<I>(3'000, 3'000, 3, 1);
  const auto b = patterns::random_uniform<I>(500, 2'000, 2, 2);
  std::vector<I> rows(u(a.cols));
  std::vector<I> cols(u(a.rows));
  Workspace<I> ws;
  ws.reserve(a.rows, a.cols, a.ptr.back());
  const std::size_t before = g_allocations;
  const auto first = maximum_matching<I>(a.view(), rows, cols, ws);
  const auto rank_a = structural_rank(a.view(), ws);
  const auto rank_b = structural_rank(b.view(), ws);
  const std::size_t after = g_allocations;
  CHECK(after == before);
  CHECK(first.cardinality == rank_a.cardinality);
  CHECK(first.cardinality < a.cols);  // i.e. the search did run
  CHECK(rank_b.cardinality == structural_rank(b.view()).cardinality);
  ws.reserve(-1, -1, -1);
}
#endif

void run(const char* name, void (*body32)(), void (*body64)())
{
  const std::size_t checks = g_checks;
  const std::size_t failures = g_failures;
  body32();
  body64();
  g_cases += 2;
  std::printf("%-18s %9zu checks  %s\n", name, g_checks - checks,
              g_failures == failures ? "ok" : "FAILED");
}
#define RUN(name) run(#name, name<std::int32_t>, name<std::int64_t>)

}  // namespace

int main()
{
  RUN(hand_cases);
  RUN(singular_cases);
  RUN(rectangular_cases);
  RUN(empty_cases);
  RUN(duplicate_cases);
  RUN(identity_cases);
  RUN(long_paths);
  RUN(malformed_cases);
  RUN(exhaustive_tiny);
  RUN(random_small);
  RUN(random_medium);
  RUN(hopeless_regions);
#ifndef GTLU_NO_ALLOCATION_COUNT
  RUN(no_allocation);
#endif
  std::printf("%zu cases, %zu checks, %zu failures\n", g_cases, g_checks,
              g_failures);
  return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
