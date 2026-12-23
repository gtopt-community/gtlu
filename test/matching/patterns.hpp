// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      patterns.hpp
 * @brief     Pattern generators shared by the tests and the benchmark.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include <gtlu/matching/matching.hpp>

namespace patterns
{

template<class Index>
struct Owned
{
  Index rows {0};
  Index cols {0};
  std::vector<Index> ptr {0};
  std::vector<Index> idx {};

  Owned() = default;
  explicit Owned(Index m) : rows(m) {}

  void entry(Index row) { idx.push_back(row); }
  void close_column()
  {
    ptr.push_back(static_cast<Index>(idx.size()));
    ++cols;
  }
  [[nodiscard]] gtlu::matching::Pattern<Index> view() const
  {
    return {.rows = rows, .cols = cols, .col_ptr = ptr, .row_idx = idx};
  }
};

template<class Index>
Owned<Index> from_columns(Index rows,
                          const std::vector<std::vector<Index>>& columns)
{
  Owned<Index> a {rows};
  for (const auto& column : columns)
  {
    for (const Index r : column)
    {
      a.entry(r);
    }
    a.close_column();
  }
  return a;
}

template<class Index>
Owned<Index> transpose(const Owned<Index>& a)
{
  std::vector<std::vector<Index>> columns(static_cast<std::size_t>(a.rows));
  for (std::size_t c = 0; c + 1 < a.ptr.size(); ++c)
  {
    for (auto k = a.ptr[c]; k < a.ptr[c + 1]; ++k)
    {
      columns[static_cast<std::size_t>(a.idx[static_cast<std::size_t>(k)])]
          .push_back(static_cast<Index>(c));
    }
  }
  return from_columns(a.cols, columns);
}

/// Append a chain of n columns whose only augmenting path visits them all:
/// column j has rows {j, j + 1}, the last one only the chain's row 0.  The
/// greedy start takes the diagonal and leaves the last column out.  With
/// `open` false, the last free row is removed: no augmenting path exists.
template<class Index>
void append_chain(Owned<Index>& a, Index n, bool open = true)
{
  const Index base = a.rows;
  for (Index j = 0; j + 1 < n; ++j)
  {
    a.entry(base + j);
    if (open || j + 2 < n)
    {
      a.entry(base + j + 1);
    }
    a.close_column();
  }
  a.entry(base);
  a.close_column();
  a.rows += n;
}

template<class Index>
Owned<Index> chain(Index n, bool open = true)
{
  Owned<Index> a;
  append_chain(a, n, open);
  return a;
}

/// Chains of length 2, 3, 4, ...: each needs its own phase.
template<class Index>
Owned<Index> staircase(Index min_cols)
{
  Owned<Index> a;
  for (Index n = 2; a.cols < min_cols; ++n)
  {
    append_chain(a, n);
  }
  return a;
}

/// `degree` uniform draws per column (repetitions possible).
template<class Index>
Owned<Index> random_uniform(Index m, Index n, int degree, std::uint64_t seed)
{
  std::mt19937_64 gen {seed};
  Owned<Index> a {m};
  for (Index c = 0; c < n; ++c)
  {
    for (int d = 0; d < degree; ++d)
    {
      a.entry(static_cast<Index>(gen() % static_cast<std::uint64_t>(m)));
    }
    a.close_column();
  }
  return a;
}

/// Block diagonal: `a` then `b`.
template<class Index>
Owned<Index> beside(const Owned<Index>& a, const Owned<Index>& b)
{
  Owned<Index> c = a;
  c.rows += b.rows;
  for (std::size_t j = 0; j + 1 < b.ptr.size(); ++j)
  {
    for (Index k = b.ptr[j]; k < b.ptr[j + 1]; ++k)
    {
      c.entry(a.rows + b.idx[static_cast<std::size_t>(k)]);
    }
    c.close_column();
  }
  return c;
}

/// A staircase next to two dense-ish blocks that are hopeless from the start:
/// one leaves columns over, its transpose leaves rows over.  Without
/// discarding them, every phase searches one of the two again.
template<class Index>
Owned<Index> hopeless_blocks(Index size, Index stairs)
{
  const auto wide = random_uniform<Index>(size / 2, size, 6, 11);
  return beside(beside(wide, transpose(wide)), staircase<Index>(stairs));
}

}  // namespace patterns
