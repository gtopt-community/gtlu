// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      bench_matching.cpp
 * @brief     Timing of maximum_matching (validation included, workspace
 *            reused): median and minimum of up to 7 repetitions, fewer when
 *            they take more than 10 s in all.
 */
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include <gtlu/matching/matching.hpp>

#include "../../test/matching/patterns.hpp"

namespace
{

template<class Index>
void measure(const std::string& name, const patterns::Owned<Index>& a)
{
  gtlu::matching::Workspace<Index> ws;
  ws.reserve(a.rows, a.cols, a.ptr.back());
  std::vector<Index> rows(static_cast<std::size_t>(a.cols));
  std::vector<Index> cols(static_cast<std::size_t>(a.rows));
  std::vector<double> ms;
  long long rank = 0;
  double total = 0;
  while (ms.size() < 7 && total < 10'000)
  {
    const auto t0 = std::chrono::steady_clock::now();
    const auto r =
        gtlu::matching::maximum_matching<Index>(a.view(), rows, cols, ws);
    const auto t1 = std::chrono::steady_clock::now();
    ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    total += ms.back();
    rank = static_cast<long long>(r.cardinality);
  }
  std::ranges::sort(ms);
  std::printf(
      "%-22s int%zu  n=%8lld  nnz=%9zu  rank=%8lld"
      "  median %9.2f ms  min %9.2f ms\n",
      name.c_str(), 8 * sizeof(Index), static_cast<long long>(a.cols),
      a.idx.size(), rank, ms[ms.size() / 2], ms.front());
}

template<class Index>
void suite(long long only)
{
  for (const Index n : {Index {10'000}, Index {100'000}, Index {1'000'000}})
  {
    if (only != 0 && only != static_cast<long long>(n))
    {
      continue;
    }
    for (const int degree : {2, 3, 5, 10})
    {
      measure("random, degree " + std::to_string(degree),
              patterns::random_uniform<Index>(n, n, degree, 42));
    }
    auto diagonal = patterns::random_uniform<Index>(n, n, 5, 42);
    for (Index c = 0; c < n; ++c)
    {
      diagonal.idx[static_cast<std::size_t>(5 * c + 4)] = c;
    }
    measure("full diagonal", diagonal);
    measure("chain", patterns::chain<Index>(n));
    measure("chain, singular", patterns::chain<Index>(n, false));
    measure("staircase (hard)", patterns::staircase<Index>(n));
    measure("hopeless blocks", patterns::hopeless_blocks<Index>(n / 2, n / 10));
  }
}

}  // namespace

/// Optional argument: run a single size (10000, 100000 or 1000000).
int main(int argc, char** argv)
{
  const long long only = argc > 1 ? std::atoll(argv[1]) : 0;
  suite<std::int32_t>(only);
  suite<std::int64_t>(only);
}
