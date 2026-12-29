// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      quasi_definite_internal.hpp
 * @brief     Internal: the analysis data shared by the two sources of
 *            the quasi-definite L D L^T
 * @date      Thu Dec 24 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtlu/quasi_definite.hpp>

#include "qd_kernels.hpp"

namespace gtlu::qd
{

/// Rows [first, last) of panel `source` that are columns of the panel the
/// update goes to.
struct Update
{
  Index source;
  Index first;
  Index last;
};

struct Panel
{
  Index first;  ///< first column
  Index width;
  Index below;  ///< rows below the diagonal block
  Index bundle;  ///< the bundle it belongs to, -1: the top
  std::int64_t rows;  ///< start in Data::rows
  std::int64_t values;  ///< start in Numeric's L
  std::int64_t ld;
};

/// Wide panels of the top are solved by blocks of rows, each a task; the
/// blocks depend on the panel only, so the bits do not depend on threads.
inline constexpr Index solve_block = 256;

[[nodiscard]] constexpr Index solve_blocks(const Panel& s) noexcept
{
  constexpr std::int64_t small = 16'384;
  if (s.bundle >= 0 || std::int64_t {s.below} * s.width <= small) {
    return 1;
  }
  return (s.below + solve_block - 1) / solve_block;
}

struct Symbolic::Data
{
  Index n {0};
  Index n1 {0};
  Index reduction {0};
  Index m {0};  ///< order of the reduced system
  Index kept {0};  ///< rows of the first block in it
  Options opts {};
  const detail::qd::Kernels* kernels {nullptr};

  // K: the pattern as given
  std::vector<Index> col_ptr {}, row_idx {};
  // the reduced matrix, lower triangle by columns, in factor order
  std::vector<std::int64_t> kp {};
  std::vector<Index> ki {};
  std::vector<Index> position {};  ///< row of K -> factor row, -1 elim.
  std::vector<Index> origin {};  ///< factor row -> row of K
  /// per entry of it, the slot of K it copies, -1: none
  std::vector<Index> source {};
  /// and its products -a_p a_q / h: entries of `elim_rows` [pp[s], pp[s+1])
  std::vector<std::int64_t> pp {};
  std::vector<Index> left {}, right {};

  /// the eliminated columns, by the first factor row they touch, their
  /// entries packed: factor row and slot of K
  std::vector<Index> elim {};
  std::vector<std::int64_t> elim_ptr {};
  std::vector<Index> elim_rows {}, elim_slot {};
  /// the same entries by factor row: position in `elim_rows`, row of K of
  /// the column
  std::vector<std::int64_t> by_row_ptr {};
  std::vector<Index> by_row {}, by_row_col {};

  std::vector<Panel> panels {};
  std::vector<Index> rows {};  ///< rows below, per panel, ascending
  /// the same rows as positions of the solve vector: r, or m + e for the
  /// entry e of the bundle's own accumulator
  std::vector<Index> solve_rows {};
  std::vector<std::int64_t> update_ptr {};
  std::vector<Update> updates {};
  std::int64_t l_size {0};  ///< doubles of L

  /// independent sets of whole subtrees, and what is above them
  std::vector<std::vector<Index>> bundles {};
  std::vector<Index> top {};
  std::vector<std::int64_t> ext_ptr {};  ///< accumulator of each bundle
  std::vector<Index> ext_rows {};  ///< the row each entry stands for

  std::size_t nnz_l {0};
  std::size_t stored_l {0};
  double flops {0.0};
  Index max_below {0};
  Index max_blocks {1};  ///< blocks of rows of a panel of the top
};

// Shared by the two numeric factors.

[[nodiscard]] inline std::size_t at(std::int64_t i) noexcept
{
  return static_cast<std::size_t>(i);
}

[[nodiscard]] inline std::unexpected<Error> qd_error(Status s,
                                                     const std::string& what)
{
  Error e;
  e.status = s;
  e.message = "quasi-definite LDL^T: " + what;
  return std::unexpected(std::move(e));
}

struct AlignedDelete
{
  void operator()(double* p) const noexcept
  {
    ::operator delete[](p, std::align_val_t {64});
  }
};
// NOLINTNEXTLINE(modernize-avoid-c-arrays)
using AlignedDoubles = std::unique_ptr<double[], AlignedDelete>;

/// Not initialised: the pages are touched first by the thread that uses
/// them.
[[nodiscard]] inline AlignedDoubles aligned_doubles(std::int64_t n)
{
  return AlignedDoubles(static_cast<double*>(
      ::operator new[](at(std::max<std::int64_t>(n, 1)) * sizeof(double),
                       std::align_val_t {64})));
}

inline void relax(int spin)
{
  if (spin > 200) {
    std::this_thread::yield();
  }
}

inline void wait_for(const std::atomic<std::uint8_t>& flag)
{
  for (int spin = 0; flag.load(std::memory_order_acquire) == 0; ++spin) {
    relax(spin);
  }
}

/// Tasks for a piece of work; fetches the shared pool when it is needed.
[[nodiscard]] inline int task_count(const Symbolic::Data& a,
                                    std::shared_ptr<Executor>& executor,
                                    bool large)
{
  const int most = a.opts.max_threads;
  if (most <= 1 || !large) {
    return 1;
  }
  if (!executor) {
    executor = shared_thread_pool();
  }
  return std::min(most, executor->concurrency());
}

/// fn(task) for every task in [0, count), on the executor when count > 1
template<class F>
void run_tasks(Executor* executor, int count, F& fn)
{
  if (count <= 1) {
    fn(0);
    return;
  }
  executor->bulk(
      count,
      [](void* ctx, int task) noexcept { (*static_cast<F*>(ctx))(task); },
      &fn);
}

/// Blocks of one panel handed out to a team: `split` opens a panel and
/// returns when all its blocks are done, the others are in `help` until
/// `close`.  A block taken belongs to the open panel: the next one is not
/// opened before every block of this one is finished.
class BlockTeam
{
public:
  template<class F>
  void split(Index blocks, F& block)
  {
    m_finished_.store(0, std::memory_order_relaxed);
    m_left_.store(blocks, std::memory_order_release);
    while (take(block)) {}
    for (int spin = 0; m_finished_.load(std::memory_order_acquire) != blocks;
         ++spin)
    {
      relax(spin);
    }
  }
  void close() noexcept { m_left_.store(-1, std::memory_order_release); }
  template<class F>
  void help(F& block)
  {
    for (int spin = 0; m_left_.load(std::memory_order_relaxed) >= 0; ++spin) {
      if (take(block)) {
        spin = 0;
      } else {
        relax(spin);
      }
    }
  }

private:
  template<class F>
  bool take(F& block)
  {
    Index left = m_left_.load(std::memory_order_acquire);
    while (left > 0) {
      if (m_left_.compare_exchange_weak(left,
                                        left - 1,
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire))
      {
        block(left - 1);
        m_finished_.fetch_add(1, std::memory_order_release);
        return true;
      }
    }
    return false;
  }
  std::atomic<Index> m_left_ {0};
  std::atomic<Index> m_finished_ {0};
};

/// Systems with less work than this run on the calling thread.
inline constexpr double parallel_flops = 2.0e6;
/// A solve with fewer stored entries too.
inline constexpr std::size_t parallel_solve_nnz = 200'000;

/// factor_one(panel, task, wait) for every panel: the bundles, then the
/// top in order.  With `wait` it must wait for `done` of each descendant,
/// and it always sets its own.
template<class F>
void factor_panels(const Symbolic::Data& a,
                   std::shared_ptr<Executor>& executor,
                   std::vector<std::atomic<std::uint8_t>>& done,
                   F factor_one)
{
  const int tasks = task_count(a, executor, a.flops > parallel_flops);
  for (auto& v : done) {
    v.store(0, std::memory_order_relaxed);
  }
  std::atomic<std::size_t> next {0};
  const std::size_t nb = a.bundles.size();
  const std::size_t total = nb + a.top.size();
  auto body = [&](int task)
  {
    for (std::size_t q = next++; q < total; q = next++) {
      if (q < nb) {
        for (const Index s : a.bundles[q]) {
          factor_one(s, task, /*wait=*/false);
        }
      } else {
        factor_one(a.top[q - nb], task, tasks > 1);
      }
    }
  };
  run_tasks(executor.get(), tasks, body);
}

}  // namespace gtlu::qd
