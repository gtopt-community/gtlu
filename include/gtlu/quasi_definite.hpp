// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      quasi_definite.hpp
 * @brief     Supernodal L D L^T of the Newton systems of interior point
 *            methods, with a partial reduction to the normal equations
 * @date      Thu Dec 24 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Solves K x = b for the symmetric quasi-definite matrix
 *
 *     K = [ -H - Rp    A^T ]   n1 rows, negative definite
 *         [   A      D + Rd ]   the others, positive definite
 *
 * given by its lower triangle, with a regularisation Rp, Rd >= 0 passed
 * apart.  n1 = 0 is a positive definite matrix (normal equations).  It is
 * a second route next to `gtlu::chol`, which is scalar and keeps its
 * results: this one is made for systems whose diagonal spans many orders
 * of magnitude, as in the last iterations of an interior point method.
 *
 * - Reduction.  A column j < n1 with a diagonal block of its own and at
 *   most c entries in A is eliminated on paper before the analysis: it
 *   adds a_j a_j^T / h_j to the D block.  c = 0 factors K itself, a large
 *   c the normal equations A H^-1 A^T + D; a small c avoids the fill of
 *   the dense columns and most of the work of the short ones (the choice
 *   per column: Vanderbei, SIAM J. Optim. 5(1), 1995; Andersen, Gondzio,
 *   Meszaros and Xu, in "Interior Point Methods of Mathematical
 *   Programming", 1996).  `Options::reduction`.
 * - Analysis.  Orders come from `chol::amd_order` and from the callables
 *   of `Options::orderings` (a nested dissection the host has); the one
 *   with the least predicted work is kept.  Elimination tree, supernodes,
 *   merging of small supernodes that adds few zeros (Ashcraft and Grimes,
 *   ACM TOMS 15(4), 1989), panels of at most `max_panel` columns.  No
 *   decision reads a clock.
 * - Factor.  Left-looking by panels (Ng and Peyton, SIAM J. Sci. Comput.
 *   14(5), 1993): a panel gathers the updates of its descendants in a
 *   fixed order, so the factors are THE SAME BITS for any number of
 *   threads.  1x1 and 2x2 pivots inside the diagonal block of the panel
 *   (Bunch and Kaufman, Math. Comp. 31, 1977; Schenk and Gaertner, ETNA
 *   23, 2006), the diagonal that lost least to cancellation first.  The
 *   regularisation is added to the pivot itself, not to the sum before
 *   it.  A pivot below the roundoff of the terms it was summed from is
 *   replaced by one of that size and counted; the test is local, it never
 *   looks at max|K|.  Above that a pivot is kept, whatever its sign.
 * - Solve.  By panels, the independent subtrees in parallel; the same
 *   bits for any number of threads.
 *
 * The replaced pivots make the factors those of a nearby matrix: correct
 * the solution with the residual of K, by refinement or `gtlu::fgmres`.
 *
 * Vectors: the kernels exist for the baseline of the target and, on x86
 * with GCC or Clang, for AVX2 and AVX-512, chosen when the program runs
 * (`Options::simd`).  Results differ in the last bits between two of them.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <gtlu/executor.hpp>
#include <gtlu/index_type.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu::qd
{

/// An order (new -> old) of the symmetric pattern `full` (both triangles,
/// no diagonal needed); empty: no answer.
using OrderingFn = std::function<std::vector<Index>(const Pattern& full)>;

/// The instruction set of the kernels.
enum class Simd : std::uint8_t
{
  /// avx2 where the host has it, else portable; `NumericDD` takes avx512
  automatic,
  portable,
  avx2,  ///< `unavailable` where it cannot run, as avx512
  avx512,
};

/// Checked by `analyze` (`Status::invalid`).
struct Options
{
  /// The columns of the first block with at most this many entries in A
  /// are eliminated first.  Fewer: slower, and less is lost when H spans
  /// many orders of magnitude.  0: none.
  Index reduction {4};
  /// More orders to compare with minimum degree.
  std::vector<OrderingFn> orderings {};
  /// Try `chol::amd_order` (always, when `orderings` is empty).
  bool amd {true};
  /// Skip the orders: the permutation (new -> old) of the REDUCED system,
  /// numbered as `reduced_pattern` does.
  std::vector<Index> permutation {};
  /// 1x1 and 2x2 pivots inside a panel; false: static 1x1 pivots.  Not
  /// used when no row of the first block is left.
  bool pivoting {true};
  /// A 1x1 pivot is taken when |a_kk| >= pivot_threshold · max|a_ik|, i
  /// in the diagonal block.  In (0, 1).
  double pivot_threshold {0.64};
  /// Widest panel, in [1, 256].
  Index max_panel {128};
  /// Scales the zeros accepted when supernodes are merged; 0: none.  Wide
  /// panels also give the 2x2 pivots more rows to choose from.
  double merge {2.0};
  Simd simd {Simd::automatic};
  /// Threads of `factor` and `solve`; small systems use one.
  int max_threads {1};
};

/// The reduced system of `reduction` c, before any order.
struct ReducedPattern
{
  Pattern full {};  ///< both triangles, with the diagonal
  /// row of K of each row: the kept ones of the first block, then the
  /// rows of the second
  std::vector<Index> origin {};
};
[[nodiscard]] Expected<ReducedPattern> reduced_pattern(const Pattern& lower,
                                                       Index n1,
                                                       Index reduction);

/// The immutable analysis, shared by any number of `Numeric`.
class Symbolic
{
public:
  struct Data;
  explicit Symbolic(std::unique_ptr<const Data> data) noexcept;
  ~Symbolic();
  Symbolic(const Symbolic&) = delete;
  Symbolic& operator=(const Symbolic&) = delete;
  Symbolic(Symbolic&&) = delete;
  Symbolic& operator=(Symbolic&&) = delete;

  [[nodiscard]] Index n() const noexcept;
  [[nodiscard]] Index n1() const noexcept;
  [[nodiscard]] Index reduction() const noexcept;  ///< the c in use
  [[nodiscard]] Index eliminated() const noexcept;
  [[nodiscard]] Index reduced_n() const noexcept;
  /// Row of K of each row of the reduced system, in the factor's order.
  [[nodiscard]] std::span<const Index> origin() const noexcept;
  /// Entries of L of the reduced system, without and with the zeros
  /// stored by the merged supernodes; the diagonal included.
  [[nodiscard]] std::size_t nnz_l() const noexcept;
  [[nodiscard]] std::size_t stored_l() const noexcept;
  /// Sum over the columns of L of c (c + 1), c the entries below the
  /// diagonal.
  [[nodiscard]] double flops() const noexcept;
  [[nodiscard]] Index panels() const noexcept;
  /// Name of the kernels: "portable", "avx2", "avx512".
  [[nodiscard]] std::string_view kernels() const noexcept;
  [[nodiscard]] std::size_t bytes() const noexcept;
  [[nodiscard]] const Data& data() const noexcept { return *m_data_; }

private:
  std::unique_ptr<const Data> m_data_;
};
using SymbolicPtr = std::shared_ptr<const Symbolic>;

/// `lower`: the lower triangle of K by columns, every diagonal entry
/// stored; `n1` the size of the first (negative) block.
[[nodiscard]] Expected<SymbolicPtr> analyze(const Pattern& lower,
                                            Index n1,
                                            const Options& opts = {});

/// The last factor.
struct Stats
{
  Index positive {0};  ///< pivots, the eliminated columns included
  Index negative {0};
  Index two_by_two {0};
  Index replaced {0};  ///< pivots replaced by a signed one
  double max_shift {0.0};  ///< the largest |new pivot - pivot|
  double seconds {0.0};  ///< of `factor`, the reduction included
};

/// The values of one factor and the workspaces, sized by the constructor;
/// one thread at a time calls it.
class Numeric
{
public:
  explicit Numeric(SymbolicPtr symbolic);
  ~Numeric();
  Numeric(const Numeric&) = delete;
  Numeric& operator=(const Numeric&) = delete;
  Numeric(Numeric&&) noexcept;
  Numeric& operator=(Numeric&&) noexcept;

  /// Where the parallel work runs (default: `shared_thread_pool()`).
  void set_executor(std::shared_ptr<Executor> executor);

  /// Factor K + diag(-reg, +reg): `values` in the order of the pattern,
  /// `reg` >= 0 per row or empty.  `invalid` for wrong sizes,
  /// `invalid_value` when a value or a pivot is not finite; the factor is
  /// then not usable.
  [[nodiscard]] Expected<void> factor(std::span<const double> values,
                                      std::span<const double> reg);
  /// b := K^-1 b with the factors, no refinement.  `invalid` without a
  /// factor or for a wrong size.
  [[nodiscard]] Expected<void> solve(std::span<double> b);

  [[nodiscard]] bool factored() const noexcept;
  [[nodiscard]] const Stats& stats() const noexcept;
  /// Per row of K, what was added to its pivot on top of `reg` (0 where
  /// it was accepted).
  [[nodiscard]] std::span<const double> pivot_shift() const noexcept;
  /// Per row of K, its pivot as factored, `reg` and the shift included;
  /// infinity for the two rows of a 2x2 block.
  [[nodiscard]] std::span<const double> pivots() const noexcept;
  [[nodiscard]] std::size_t bytes() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl_;
};

/// `Numeric` in double-double arithmetic, about 32 digits: the reduction,
/// the factor, its storage and the solve.  For the systems whose factors
/// grow so much that refinement with those of `Numeric` stalls.  It takes
/// several times the time of `Numeric` and twice its memory, on the same
/// analysis.  1x1 pivots only, no interchange; a pivot of the wrong sign
/// is kept (`Stats` counts signs as found), one below the roundoff of its
/// sum is replaced.  The same bits for any number of threads.
class NumericDD
{
public:
  explicit NumericDD(SymbolicPtr symbolic);
  ~NumericDD();
  NumericDD(const NumericDD&) = delete;
  NumericDD& operator=(const NumericDD&) = delete;
  NumericDD(NumericDD&&) noexcept;
  NumericDD& operator=(NumericDD&&) noexcept;

  /// As the members of `Numeric`.  `solve` runs on the calling thread.
  void set_executor(std::shared_ptr<Executor> executor);
  [[nodiscard]] Expected<void> factor(std::span<const double> values,
                                      std::span<const double> reg);
  [[nodiscard]] Expected<void> solve(std::span<double> b);
  [[nodiscard]] bool factored() const noexcept;
  [[nodiscard]] const Stats& stats() const noexcept;
  [[nodiscard]] std::span<const double> pivot_shift() const noexcept;
  [[nodiscard]] std::span<const double> pivots() const noexcept;
  [[nodiscard]] std::size_t bytes() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl_;
};

}  // namespace gtlu::qd
