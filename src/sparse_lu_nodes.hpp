// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_nodes.hpp
 * @brief     The fixed-pivot factor and the solves on a flat schedule of
 *            one- and two-row nodes (internal header)
 * @date      Wed Dec 23 2026
 * @author    marcelo
 * @copyright Copyright (c) 2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Not installed.  The static-order up-looking LU, for the caller that
 * factors one pattern many times and solves a few times per factor (a
 * Newton or an implicit integrator).  The arithmetic is that of the row
 * kernels (sparse_lu_rows.hpp, `solve_rows`), operation for operation;
 * what changes is the order in which independent rows are visited, how
 * the values are stored, and how much index work an entry costs:
 *
 * - **Nodes.**  Two consecutive rows i, i + 1 with L(i+1) = L(i) + {i}
 *   and U(i) = {i+1} + U(i+1) are one node (a fundamental supernode cut
 *   at two rows: Liu, Ng and Peyton, "On finding supernodes for sparse
 *   matrix computations", SIAM J. Matrix Anal. Appl. 14, 1993).  Network
 *   equations in rectangular or polar form have them by construction,
 *   the two equations of a bus.  Their entries are stored interleaved
 *   and computed two at a time; the column indices are read once.
 *   Longer supernodes are several nodes of two rows.
 * - **Schedule.**  Nodes of one level of the elimination DAG are
 *   independent; within a level they are sorted by shape, so the inner
 *   loops run over long stretches of equal lengths and their branches
 *   predict.  (Level scheduling of triangular solves: Anderson and Saad,
 *   Int. J. High Speed Computing 1, 1989.)  Levels are taken inside
 *   windows of consecutive rows, so a large factor keeps its locality.
 * - **Positions.**  Every update writes to a precomputed position of a
 *   dense buffer of the row's length: no scatter over n entries, no
 *   search.
 *
 * The pivots are judged row by row by the tests of `factor_row`, with an
 * upper bound of the cancellation magnitude in place of its exact value.
 * A factor that does not pass every one of them is `declined`: the
 * caller runs the row kernel, whose verdict (status, failing row,
 * perturbation) stands.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

namespace gtlu::detail
{

/// One node: rows [row, row + size).
struct LuNode
{
  Index row {0};
  std::uint32_t l_off {0};  ///< first value in `NodeFactors::l`
  std::uint32_t u_off {0};  ///< first value in `NodeFactors::u`
  Index l_at {0};  ///< first column in `NodePlan::l_col`
  Index u_at {0};  ///< first column in `NodePlan::u_col`
  std::uint16_t left {0};  ///< L columns shared by the rows
  std::uint16_t right {0};  ///< U columns shared by the rows
  std::uint16_t items {0};  ///< sources of the elimination
  std::uint16_t size {1};  ///< 1 or 2
};

/// What one source of the elimination of a node is.
enum class SourceKind : std::uint8_t
{
  single,  ///< a one-row node
  second,  ///< the second row of a two-row node alone
  pair,  ///< both rows of a two-row node
};

struct LuSource
{
  std::uint32_t u_off {0};
  std::uint16_t right {0};
  SourceKind kind {SourceKind::single};
};

/// `count` consecutive nodes of one size and length.
struct NodeRun
{
  Index count {0};
  std::uint16_t len {0};
  std::uint16_t size {1};
};

/// The schedule of one row structure: read-only after `build`, shared by
/// every numeric object of the same `Symbolic`.
struct NodePlan
{
  Index n {0};
  /// factor and forward order; `natural` lists the same nodes by row
  IndexVector<LuNode> nodes {};
  IndexVector<Index> natural {};
  /// A(row of the node): `a_len` entries per row of each node, their CSC
  /// slots, columns and positions in the work buffer
  IndexVector<std::uint16_t> a_len {};
  IndexVector<Index> a_pos {}, a_col {};
  IndexVector<std::uint16_t> a_tgt {};
  IndexVector<LuSource> sources {};
  IndexVector<std::uint16_t> tgt {};
  /// solves: columns by node in the order of the sweep, and its runs
  IndexVector<Index> l_row {}, l_col {}, u_row {}, u_col {};
  IndexVector<NodeRun> l_runs {}, u_runs {};
  std::uint32_t l_size {0};
  std::uint32_t u_size {0};
  std::uint32_t work {0};  ///< doubles of one work buffer
};

/// The rows of L or U that hold entries of the column(s) of one node: one
/// source node of one row (`row` < 0: -1 - row) or of two rows.
struct TransposeItem
{
  /// values of the first and the second column in `NodeFactors::l` / `u`
  /// (the stored zeros at their end: not in the pattern)
  std::array<std::uint32_t, 2> at {};
  Index row {0};
};

struct TransposeTarget
{
  Index row {0};
  std::uint32_t diag {0};  ///< d (U) or l10 (L) of the node
};

struct TransposeRun
{
  Index count {0};
  std::uint16_t len {0};
  std::uint8_t size {1};
  std::uint8_t mix {0};  ///< sources of one row, of two, or both
};

struct TransposeSweep
{
  IndexVector<TransposeTarget> targets {};
  IndexVector<TransposeItem> items {};
  IndexVector<TransposeRun> runs {};
};

/// The schedule of the transposed solves of a `NodePlan`: L and U by
/// columns, on the values the factor stores by rows.
struct TransposePlan
{
  TransposeSweep upper {}, lower {};
};

/// The values of one factor in the layout of a plan, 16-byte aligned:
/// - one row:  L: l_1..l_c;  U: d, max|u|, u_1..u_m;
/// - two rows: L: (l, l')_1..(l, l')_c, l10;  U: d0, d1, u01, 0,
///   max|u0|, max|u1|, (u, u')_1..(u, u')_m;
/// padded to an even count.  max|u0| includes u01.  Two zeros end `l` and
/// `u` (`TransposeItem`).
struct NodeFactors
{
  IndexVector<double> l {}, u {}, w {};
};

/// What a factor leaves for `NumericStats` (as `GrowthTrack`).
struct NodeGrowth
{
  double a_max {0.0};
  double u_max {0.0};
  Index u_arg {0};
  double row_max {-1.0};
  Index row_arg {-1};
};

/// Moves the entry i + 1 of the first row of every two-row node to the
/// end of its row of U.  The row sweeps subtract in stored order, so
/// every solve on `s` then does the operations of the node sweeps.
void order_node_rows(BuiltinRows& s);

/// The plan of `s` (before or after `order_node_rows`).  False: too few
/// rows pair up, the row lengths or the fill do not fit its 16- and
/// 32-bit fields, or the lists of a dense factor would outgrow it.
/// Throws std::bad_alloc.
[[nodiscard]] bool build_node_plan(const BuiltinRows& s, Index n, NodePlan& p);

/// Sizes `f` for `p`.  Throws std::bad_alloc.
void create_node_factors(const NodePlan& p, NodeFactors& f);

/// The factor of `values` in `PivotMode::relative`; false: declined.
/// `rs` / `cs` scale the rows and columns when `rs` is not null.
[[nodiscard]] bool node_factor(const NodePlan& p,
                               NodeFactors& f,
                               const double* values,
                               const double* rs,
                               const double* cs,
                               double tol,
                               NodeGrowth& growth) noexcept;

/// L (D + U) x = b and its transpose, in place.
void node_solve(const NodePlan& p, const NodeFactors& f, double* b) noexcept;
void node_solve_transpose(const NodePlan& p,
                          const NodeFactors& f,
                          double* b) noexcept;
/// `node_solve` on `width` (2, 4, 8, 16 or 32) right-hand sides at once:
/// `w` is n x width by rows.
void node_solve_block(const NodePlan& p,
                      const NodeFactors& f,
                      double* w,
                      Index width) noexcept;
/// Its backward sweep alone, (D + U) x = w; `width` may be 1.
void node_backward_block(const NodePlan& p,
                         const NodeFactors& f,
                         double* w,
                         Index width) noexcept;

/// The schedule of the transposed solves; false: not representable.
/// Throws std::bad_alloc.
[[nodiscard]] bool build_transpose_plan(const NodePlan& p, TransposePlan& t);
/// `node_solve_transpose`, the same bits (up to the sign of a zero), on
/// its schedule; and on `width` (2, 4, 8, 16 or 32) right-hand sides.
void node_solve_transpose(const TransposePlan& t,
                          const NodeFactors& f,
                          double* b) noexcept;
void node_solve_transpose_block(const TransposePlan& t,
                                const NodeFactors& f,
                                double* w,
                                Index width) noexcept;
[[nodiscard]] std::size_t transpose_plan_bytes(const TransposePlan& t) noexcept;

/// The factors by rows, in the layout of `s`.
void copy_node_rows(const NodePlan& p,
                    const NodeFactors& f,
                    const BuiltinRows& s,
                    double* l,
                    double* u,
                    double* d) noexcept;

/// The smallest and the largest |pivot|.
void node_pivot_range(const NodePlan& p,
                      const NodeFactors& f,
                      double& lo,
                      double& hi) noexcept;

[[nodiscard]] std::size_t node_plan_bytes(const NodePlan& p) noexcept;
[[nodiscard]] std::size_t node_factor_bytes(const NodeFactors& f) noexcept;

}  // namespace gtlu::detail
