// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      sparse_lu_builtin.hpp
 * @brief     The builtin backend's symbolic object (internal header)
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Not installed.  The symbolic analysis depends on the pattern and the
 * options only, never on the values or their scalar type: the real
 * factors (`Numeric`, sparse_lu.cpp) and the complex ones
 * (`ComplexNumeric`, sparse_lu_complex.cpp) read the same object behind
 * one `Symbolic`.
 */

#pragma once

#include <atomic>
#include <memory>
#include <mutex>

#include <gtlu/sparse_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

#include "sparse_lu_nodes.hpp"

namespace gtlu::detail
{

struct BlockSymbolic;  // sparse_lu_block.hpp

/// Transposed columns on one symbolic object before their schedule pays.
inline constexpr Index k_transpose_columns = 16;

struct BuiltinSymbolic : BuiltinRows
{
  Index n {0};
  /// Options::pivoting / scaling.  `threshold`: the BuiltinRows above
  /// stay empty (the structure depends on the pivots: it lives in the
  /// numeric object), `order` is the column pre-order.  `pattern` is a
  /// copy of the CSC pattern, kept when the threshold factor or the
  /// equilibration needs it (the factor entry points get only values).
  Pivoting pivoting {Pivoting::static_order};
  Scaling scaling {Scaling::none};
  /// The fallback's `order` on an analysed static structure is computed
  /// by the first factor that needs it (`threshold_order`): most
  /// matrices never do, and it costs as much as the rest of `analyze`.
  mutable ColumnOrder order {};
  Ordering ordering {Ordering::btf_amd};
  mutable std::mutex order_mutex {};
  mutable std::atomic<bool> order_ready {false};
  Pattern pattern {};
  /// Options::threshold_fallback (static order): `order` is computed too;
  /// `static_ok` false when the static structure failed (a structurally
  /// zero diagonal): every factor is then a threshold one
  bool fallback {false};
  bool static_ok {true};
  /// `analyze` proved the structural rank full on its way (a complete
  /// matching, or a zero-free diagonal of A); false: not known
  bool full_rank {false};
  /// Options::block_pivot_starts (empty: none declared): 1 at each k of
  /// a declared pair (k, k+1); u01[k] = 1 when U(k, :) starts with k+1
  /// (the block's B01 slot), l10[k] = 1 when L(k+1, :) ends with k (B10)
  IndexVector<char> block_start {}, u01 {}, l10 {};
  /// Options::block_size / block_partition: the block path's analysis
  /// (sparse_lu_block.cpp); `order` and `pattern` are its scalar
  /// threshold fallback.  nullptr: the scalar paths only.
  std::shared_ptr<const BlockSymbolic> block {};
  /// The node schedule of the static rows (sparse_lu_nodes.hpp; without
  /// declared block pairs); `has_nodes` false: the row kernels only.
  /// The entry i + 1 of the first row of a node is then the last one of
  /// its row of U: `u_col` is not sorted there.
  NodePlan nodes {};
  bool has_nodes {false};
  /// The schedule of the transposed solves on `nodes`, built when
  /// `k_transpose_columns` of them have been asked for (`transpose_plan`):
  /// it costs what it saves in some twenty.
  mutable TransposePlan transposed {};
  mutable std::mutex transposed_mutex {};
  mutable std::atomic<bool> transposed_ready {false};
  mutable std::atomic<Index> transposed_wait {k_transpose_columns};
};

/// Makes `s.order` available; any number of threads may call it.  A
/// failure leaves it as it was: the next call tries again.
[[nodiscard]] Status threshold_order(const BuiltinSymbolic& s,
                                     Index& index) noexcept;

/// The schedule of the transposed solves for a caller about to solve
/// `columns` of them; nullptr: none (yet), and the row sweeps give the
/// same bits.  Any number of threads may call it.
[[nodiscard]] const TransposePlan* transpose_plan(const BuiltinSymbolic& s,
                                                  Index columns) noexcept;

/// The builtin symbolic object of `sym`, nullptr for another backend.
[[nodiscard]] inline const BuiltinSymbolic* builtin_symbolic(
    const Symbolic& sym) noexcept
{
  return sym.ops() == builtin_ops() && sym.handle() != nullptr
      ? static_cast<const BuiltinSymbolic*>(sym.handle())
      : nullptr;
}

}  // namespace gtlu::detail
