// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      matching.hpp
 * @brief     Maximum bipartite matching and structural rank of a sparse
 *            pattern in compressed-column form.
 *
 * Hopcroft-Karp algorithm with a greedy start; see docs/matching.md.
 */
#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace gtlu::matching
{

/// Index types the module is compiled for.
template<class T>
concept PatternIndex =
    std::same_as<T, std::int32_t> || std::same_as<T, std::int64_t>;

/// Value stored for a row or a column that has no partner.
inline constexpr int unmatched = -1;

enum class Status : std::uint8_t
{
  ok,
  negative_dimension,  ///< rows < 0 or cols < 0
  col_ptr_size,        ///< col_ptr does not have cols + 1 entries
  col_ptr_start,       ///< col_ptr[0] != 0
  col_ptr_decreasing,  ///< col_ptr[j + 1] < col_ptr[j] for some j
  row_idx_size,        ///< row_idx has fewer than col_ptr[cols] entries
  row_out_of_range,    ///< an entry of row_idx is < 0 or >= rows
  output_size,         ///< an output span does not have the exact size
};

/// Static, human-readable text of a status.
[[nodiscard]] std::string_view describe(Status status) noexcept;

/**
 * Non-owning view of a rows x cols sparsity pattern.
 *
 * Column j holds the rows row_idx[col_ptr[j] .. col_ptr[j + 1]), in any
 * order, repetitions allowed.  With cols == 0, col_ptr may also be empty.
 * Entries of row_idx past col_ptr[cols] are ignored.
 */
template<PatternIndex Index>
struct Pattern
{
  Index rows {0};
  Index cols {0};
  std::span<const Index> col_ptr {};
  std::span<const Index> row_idx {};
};

/// Status and number of matched pairs (0 unless status is ok).
template<PatternIndex Index>
struct Summary
{
  Status status {Status::ok};
  Index cardinality {0};

  [[nodiscard]] constexpr bool ok() const noexcept
  {
    return status == Status::ok;
  }
};

/// Matching with owned storage.  The arrays are empty unless status is ok.
template<PatternIndex Index>
struct Matching
{
  Status status {Status::ok};
  Index cardinality {0};
  std::vector<Index> row_of_col;  ///< size cols, `unmatched` if none
  std::vector<Index> col_of_row;  ///< size rows, `unmatched` if none

  [[nodiscard]] constexpr bool ok() const noexcept
  {
    return status == Status::ok;
  }
};

/**
 * Scratch memory, reusable across calls and problem sizes.
 *
 * Buffers only grow: a call allocates only if it needs more than every
 * earlier call.  The contents never influence a result.  One workspace must
 * not be used by two threads at the same time.
 */
template<PatternIndex Index>
struct Workspace
{
  /// State of the searches that start from one side of the graph.
  struct SideBuffers
  {
    std::vector<Index> layer;    ///< per vertex: distance from a free one
    std::vector<Index> cursor;   ///< per vertex: next entry to try
    std::vector<Index> order;    ///< vertices in breadth-first order
    std::vector<Index> pending;  ///< vertices still unmatched
  };

  SideBuffers cols;
  SideBuffers rows;
  std::vector<Index> path;        ///< the path being grown
  std::vector<Index> row_ptr;     ///< row-wise copy of the pattern
  std::vector<Index> col_idx;     ///< row-wise copy of the pattern
  std::vector<Index> row_of_col;  ///< used by structural_rank only
  std::vector<Index> col_of_row;  ///< used by structural_rank only

  /// Allocate now for any pattern within these sizes (negative means 0).
  /// `max_entries` counts repetitions, i.e. it bounds col_ptr[cols].
  void reserve(Index max_rows, Index max_cols, Index max_entries);
};

/// Check a pattern in O(cols + entries); never reads out of bounds.
template<PatternIndex Index>
[[nodiscard]] Status validate(const Pattern<Index>& pattern) noexcept;

/**
 * Maximum matching written to caller-provided arrays: row_of_col (size
 * cols) and col_of_row (size rows).  On error they are left untouched.
 * The outputs must not overlap the pattern or each other.
 *
 * If min(rows, cols) diagonal entries are all present, the result is the
 * identity.  Throws only std::bad_alloc / std::length_error, from growing
 * the workspace.
 */
template<PatternIndex Index>
[[nodiscard]] Summary<Index> maximum_matching(const Pattern<Index>& pattern,
                                              std::span<Index> row_of_col,
                                              std::span<Index> col_of_row,
                                              Workspace<Index>& workspace);

/// Maximum matching, owned result, caller's workspace.
template<PatternIndex Index>
[[nodiscard]] Matching<Index> maximum_matching(const Pattern<Index>& pattern,
                                               Workspace<Index>& workspace);

/// Maximum matching, owned result, temporary workspace.
template<PatternIndex Index>
[[nodiscard]] Matching<Index> maximum_matching(const Pattern<Index>& pattern);

/// Structural rank: the cardinality of a maximum matching.
template<PatternIndex Index>
[[nodiscard]] Summary<Index> structural_rank(const Pattern<Index>& pattern,
                                             Workspace<Index>& workspace);

/// Structural rank with a temporary workspace.
template<PatternIndex Index>
[[nodiscard]] Summary<Index> structural_rank(const Pattern<Index>& pattern);

}  // namespace gtlu::matching
