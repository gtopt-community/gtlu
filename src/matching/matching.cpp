// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      matching.cpp
 * @brief     Hopcroft-Karp maximum bipartite matching; see docs/matching.md.
 */
#include <algorithm>
#include <limits>
#include <utility>

#include <gtlu/matching/matching.hpp>

namespace gtlu::matching
{

namespace
{

template<PatternIndex Index>
constexpr Index none = static_cast<Index>(unmatched);

template<PatternIndex Index>
constexpr std::size_t pos(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

template<PatternIndex Index>
void grow(std::vector<Index>& buffer, std::size_t size)
{
  if (buffer.size() < size)
  {
    buffer.resize(size);
  }
}

/// Size the scratch arrays of one search side.
template<PatternIndex Index>
void grow_side(typename Workspace<Index>::SideBuffers& side, std::size_t size)
{
  grow(side.layer, size);
  grow(side.cursor, size);
  grow(side.order, size);
  grow(side.pending, size);
}

/**
 * The bipartite graph as seen by a search that starts from one of its two
 * sides.  "Own" vertices are on that side, "far" vertices on the other.
 *
 * Only own vertices carry search state.  A matched far vertex leads to
 * exactly one own vertex, its partner, so an alternating path is a sequence
 * of own vertices, and the far vertex between two of them is the entry
 * under the first one's cursor.
 */
template<PatternIndex Index>
struct Side
{
  std::span<const Index> ptr;    ///< own vertex -> range of entries
  std::span<const Index> idx;    ///< entry -> far vertex
  std::span<Index> partner;      ///< own vertex -> matched far vertex
  std::span<Index> far_partner;  ///< far vertex -> matched own vertex
  typename Workspace<Index>::SideBuffers& buf;
  std::size_t pending {0};   ///< used part of buf.pending
  std::size_t labelled {0};  ///< used part of buf.order

  [[nodiscard]] Index begin_of(Index v) const noexcept { return ptr[pos(v)]; }
  [[nodiscard]] Index end_of(Index v) const noexcept { return ptr[pos(v) + 1]; }
  [[nodiscard]] Index far_at(Index entry) const noexcept
  {
    return idx[pos(entry)];
  }
  [[nodiscard]] std::size_t degree(Index v) const noexcept
  {
    return pos(end_of(v) - begin_of(v));
  }
};

/// One solve on a validated pattern.
template<PatternIndex Index>
class Solver
{
 public:
  Solver(const Pattern<Index>& pattern, std::span<Index> row_of_col,
         std::span<Index> col_of_row, Workspace<Index>& ws) noexcept
      : m_pat_(pattern),
        m_ws_(ws),
        m_from_cols_ {.ptr = pattern.col_ptr,
                      .idx = pattern.row_idx,
                      .partner = row_of_col,
                      .far_partner = col_of_row,
                      .buf = ws.cols},
        m_from_rows_ {.ptr = {},
                      .idx = {},
                      .partner = col_of_row,
                      .far_partner = row_of_col,
                      .buf = ws.rows}
  {
  }

  Index run()
  {
    std::ranges::fill(m_from_cols_.partner, none<Index>);
    std::ranges::fill(m_from_rows_.partner, none<Index>);

    m_limit_ = std::min(m_pat_.rows, m_pat_.cols);
    take_diagonal();
    if (m_count_ < m_limit_)
    {
      take_first_free_row();
    }
    if (m_count_ < m_limit_)
    {
      search();
    }
    return m_count_;
  }

 private:
  using Graph = Side<Index>;

  enum class Reach : std::uint8_t
  {
    free_vertex,  ///< a free far vertex was seen: augmenting paths exist
    nothing,      ///< search exhausted: the matching is maximum
    over_budget,  ///< stopped early, nothing is known
  };

  /// Layer of a vertex known to be on no augmenting path, now or later.
  static constexpr Index discarded = -2;

  static constexpr std::size_t no_budget =
      std::numeric_limits<std::size_t>::max();

  // Trying the other side, or discarding, is due again once the phases have
  // done `patience` times its cost in work.  The wait doubles after every
  // attempt that did not help, so useless attempts die out.
  // The test build sets GTLU_MATCHING_EAGER to do both in every phase.
#ifdef GTLU_MATCHING_EAGER
  static constexpr std::size_t patience = 0;
  static constexpr std::size_t trial_gain = 1;
#else
  static constexpr std::size_t patience = 4;
  static constexpr std::size_t trial_gain = 2;
#endif

  static void pair_up(Graph& g, Index own, Index far) noexcept
  {
    g.partner[pos(own)] = far;
    g.far_partner[pos(far)] = own;
  }

  // The greedy steps work on local copies: the arrays written hold the same
  // type as the members, which the compiler would have to read again.

  // Greedy start, step 1: every diagonal entry that is present.
  void take_diagonal() noexcept
  {
    Graph g = m_from_cols_;
    const Index limit = m_limit_;
    Index count = 0;
    for (Index col = 0; col < limit; ++col)
    {
      const Index end = g.end_of(col);
      for (Index k = g.begin_of(col); k < end; ++k)
      {
        if (g.far_at(k) == col)
        {
          pair_up(g, col, col);
          ++count;
          break;
        }
      }
    }
    m_count_ += count;
  }

  // Greedy start, step 2: first free row of each remaining column.
  void take_first_free_row() noexcept
  {
    Graph g = m_from_cols_;
    const Index cols = m_pat_.cols;
    Index count = 0;
    for (Index col = 0; col < cols; ++col)
    {
      if (g.partner[pos(col)] != none<Index>)
      {
        continue;
      }
      const Index end = g.end_of(col);
      for (Index k = g.begin_of(col); k < end; ++k)
      {
        const Index row = g.far_at(k);
        if (g.far_partner[pos(row)] == none<Index>)
        {
          pair_up(g, col, row);
          ++count;
          break;
        }
      }
    }
    m_count_ += count;
  }

  // The phases.  Each one may search from the columns or from the rows: the
  // shortest augmenting paths are the same.  It stays with one side and,
  // from time to time, tries the other; it changes over if that side needs
  // at most 1 / trial_gain of the last phase's work.
  void search()
  {
    const std::size_t size = pos(m_pat_.rows) + pos(m_pat_.cols) + entries();
    prepare(m_from_cols_);
    grow(m_ws_.path, pos(std::max(m_pat_.rows, m_pat_.cols)));

    Graph* side = &m_from_cols_;
    Graph* other = &m_from_rows_;
    std::size_t work = 0;
    std::size_t since_trial = 0;
    std::size_t since_prune = 0;
    std::size_t trial_wait = patience;
    std::size_t prune_wait = patience;
    const std::size_t first_trial = patience > 0 ? size : 0;
    for (;;)
    {
      Reach reach = Reach::over_budget;
      const std::size_t trial_due =
          m_has_rows_ ? trial_wait * work : first_trial;
      if (since_trial >= trial_due && work > 0)
      {
        view_from_rows();
        since_trial = 0;
        std::size_t trial_work = 0;
        reach = build_layers(*other, work / trial_gain, trial_work);
        if (reach == Reach::over_budget)
        {
          truncate_layers(*other, 0);
          trial_wait *= 2;
        }
        else
        {
          std::swap(side, other);
          trial_wait = patience;
          work = trial_work;
        }
      }
      if (reach == Reach::over_budget)
      {
        reach = build_layers(*side, no_budget, work);
      }
      if (reach == Reach::nothing)
      {
        return;
      }
      augment_disjoint_paths(*side);
      truncate_layers(*side, 0);
      if (m_count_ == m_limit_)
      {
        return;
      }
      if (!m_rows_counted_)
      {
        count_rows();
      }
      since_trial += work;
      since_prune += work;
      if (since_prune >= prune_wait * size)
      {
        view_from_rows();
        const bool helped = discard_hopeless(*side, *other);
        prune_wait = helped ? patience : 2 * prune_wait;
        since_prune = 0;
      }
    }
  }

  [[nodiscard]] std::size_t entries() const noexcept
  {
    return pos(m_pat_.col_ptr.back());
  }

  // Reset the search state of a side and list its free vertices.
  static void prepare(Graph& g)
  {
    const std::size_t size = g.partner.size();
    grow_side<Index>(g.buf, size);
    std::fill_n(g.buf.layer.begin(), size, none<Index>);
    for (std::size_t v = 0; v < size; ++v)
    {
      if (g.partner[v] == none<Index>)
      {
        g.buf.pending[g.pending++] = static_cast<Index>(v);
      }
    }
  }

  // Count the entries of each row (into row_ptr[row + 1]).  Empty rows and
  // columns cannot be matched, which may lower the bound on the cardinality
  // and spare the phase that would prove the matching maximum.
  void count_rows()
  {
    m_rows_counted_ = true;
    const std::size_t rows = pos(m_pat_.rows);
    grow(m_ws_.row_ptr, rows + 1);
    const auto counts = std::span(m_ws_.row_ptr).first(rows + 1);
    std::ranges::fill(counts, Index {0});
    for (const Index row : m_pat_.row_idx.first(entries()))
    {
      ++counts[pos(row) + 1];
    }
    Index used_rows = 0;
    for (const Index count : counts)
    {
      used_rows += count > 0 ? 1 : 0;
    }
    Index used_cols = 0;
    for (Index col = 0; col < m_pat_.cols; ++col)
    {
      used_cols += m_from_cols_.degree(col) > 0 ? 1 : 0;
    }
    m_limit_ = std::min({m_limit_, used_rows, used_cols});
  }

  // Build the row-wise copy of the pattern, once per solve, by counting.
  // count_rows must have run.
  void view_from_rows()
  {
    if (m_has_rows_)
    {
      return;
    }
    m_has_rows_ = true;
    const std::size_t rows = pos(m_pat_.rows);
    grow(m_ws_.col_idx, entries());
    prepare(m_from_rows_);

    const auto ptr = std::span(m_ws_.row_ptr).first(rows + 1);
    for (std::size_t row = 0; row < rows; ++row)
    {
      ptr[row + 1] += ptr[row];
      m_ws_.rows.cursor[row] = ptr[row];
    }
    for (Index col = 0; col < m_pat_.cols; ++col)
    {
      for (Index k = m_from_cols_.begin_of(col); k < m_from_cols_.end_of(col);
           ++k)
      {
        Index& slot = m_ws_.rows.cursor[pos(m_from_cols_.far_at(k))];
        m_ws_.col_idx[pos(slot++)] = col;
      }
    }
    m_from_rows_.ptr = ptr;
    m_from_rows_.idx = std::span(m_ws_.col_idx).first(entries());
  }

  static void put_in_layer(Graph& g, Index v, Index depth) noexcept
  {
    g.buf.layer[pos(v)] = depth;
    g.buf.cursor[pos(v)] = g.begin_of(v);
    g.buf.order[g.labelled++] = v;
  }

  static void truncate_layers(Graph& g, std::size_t keep) noexcept
  {
    while (g.labelled > keep)
    {
      g.buf.layer[pos(g.buf.order[--g.labelled])] = none<Index>;
    }
  }

  // Put all free vertices in layer 0, dropping from the list those that were
  // matched by a phase from the other side or discarded.
  static void label_roots(Graph& g) noexcept
  {
    std::size_t kept = 0;
    for (std::size_t i = 0; i < g.pending; ++i)
    {
      const Index v = g.buf.pending[i];
      if (g.partner[pos(v)] == none<Index> && g.buf.layer[pos(v)] != discarded)
      {
        g.buf.pending[kept++] = v;
        put_in_layer(g, v, 0);
      }
    }
    g.pending = kept;
  }

  // Breadth-first search from all free vertices at once.  Stops at the first
  // free far vertex, which fixes the shortest augmenting path length: the
  // last layer kept is the one of the vertex that saw it.
  static Reach build_layers(Graph& g, std::size_t budget,
                            std::size_t& work) noexcept
  {
    label_roots(g);
    work = g.labelled;
    std::size_t layer_begin = 0;
    for (Index next = 1; layer_begin < g.labelled; ++next)
    {
      const std::size_t layer_end = g.labelled;
      for (std::size_t i = layer_begin; i < layer_end; ++i)
      {
        const Index v = g.buf.order[i];
        work += g.degree(v);
        if (work > budget)
        {
          return Reach::over_budget;
        }
        for (Index k = g.begin_of(v); k < g.end_of(v); ++k)
        {
          const Index u = g.far_partner[pos(g.far_at(k))];
          if (u == none<Index>)
          {
            truncate_layers(g, layer_end);
            return Reach::free_vertex;
          }
          if (g.buf.layer[pos(u)] == none<Index>)
          {
            put_in_layer(g, u, next);
          }
        }
      }
      layer_begin = layer_end;
    }
    return Reach::nothing;
  }

  // A maximal set of vertex-disjoint shortest augmenting paths.  Vertices
  // left free stay in `pending`, in the same order.
  void augment_disjoint_paths(Graph& g) noexcept
  {
    std::size_t kept = 0;
    for (std::size_t i = 0; i < g.pending; ++i)
    {
      const Index root = g.buf.pending[i];
      if (grow_path(g, root))
      {
        ++m_count_;
      }
      else
      {
        g.buf.pending[kept++] = root;
      }
    }
    g.pending = kept;
  }

  // Depth-first search down the layers with an explicit stack.  Cursors
  // never move back within a phase, so a phase reads each entry O(1) times.
  bool grow_path(Graph& g, Index root) noexcept
  {
    auto& path = m_ws_.path;
    auto& cursor = g.buf.cursor;
    std::size_t top = 0;
    path[0] = root;
    for (;;)
    {
      const Index v = path[top];
      const Index wanted = g.buf.layer[pos(v)] + 1;
      const Index end = g.end_of(v);
      Index k = cursor[pos(v)];
      Index u = none<Index>;
      for (; k < end; ++k)
      {
        u = g.far_partner[pos(g.far_at(k))];
        if (u == none<Index> || g.buf.layer[pos(u)] == wanted)
        {
          break;
        }
      }
      cursor[pos(v)] = k;

      if (k == end)
      {  // dead end: step back past the entry that led here
        if (top == 0)
        {
          return false;
        }
        --top;
        ++cursor[pos(path[top])];
      }
      else if (u == none<Index>)
      {  // free vertex: flip the path
        for (std::size_t i = 0; i <= top; ++i)
        {
          pair_up(g, path[i], g.far_at(cursor[pos(path[i])]));
        }
        return true;
      }
      else
      {
        path[++top] = u;
      }
    }
  }

  // Discard every vertex of `g` from which no free far vertex can be
  // reached.  Found from the far side: walk back from all its free vertices
  // without stopping; what the walk does not meet is hopeless, and stays so
  // (docs/matching.md).  Both graphs must be free of layers.  True if a free
  // vertex, i.e. a root of later searches, was discarded.
  static bool discard_hopeless(Graph& g, Graph& back) noexcept
  {
    constexpr Index met = 0;
    label_roots(back);
    for (std::size_t i = 0; i < back.labelled; ++i)
    {
      const Index far = back.buf.order[i];
      for (Index k = back.begin_of(far); k < back.end_of(far); ++k)
      {
        const Index v = back.far_at(k);
        if (g.buf.layer[pos(v)] != none<Index>)
        {
          continue;  // met before, or discarded earlier
        }
        g.buf.layer[pos(v)] = met;
        const Index next = g.partner[pos(v)];
        if (next != none<Index> && back.buf.layer[pos(next)] == none<Index>)
        {
          put_in_layer(back, next, 0);
        }
      }
    }
    truncate_layers(back, 0);
    for (Index& layer : std::span(g.buf.layer).first(g.partner.size()))
    {
      layer = layer == met ? none<Index> : discarded;
    }
    bool helped = false;
    for (std::size_t i = 0; i < g.pending; ++i)
    {
      const Index v = g.buf.pending[i];
      helped = helped || (g.partner[pos(v)] == none<Index> &&
                          g.buf.layer[pos(v)] == discarded);
    }
    return helped;
  }

  const Pattern<Index>& m_pat_;
  Workspace<Index>& m_ws_;
  Graph m_from_cols_;
  Graph m_from_rows_;
  Index m_count_ {0};
  Index m_limit_ {0};  ///< upper bound on the cardinality
  bool m_rows_counted_ {false};
  bool m_has_rows_ {false};
};

}  // namespace

std::string_view describe(Status status) noexcept
{
  switch (status)
  {
    case Status::ok:
      return "ok";
    case Status::negative_dimension:
      return "negative number of rows or columns";
    case Status::col_ptr_size:
      return "col_ptr must have cols + 1 entries";
    case Status::col_ptr_start:
      return "col_ptr must start at 0";
    case Status::col_ptr_decreasing:
      return "col_ptr must not decrease";
    case Status::row_idx_size:
      return "row_idx is shorter than col_ptr[cols]";
    case Status::row_out_of_range:
      return "row index out of range";
    case Status::output_size:
      return "output array has the wrong size";
  }
  return "unknown status";
}

template<PatternIndex Index>
void Workspace<Index>::reserve(Index max_rows, Index max_cols,
                               Index max_entries)
{
  const std::size_t m = pos(std::max(max_rows, Index {0}));
  const std::size_t n = pos(std::max(max_cols, Index {0}));
  grow_side<Index>(cols, n);
  grow_side<Index>(rows, m);
  grow(path, std::max(m, n));
  grow(row_ptr, m + 1);
  grow(col_idx, pos(std::max(max_entries, Index {0})));
  grow(row_of_col, n);
  grow(col_of_row, m);
}

template<PatternIndex Index>
Status validate(const Pattern<Index>& pattern) noexcept
{
  const auto& [rows, cols, col_ptr, row_idx] = pattern;
  if (rows < 0 || cols < 0)
  {
    return Status::negative_dimension;
  }
  if (cols == 0 && col_ptr.empty())
  {
    return Status::ok;
  }
  // Compared without forming cols + 1 in Index, which could overflow.
  if (col_ptr.empty() || col_ptr.size() - 1 != pos(cols))
  {
    return Status::col_ptr_size;
  }
  if (col_ptr.front() != 0)
  {
    return Status::col_ptr_start;
  }
  if (!std::ranges::is_sorted(col_ptr))
  {
    return Status::col_ptr_decreasing;
  }
  const std::size_t entries = pos(col_ptr.back());
  if (row_idx.size() < entries)
  {
    return Status::row_idx_size;
  }
  const bool in_range = std::ranges::all_of(
      row_idx.first(entries), [m = rows](Index r) { return r >= 0 && r < m; });
  return in_range ? Status::ok : Status::row_out_of_range;
}

template<PatternIndex Index>
Summary<Index> maximum_matching(const Pattern<Index>& pattern,
                                std::span<Index> row_of_col,
                                std::span<Index> col_of_row,
                                Workspace<Index>& workspace)
{
  if (const Status status = validate(pattern); status != Status::ok)
  {
    return {.status = status, .cardinality = 0};
  }
  if (row_of_col.size() != pos(pattern.cols) ||
      col_of_row.size() != pos(pattern.rows))
  {
    return {.status = Status::output_size, .cardinality = 0};
  }
  Solver<Index> solver {pattern, row_of_col, col_of_row, workspace};
  return {.status = Status::ok, .cardinality = solver.run()};
}

template<PatternIndex Index>
Matching<Index> maximum_matching(const Pattern<Index>& pattern,
                                 Workspace<Index>& workspace)
{
  Matching<Index> result;
  result.status = validate(pattern);
  if (!result.ok())
  {
    return result;
  }
  result.row_of_col.resize(pos(pattern.cols));
  result.col_of_row.resize(pos(pattern.rows));
  Solver<Index> solver {pattern, result.row_of_col, result.col_of_row,
                        workspace};
  result.cardinality = solver.run();
  return result;
}

template<PatternIndex Index>
Matching<Index> maximum_matching(const Pattern<Index>& pattern)
{
  Workspace<Index> workspace;
  return maximum_matching(pattern, workspace);
}

template<PatternIndex Index>
Summary<Index> structural_rank(const Pattern<Index>& pattern,
                               Workspace<Index>& workspace)
{
  if (const Status status = validate(pattern); status != Status::ok)
  {
    return {.status = status, .cardinality = 0};
  }
  grow(workspace.row_of_col, pos(pattern.cols));
  grow(workspace.col_of_row, pos(pattern.rows));
  Solver<Index> solver {
      pattern, std::span(workspace.row_of_col).first(pos(pattern.cols)),
      std::span(workspace.col_of_row).first(pos(pattern.rows)), workspace};
  return {.status = Status::ok, .cardinality = solver.run()};
}

template<PatternIndex Index>
Summary<Index> structural_rank(const Pattern<Index>& pattern)
{
  Workspace<Index> workspace;
  return structural_rank(pattern, workspace);
}

#define GTLU_MATCHING_INSTANTIATE(Index)                                       \
  template struct Workspace<Index>;                                            \
  template Status validate(const Pattern<Index>&) noexcept;                    \
  template Summary<Index> maximum_matching(const Pattern<Index>&,              \
                                           std::span<Index>, std::span<Index>, \
                                           Workspace<Index>&);                 \
  template Matching<Index> maximum_matching(const Pattern<Index>&,             \
                                            Workspace<Index>&);                \
  template Matching<Index> maximum_matching(const Pattern<Index>&);            \
  template Summary<Index> structural_rank(const Pattern<Index>&,               \
                                          Workspace<Index>&);                  \
  template Summary<Index> structural_rank(const Pattern<Index>&);

GTLU_MATCHING_INSTANTIATE(std::int32_t)
GTLU_MATCHING_INSTANTIATE(std::int64_t)

#undef GTLU_MATCHING_INSTANTIATE

}  // namespace gtlu::matching
