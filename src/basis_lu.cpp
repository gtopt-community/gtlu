// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      basis_lu.cpp
 * @brief     BasisLu: factor (triangular phase + Markowitz kernel),
 *            refactor on the current order
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The factorisation (INVERT) follows the scheme of Suhl and Suhl (ORSA
 * J. Comput. 2, 1990): an LP basis is mostly triangular, so
 *
 * 1. the triangular phase takes column singletons (a column with one
 *    entry in the active rows: no multipliers) and row singletons (a row
 *    with one entry in the active columns: multipliers, no fill), none of
 *    which changes a value of the remaining matrix;
 * 2. the kernel ("bump") left over is factored by right-looking Gaussian
 *    elimination with Markowitz's pivot choice (Management Sci. 3, 1957):
 *    the entry of least (r_i − 1)(c_j − 1) among those passing the
 *    threshold test |a_ij| >= u · max_k |a_kj|, searched in the rows and
 *    columns of least count first and stopped a few lines after the
 *    first acceptable one (Zlatev's limited search, SIAM J. Numer. Anal.
 *    17, 1980).  The kernel is held column-wise with values and row-wise
 *    as a pattern (the layout of Reid's MA28 / Gill et al.'s LUSOL
 *    descriptions), lines with no room move to the end of their array.
 *
 * The result is B = L R^-1 U in the operator sense used by the solves
 * (basis_lu_solve.cpp): L a product of column etas in pivot order, U
 * upper triangular in the pivot order (a pivot = row r, slot s, diagonal
 * d_r), R the row etas of the Forrest–Tomlin updates (empty after a
 * factor).
 */

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include <gtlu/basis_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

namespace gtlu
{

namespace
{

/// Grows `v` to at least `n` elements, keeping its content: to the
/// larger of twice its size and `headroom` times `n`
/// (`BasisLuOptions::storage_headroom`).  `resize` writes the new
/// elements, so the pages are touched here, once.
template<class T>
void basis_lu_ensure(IndexVector<T>& v, Index n, double headroom)
{
  if (v.size() < n) {
    const auto twice = static_cast<std::int64_t>(v.size()) * 2;
    const auto room = static_cast<std::int64_t>(
        std::ceil(static_cast<double>(n) * std::max(headroom, 1.0)));
    const auto cap = std::min<std::int64_t>(std::max(twice, room),
                                            std::numeric_limits<Index>::max());
    v.resize(static_cast<Index>(std::max<std::int64_t>(cap, n)));
  }
}

/// Keeps room for `headroom` times `n` elements in a vector that grows
/// by `push_back` (L, the eta file): the capacity is raised and the new
/// room written once, so later pushes land on touched pages; size and
/// content stay.
template<class T>
void basis_lu_room(IndexVector<T>& v, Index n, double headroom)
{
  const auto want = static_cast<std::int64_t>(
      std::ceil(static_cast<double>(n) * std::max(headroom, 1.0)));
  if (std::cmp_less(v.capacity(), want)
      && want <= std::numeric_limits<Index>::max())
  {
    const Index size = v.size();
    v.resize(static_cast<Index>(want));
    v.resize(size);
  }
}

/// A pivot alone in its row is tested against this times the pivot
/// threshold.  Its step is no elimination: the row of U is the diagonal,
/// no other column changes, and |L| |U| in its column is the column
/// itself, so that no multiplier, however large, adds to the backward
/// error of the factors.  Only updates, which can give the row of U new
/// entries, are a reason to bound the multipliers at all (at 1000 for the
/// default threshold).  Fewer rows then wait for the kernel, which gets
/// up to a fifth smaller on LP bases.
constexpr double k_row_singleton_slack = 1e-2;

/// `v` sized to exactly n, content left as is (new elements zero): for
/// arrays whose every element the factor writes before it reads one.
template<class T>
void basis_lu_size(IndexVector<T>& v, Index n)
{
  if (v.size() != n) {
    v.resize(n);
  }
}

/// `v` sized to exactly n (no shrink of the capacity), filled with x.
template<class T>
void basis_lu_assign(IndexVector<T>& v, Index n, const T& x)
{
  v.assign(n, x);
}

}  // namespace

// ---------------------------------------------------------------- SparseVec

void SparseVec::resize(Index n)
{
  // `size` last: it says that both arrays are there
  size = 0;
  count = 0;
  index.assign(n, 0);
  array.assign(n, 0.0);
  size = n;
}

void SparseVec::clear() noexcept
{
  if (count < 0 || count > size / 4) {
    std::ranges::fill(array, 0.0);
  } else {
    for (Index t = 0; t < count; ++t) {
      array[index[t]] = 0.0;
    }
  }
  count = 0;
}

void SparseVec::rebuild_index() noexcept
{
  Index c = 0;
  for (Index i = 0; i < size; ++i) {
    if (array[i] != 0.0) {
      index[c++] = i;
    }
  }
  count = c;
}

void SparseVec::adopt(Storage&& s)
{
  Storage t = std::move(s);
  array = IndexVector<double>(std::move(t.array));
  size = array.size();
  if (std::cmp_less(t.index.size(), size)) {
    t.index.resize(static_cast<std::size_t>(size));
  }
  index = IndexVector<Index>(std::move(t.index));
  count = t.count;
}

SparseVec::Storage SparseVec::release() noexcept
{
  Storage s {
      .index = index.release(),
      .array = array.release(),
      .count = count,
  };
  size = 0;
  count = 0;
  return s;
}

void SparseVec::drop_small(double tol) noexcept
{
  if (count < 0) {
    for (Index i = 0; i < size; ++i) {
      if (std::abs(array[i]) <= tol) {
        array[i] = 0.0;
      }
    }
    rebuild_index();
    return;
  }
  Index c = 0;
  for (Index t = 0; t < count; ++t) {
    const Index i = index[t];
    if (std::abs(array[i]) <= tol) {
      array[i] = 0.0;
    } else {
      index[c++] = i;
    }
  }
  count = c;
}

std::string_view update_status_name(UpdateStatus s) noexcept
{
  switch (s) {
    case UpdateStatus::ok:
      return "ok";
    case UpdateStatus::refactor_needed:
      return "refactor_needed";
    case UpdateStatus::unstable:
      return "unstable";
    case UpdateStatus::invalid:
      return "invalid";
  }
  return "unknown";
}

// ------------------------------------------------------------------ gather

namespace
{

[[nodiscard]] constexpr std::size_t basis_lu_ux(Index i) noexcept
{
  return static_cast<std::size_t>(i);
}

[[nodiscard]] bool basis_lu_all_finite(std::span<const double> v) noexcept
{
  return std::ranges::all_of(v, [](double x) { return std::isfinite(x); });
}

}  // namespace

/// The first fault of the basis in slot order, malformed columns before
/// values: the slow path behind the flags `gather` keeps.
Error BasisLu::basis_fault(const CscView& a,
                           std::span<const Index> basic,
                           bool square)
{
  const Index m = square ? a.n_cols : static_cast<Index>(basic.size());
  const auto entries = std::min(a.row_idx.size(), a.values.size());
  const auto malformed = [](std::string what)
  {
    return Error {
        .status = Status::invalid,
        .message = "BasisLu: malformed matrix (" + std::move(what) + ")",
    };
  };
  const auto column = [&](Index j)
  { return square ? j : basic[static_cast<std::size_t>(j)]; };
  for (Index j = 0; j < m; ++j) {
    const Index col = column(j);
    if (col >= a.n_cols) {
      if (col - a.n_cols >= m) {
        return malformed("a logical past the rows");
      }
      continue;
    }
    const Index b = a.col_ptr[static_cast<std::size_t>(col)];
    const Index e = a.col_ptr[static_cast<std::size_t>(col) + 1];
    bool ok = b >= 0 && e >= b && !std::cmp_greater(e, entries);
    for (Index p = b; ok && p < e; ++p) {
      const Index r = a.row_idx[static_cast<std::size_t>(p)];
      ok = r >= 0 && r < m;
    }
    if (!ok) {
      return malformed("col_ptr not monotone or a row index outside [0, m)");
    }
  }
  basis_lu_assign(m_mark_, m, Index {-1});
  for (Index j = 0; j < m; ++j) {
    const Index col = column(j);
    if (col >= a.n_cols) {
      continue;
    }
    const Index e = a.col_ptr[static_cast<std::size_t>(col) + 1];
    for (Index p = a.col_ptr[static_cast<std::size_t>(col)]; p < e; ++p) {
      const Index r = a.row_idx[static_cast<std::size_t>(p)];
      const double v = a.values[static_cast<std::size_t>(p)];
      if (!std::isfinite(v)) {
        return Error {
            .status = Status::invalid_value,
            .col = MaybeIdx<LuColTag> {LuCol {j}},
            .message =
                std::format("BasisLu: NaN or Inf in B (row {}, slot {})", r, j),
        };
      }
      if (v == 0.0) {
        continue;
      }
      if (m_mark_[r] == j) {
        return Error {
            .status = Status::invalid,
            .col = MaybeIdx<LuColTag> {LuCol {j}},
            .message = std::format(
                "BasisLu: malformed matrix (row {} twice in slot {})", r, j),
        };
      }
      m_mark_[r] = j;
    }
  }
  return malformed("inconsistent");
}

/// Reads B, by column (m_b_*, m_uc_len_ entries from m_b_start_ on) and
/// by row.  With `split`, a logical is a pivot from the start: its row is
/// a row of U as it stands, so the rows of the logicals are written where
/// U keeps them, in pivot order, and no entry is stored for the logical;
/// a second logical of the same row stays a column, for the kernel to
/// refuse.  The other rows wait behind the room that the U rows of the
/// column singletons can take.
Expected<> BasisLu::gather(const CscView& a,
                           std::span<const Index> basic,
                           bool square,
                           bool split)
{
  const Index m = square ? a.n_cols : static_cast<Index>(basic.size());
  m_factored_ = false;
  const auto fail = [&] -> Expected<>
  { return std::unexpected(basis_fault(a, basic, square)); };
  m_m_ = m;
  // m + 1: position m takes the writes of the slots that are no logical
  basis_lu_assign(m_row_done_, m + 1, std::uint8_t {0});
  basis_lu_size(m_col_done_, m);
  basis_lu_size(m_pcol_, m + 1);
  basis_lu_size(m_prow_, m);
  basis_lu_size(m_diag_, m);
  basis_lu_size(m_pos_, m);
  basis_lu_size(m_ccount_, m);
  basis_lu_size(m_b_start_, m + 1);
  basis_lu_assign(m_uc_len_, m, Index {0});
  basis_lu_size(m_ur_start_, m);
  basis_lu_assign(m_ur_len_, m, Index {0});
  basis_lu_size(m_ur_cap_, m);  // finish_factor
  basis_lu_size(m_rcount_, m);
  basis_lu_assign(m_l_of_row_, m, Index {-1});
  basis_lu_ensure(m_queue_, m + 1, m_opts_.storage_headroom);
  basis_lu_ensure(m_slots_, m + 1, m_opts_.storage_headroom);
  m_order_.reserve(m + m_opts_.update_limit + 1);
  m_order_.resize(m);  // shrinks without writing; the pivots fill it

  std::uint8_t* const row_done = m_row_done_.data();
  std::uint8_t* const col_done = m_col_done_.data();
  Index* const pcol = m_pcol_.data();
  Index* const prow = m_prow_.data();
  Index* const slots = m_slots_.data();
  Index* const b_start = m_b_start_.data();
  // 1. the logicals, and the list of the other slots
  Index ns = 0;
  if (square || !split) {
    for (Index j = 0; j < m; ++j) {
      slots[j] = j;
      col_done[j] = 0;
    }
    ns = m;
  } else {
    const Index n_cols = a.n_cols;
    for (Index j = 0; j < m; ++j) {
      const Index i = basic[static_cast<std::size_t>(j)] - n_cols;
      const Index at = i >= 0 ? i : m;
      const auto fresh =
          static_cast<std::uint8_t>(i >= 0 && row_done[at] == 0 ? 1 : 0);
      row_done[at] |= fresh;
      pcol[at] = fresh != 0 ? j : pcol[at];
      prow[j] = i;
      col_done[j] = fresh;
      slots[ns] = j;
      ns += 1 - fresh;
    }
  }
  m_n_slots_ = ns;
  // 2. the other columns, by column
  const auto entries = std::min(a.row_idx.size(), a.values.size());
  const Index* const a_ptr = a.col_ptr.data();
  const Index* const a_idx = a.row_idx.data();
  const double* const a_val = a.values.data();
  Index* const ur_len = m_ur_len_.data();
  Index* const uc_len = m_uc_len_.data();
  Index* const ccount = m_ccount_.data();
  Index* const queue = m_queue_.data();
  Index* idx = m_b_idx_.data();
  double* val = m_b_val_.data();
  Index room = std::min(m_b_idx_.size(), m_b_val_.size());
  Index q = 0;
  Index qn = 0;
  double bmax = ns < m ? 1.0 : 0.0;
  // a NaN or Inf anywhere ends up in the sum (which can also overflow by
  // itself: then the values are looked at one by one)
  double asum = 0.0;
  constexpr Index ahead = 8;
  for (Index t = 0; t < ns; ++t) {
    const Index j = slots[t];
    const Index col = square ? j : basic[static_cast<std::size_t>(j)];
    const Index b = col < a.n_cols ? a_ptr[col] : 0;
    const Index e = col < a.n_cols ? a_ptr[col + 1] : 1;
    if (b < 0 || e < b
        || (col < a.n_cols ? std::cmp_greater(e, entries)
                           : col - a.n_cols >= m))
    {
      return fail();
    }
    if (!square && t + (2 * ahead) < ns) {
      const Index c2 = basic[static_cast<std::size_t>(slots[t + (2 * ahead)])];
      __builtin_prefetch(a_ptr + std::min(c2, a.n_cols));
      const Index c1 = basic[static_cast<std::size_t>(slots[t + ahead])];
      const Index p1 = a_ptr[std::min(c1, a.n_cols)];
      __builtin_prefetch(a_idx + p1);
      __builtin_prefetch(a_val + p1);
    }
    if (e - b > room - q) {
      if (e - b > std::numeric_limits<Index>::max() - q) {
        return fail();
      }
      basis_lu_ensure(m_b_idx_, q + (e - b), m_opts_.storage_headroom);
      basis_lu_ensure(m_b_val_, q + (e - b), m_opts_.storage_headroom);
      idx = m_b_idx_.data();
      val = m_b_val_.data();
      room = std::min(m_b_idx_.size(), m_b_val_.size());
    }
    const Index q0 = q;
    Index act = 0;
    if (col < a.n_cols) {
      double amin = 1.0;
      for (Index p = b; p < e; ++p) {
        const Index r = a_idx[p];
        if (static_cast<std::uint32_t>(r) >= static_cast<std::uint32_t>(m)) {
          return fail();
        }
        const double v = a_val[p];
        const double av = std::abs(v);
        idx[q] = r;
        val[q++] = v;
        ++ur_len[r];
        act += 1 - row_done[r];
        amin = av < amin ? av : amin;
        bmax = av > bmax ? av : bmax;
        asum += av;
      }
      if (amin == 0.0) {  // stored zeros: out again
        q = q0;
        for (Index p = b; p < e; ++p) {
          const Index r = a_idx[p];
          if (a_val[p] != 0.0) {
            idx[q] = r;
            val[q++] = a_val[p];
          } else {
            --ur_len[r];
            act -= 1 - row_done[r];
          }
        }
      }
    } else {
      const Index r = col - a.n_cols;
      idx[q] = r;
      val[q++] = 1.0;
      ++ur_len[r];
      act = 1 - row_done[r];
      bmax = std::max(bmax, 1.0);
    }
    b_start[j] = q0;
    uc_len[j] = q - q0;
    ccount[j] = act;
    queue[qn] = j;
    qn += act == 1 ? 1 : 0;
  }
  if (!std::isfinite(asum) && !basis_lu_all_finite({val, basis_lu_ux(q)})) {
    return fail();
  }
  m_queue_n_ = qn;
  m_b_start_[m] = q + (m - ns);  // entries of B
  m_b_max_ = bmax;
  // 3. room for the rows (see above), their ends, and the pivots of the
  // logicals, by row
  if (q > (std::numeric_limits<Index>::max() / 2) - m - 1) {
    throw std::length_error("BasisLu: more than 2^30 entries");
  }
  basis_lu_ensure(m_ur_idx_, (2 * q) + m + 1, m_opts_.storage_headroom);
  basis_lu_ensure(m_ur_val_, (2 * q) + m + 1, m_opts_.storage_headroom);
  Index* const ur_start = m_ur_start_.data();
  Index* const ur_end = m_rcount_.data();
  Index* const ur_idx = m_ur_idx_.data();
  double* const ur_val = m_ur_val_.data();
  Index* const order = m_order_.data();
  Index* const pos = m_pos_.data();
  double* const diag = m_diag_.data();
  Index np = 0;
  std::array<Index, 2> end {q, 0};
  for (Index i = 0; i < m; ++i) {
    const std::uint8_t done = row_done[i];
    end[done] += ur_len[i];
    ur_start[i] = end[done];
    ur_end[i] = end[done];
    order[np] = i;
    pos[i] = np;
    diag[i] = 1.0;
    np += done;
  }
  m_ur_end_ = end[1];
  m_np_ = np;
  m_dmin_ = 1.0;
  m_dmax_ = 1.0;
  // 4. by row, each row from its end, the slots in decreasing order: a
  // row twice in one column finds the slot next to its place
  bool twice = false;
  for (Index t = ns - 1; t >= 0; --t) {
    const Index j = slots[t];
    const Index b = b_start[j];
    for (Index p = b + uc_len[j] - 1; p >= b; --p) {
      const Index r = idx[p];
      const Index at = --ur_start[r];
      if (ur_idx[at + 1] == j) {  // or the first slot of the next row
        twice |= at + 1 < ur_end[r];
      }
      ur_idx[at] = j;
      ur_val[at] = val[p];
    }
  }
  if (twice) {
    return fail();
  }
  return {};
}

// ------------------------------------------------------------------ factor

namespace
{

[[nodiscard]] std::unexpected<Error> basis_lu_bad_index(Index v, Index limit)
{
  return std::unexpected(Error {
      .status = Status::invalid,
      .message = std::format(
          "BasisLu::factor: basic index {} out of [0, {})", v, limit),
  });
}

/// Every basic index in [0, limit), without a branch per entry.
[[nodiscard]] bool basis_lu_in_range(std::span<const Index> basic,
                                     Index limit) noexcept
{
  std::uint32_t bad = 0;
  for (const Index v : basic) {
    bad |= static_cast<std::uint32_t>(v) >= static_cast<std::uint32_t>(limit)
        ? 1U
        : 0U;
  }
  return bad == 0;
}

}  // namespace

Expected<> BasisLu::factor(const CscView& b)
try {
  if (b.n_rows != b.n_cols || b.n_rows < 0
      || b.col_ptr.size() != static_cast<std::size_t>(b.n_cols) + 1)
  {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "BasisLu::factor: B must be square, col_ptr n + 1",
    });
  }
  return factor_new(b, {}, /*square=*/true);
} catch (...) {
  drop_factor();
  throw;
}

Expected<> BasisLu::factor(const CscView& a, std::span<const Index> basic)
try {
  if (std::cmp_not_equal(basic.size(), a.n_rows)
      || a.col_ptr.size() != static_cast<std::size_t>(a.n_cols) + 1)
  {
    return std::unexpected(Error {
        .status = Status::invalid,
        .message = "BasisLu::factor: basic.size() must equal the rows of A",
    });
  }
  const Index limit = a.n_cols + a.n_rows;
  if (!basis_lu_in_range(basic, limit)) {
    for (const Index v : basic) {
      if (v < 0 || v >= limit) {
        return basis_lu_bad_index(v, limit);
      }
    }
  }
  return factor_new(a, basic, /*square=*/false);
} catch (...) {
  drop_factor();
  throw;
}

Expected<> BasisLu::refactor(const CscView& b)
try {
  if (!m_factored_ || b.n_cols != m_m_ || b.n_rows != m_m_
      || b.col_ptr.size() != static_cast<std::size_t>(b.n_cols) + 1)
  {
    return factor(b);
  }
  return refactor_in_order(b, {}, /*square=*/true);
} catch (...) {
  drop_factor();
  throw;
}

Expected<> BasisLu::refactor(const CscView& a, std::span<const Index> basic)
try {
  if (!m_factored_ || std::cmp_not_equal(basic.size(), m_m_) || a.n_rows != m_m_
      || a.col_ptr.size() != static_cast<std::size_t>(a.n_cols) + 1
      || !basis_lu_in_range(basic, a.n_cols + a.n_rows))
  {
    return factor(a, basic);  // reports a bad index
  }
  return refactor_in_order(a, basic, /*square=*/false);
} catch (...) {
  drop_factor();
  throw;
}

void BasisLu::drop_factor() noexcept
{
  const BasisLuStats stats = m_stats_;
  *this = BasisLu(m_opts_);
  m_stats_ = stats;
}

/// The pivot (row, slot) of value d, next in the order.
void BasisLu::record_pivot(Index row, Index slot, double d)
{
  const double ad = std::abs(d);
  if (m_np_ == 0) {
    m_dmin_ = ad;
    m_dmax_ = ad;
  } else {
    m_dmin_ = ad < m_dmin_ ? ad : m_dmin_;
    m_dmax_ = ad > m_dmax_ ? ad : m_dmax_;
  }
  m_order_[m_np_] = row;
  m_pos_[row] = m_np_;
  ++m_np_;
  m_prow_[slot] = row;
  m_pcol_[row] = slot;
  m_diag_[row] = d;
  m_row_done_[row] = 1;
  m_col_done_[slot] = 1;
}

/// Closes the L column of the pivot `row`: what was appended to L since
/// the last one.
void BasisLu::close_l(Index row)
{
  const Index l_end = m_l_idx_.size();
  if (l_end > m_l_start_.back()) {
    m_l_of_row_[row] = m_l_prow_.push_back(row);
    m_l_start_.push_back(l_end);
  }
}

/// The scalars and lists every factor starts from (after `gather`).
void BasisLu::factor_begin()
{
  m_fwork_ = 0;
  m_fwork_mk_ = 0;
  m_kn_ = 0;
  m_spike_valid_ = false;
  m_n_updates_ = 0;
  m_update_ = m_opts_.update;
  m_def_slots_.clear();
  m_def_rows_.clear();
  m_stats_.rank_deficiency = 0;
  m_stats_.kernel_dim = 0;
  m_l_start_.clear();
  m_l_start_.push_back(0);
  m_l_idx_.clear();
  m_l_val_.clear();
  m_l_prow_.clear();
}

Expected<> BasisLu::factor_new(const CscView& a,
                               std::span<const Index> basic,
                               bool square)
{
  if (auto ok = gather(a, basic, square, /*split=*/true); !ok) {
    return ok;
  }
  ++m_stats_.factors;
  factor_begin();
  column_singletons();
  active_lines();
  row_singletons();
  if (!kernel_phase()) {
    const Index m = m_m_;
    // unpivoted rows / slots: B is singular
    for (Index j = 0; j < m; ++j) {
      if (m_col_done_[j] == 0) {
        m_def_slots_.push_back(j);
      }
    }
    for (Index i = 0; i < m; ++i) {
      if (m_row_done_[i] == 0) {
        m_def_rows_.push_back(i);
      }
    }
    // the pivot maps of the unpivoted rows / slots (no record_pivot)
    for (const Index j : m_def_slots_) {
      m_prow_[j] = -1;
      m_uc_len_[j] = 0;
    }
    for (const Index i : m_def_rows_) {
      m_pcol_[i] = -1;
      m_pos_[i] = -1;
      m_diag_[i] = 0.0;
      m_ur_len_[i] = 0;
    }
    if (!m_opts_.replace_singular) {
      const Index first = m_def_slots_.empty() ? 0 : m_def_slots_[0];
      return std::unexpected(Error {
          .status = Status::singular,
          .col = MaybeIdx<LuColTag> {LuCol {first}},
          .message = std::format("BasisLu::factor: singular basis, rank "
                                 "deficiency {}",
                                 m_def_slots_.size()),
      });
    }
    // the unit column e_r in place of each unpivoted slot: no L, no U
    // entry of its own; the U entries other rows hold in the slot belong
    // to the old column and are dropped below.
    const Index nd = m_def_slots_.size();
    for (Index t = 0; t < nd; ++t) {
      record_pivot(m_def_rows_[t], m_def_slots_[t], 1.0);
      m_col_done_[m_def_slots_[t]] = 2;  // replaced
    }
    for (Index i = 0; i < m; ++i) {
      const Index b = m_ur_start_[i];
      Index len = m_ur_len_[i];
      for (Index t = 0; t < len;) {
        if (m_col_done_[m_ur_idx_[b + t]] == 2) {
          --len;
          m_ur_idx_[b + t] = m_ur_idx_[b + len];
          m_ur_val_[b + t] = m_ur_val_[b + len];
        } else {
          ++t;
        }
      }
      m_ur_len_[i] = len;
    }
    m_stats_.rank_deficiency = nd;
  }
  m_fwork_ref_ = m_fwork_;
  finish_factor();
  return {};
}

/// The columns with one entry in the active rows, one after the other:
/// no multipliers.
void BasisLu::column_singletons()
{
  // above the floor of the largest entry of B: above that of any line
  const double floor = m_opts_.pivot_tolerance * m_b_max_;
  std::uint8_t* const row_done = m_row_done_.data();
  std::uint8_t* const col_done = m_col_done_.data();
  Index* const queue = m_queue_.data();
  Index* const ccount = m_ccount_.data();
  Index* const b_idx = m_b_idx_.data();
  double* const b_val = m_b_val_.data();
  Index* const ur_idx = m_ur_idx_.data();
  double* const ur_val = m_ur_val_.data();
  Index qn = m_queue_n_;
  while (qn > 0) {
    const Index j = queue[--qn];
    if (ccount[j] != 1) {
      continue;  // its row went to another column: 0 now
    }
    const Index b = m_b_start_[j];
    const Index e = b + m_uc_len_[j];
    Index p = b;
    while (row_done[b_idx[p]] != 0) {
      ++p;
    }
    const Index i = b_idx[p];
    const double v = b_val[p];
    const Index rb = m_ur_start_[i];
    const Index re = rb + m_ur_len_[i];
    if (!(std::abs(v) > floor)) {
      // its own row and column decide
      double rmax = 0.0;
      for (Index q = rb; q < re; ++q) {
        rmax = std::max(rmax, std::abs(ur_val[q]));
      }
      double cmax = 0.0;
      for (Index q = b; q < e; ++q) {
        cmax = std::max(cmax, std::abs(b_val[q]));
      }
      if (!(std::abs(v) > m_opts_.pivot_tolerance * std::min(rmax, cmax))) {
        continue;  // left to the kernel (it fails there: singular)
      }
    }
    record_pivot(i, j, v);
    // the rest of the column is in U: its first m_uc_len_ entries, as in
    // every column once `active_lines` is done
    b_idx[p] = b_idx[e - 1];
    b_val[p] = b_val[e - 1];
    b_idx[e - 1] = i;
    b_val[e - 1] = v;
    m_uc_len_[j] = e - 1 - b;
    // the active part of row i is its U row, next in the pivot order
    const Index u0 = m_ur_end_;
    Index w = u0;
    for (Index q = rb; q < re; ++q) {
      const Index c = ur_idx[q];
      const Index act = 1 - col_done[c];
      const Index cnt = ccount[c] - act;
      ur_idx[w] = c;
      ur_val[w] = ur_val[q];
      w += act;
      ccount[c] = cnt;
      queue[qn] = c;
      qn += cnt == 1 ? act : 0;
    }
    m_ur_start_[i] = u0;
    m_ur_len_[i] = w - u0;
    m_ur_end_ = w;
  }
}

/// What the column singletons left: the rows cut to their active slots
/// and counted, each column parted into its U entries (rows done) and its
/// active ones, and the pivot floors of both, from the whole lines of B.
void BasisLu::active_lines()
{
  const Index m = m_m_;
  m_n_rows_ = 0;
  if (m_np_ == m) {
    m_n_slots_ = 0;
    return;
  }
  const double tol = m_opts_.pivot_tolerance;
  basis_lu_size(m_r_floor_, m);
  basis_lu_size(m_c_floor_, m);
  basis_lu_size(m_kc_max_, m);
  basis_lu_ensure(m_rows_, m - m_np_ + 1, m_opts_.storage_headroom);
  const std::uint8_t* const row_done = m_row_done_.data();
  const std::uint8_t* const col_done = m_col_done_.data();
  Index* const rows = m_rows_.data();
  const Index left = m - m_np_;
  Index nr = 0;
  for (Index i = 0; nr < left; ++i) {
    rows[nr] = i;
    nr += 1 - row_done[i];
  }
  m_n_rows_ = nr;
  Index* const queue = m_queue_.data();
  Index* const ur_idx = m_ur_idx_.data();
  const double* const ur_val = m_ur_val_.data();
  Index qn = 0;
  for (Index t = 0; t < nr; ++t) {
    const Index i = rows[t];
    const Index b = m_ur_start_[i];
    const Index e = b + m_ur_len_[i];
    Index w = b;
    double rmax = 0.0;
    for (Index q = b; q < e; ++q) {
      const Index c = ur_idx[q];
      const double av = std::abs(ur_val[q]);
      rmax = av > rmax ? av : rmax;
      ur_idx[w] = c;
      w += 1 - col_done[c];
    }
    m_ur_len_[i] = w - b;
    m_rcount_[i] = w - b;
    m_r_floor_[i] = tol * rmax;
    queue[qn] = i;
    qn += w - b == 1 ? 1 : 0;
  }
  m_queue_n_ = qn;
  Index* const slots = m_slots_.data();
  Index* const b_idx = m_b_idx_.data();
  double* const b_val = m_b_val_.data();
  Index ns = 0;
  for (Index t = 0; t < m_n_slots_; ++t) {
    const Index j = slots[t];
    if (col_done[j] != 0) {
      continue;
    }
    slots[ns++] = j;
    const Index b = m_b_start_[j];
    const Index e = b + m_uc_len_[j];
    Index w = b;
    double cmax = 0.0;
    double amax = 0.0;
    for (Index q = b; q < e; ++q) {
      const Index k = b_idx[q];
      const double v = b_val[q];
      const double av = std::abs(v);
      const bool done = row_done[k] != 0;
      cmax = av > cmax ? av : cmax;
      const double act = done ? 0.0 : av;
      amax = act > amax ? act : amax;
      b_idx[q] = b_idx[w];
      b_val[q] = b_val[w];
      b_idx[w] = k;
      b_val[w] = v;
      w += done ? 1 : 0;
    }
    m_uc_len_[j] = w - b;  // the kernel adds its own
    m_ccount_[j] = e - w;
    m_c_floor_[j] = tol * cmax;
    m_kc_max_[j] = amax;
  }
  m_n_slots_ = ns;
}

/// The rows with one entry in the active columns, one after the other:
/// multipliers but no fill (see `k_row_singleton_slack`).
void BasisLu::row_singletons()
{
  const double u = k_row_singleton_slack * m_opts_.pivot_threshold;
  std::uint8_t* const col_done = m_col_done_.data();
  Index* const queue = m_queue_.data();
  Index* const rcount = m_rcount_.data();
  Index qn = m_n_rows_ > 0 ? m_queue_n_ : 0;
  while (qn > 0) {
    const Index i = queue[--qn];
    if (rcount[i] != 1) {
      continue;
    }
    Index at = m_ur_start_[i];
    while (col_done[m_ur_idx_[at]] != 0) {
      ++at;
    }
    const Index j = m_ur_idx_[at];
    const Index b = m_b_start_[j] + m_uc_len_[j];
    const Index e = b + m_ccount_[j];
    Index p = b;
    while (m_b_idx_[p] != i) {
      ++p;
    }
    const double v = m_b_val_[p];
    const double a = std::abs(v);
    if (a < u * m_kc_max_[j] || !above_floor(a, m_r_floor_[i], m_c_floor_[j])) {
      continue;  // left to the kernel's threshold search
    }
    record_pivot(i, j, v);
    m_ur_start_[i] = m_ur_end_;
    m_ur_len_[i] = 0;
    if (e - b > 1) {
      for (Index q = b; q < e; ++q) {
        const Index k = m_b_idx_[q];
        if (q == p) {
          continue;
        }
        m_l_idx_.push_back(k);
        m_l_val_.push_back(m_b_val_[q] / v);
        const Index cnt = --rcount[k];
        queue[qn] = k;
        qn += cnt == 1 ? 1 : 0;
      }
      close_l(i);
    }
  }
}

// ------------------------------------------------------------------ kernel

/// The active submatrix, in its own numbering (rows and columns 0..nk-1,
/// so that the state of the kernel is as compact as the kernel): columns
/// with values, rows as a pattern.  The rows and slots left by
/// `active_lines` that are pivoted by now are skipped.
Index BasisLu::kernel_load()
{
  const double headroom = m_opts_.storage_headroom;
  const Index nk = m_m_ - m_np_;
  m_kn_ = nk;
  basis_lu_size(m_mark_, m_m_);  // row / slot -> kernel line
  basis_lu_ensure(m_kcol_, nk, headroom);
  basis_lu_ensure(m_krow_, nk, headroom);
  // rows: their slots, renumbered below
  Index* const local = m_mark_.data();
  Index nc = 0;
  Index nnz = 0;
  for (Index t = 0; t < m_n_slots_; ++t) {
    const Index j = m_slots_[t];
    if (m_col_done_[j] != 0) {
      continue;
    }
    local[j] = nc;
    const Index len = m_ccount_[j];
    m_kcol_[nc++] = {
        .start = nnz,
        .len = len,
        .cap = len + 4,
        .id = j,
        .floor = m_c_floor_[j],
        .max = m_kc_max_[j],
    };
    nnz += len + 4;
  }
  assert(nc == nk);
  basis_lu_ensure(m_kr_idx_, (3 * nnz) + 1, headroom);
  Index nr = 0;
  Index end = 0;
  for (Index t = 0; t < m_n_rows_; ++t) {
    const Index i = m_rows_[t];
    if (m_row_done_[i] != 0) {
      continue;
    }
    const Index b = m_ur_start_[i];
    const Index e = b + m_ur_len_[i];
    Index w = end;
    for (Index q = b; q < e; ++q) {
      const Index c = m_ur_idx_[q];
      m_kr_idx_[w] = local[c];
      w += m_col_done_[c] == 0 ? 1 : 0;
    }
    m_ur_len_[i] = 0;
    m_krow_[nr++] = {
        .start = end,
        .len = w - end,
        .cap = w - end + 4,
        .id = i,
        .floor = m_r_floor_[i],
    };
    end = w + 4;
  }
  assert(nr == nk);
  m_kr_end_ = end;
  for (Index r = 0; r < nk; ++r) {
    local[m_krow_[r].id] = r;
  }
  basis_lu_ensure(m_kc_idx_, 3 * nnz, headroom);
  basis_lu_ensure(m_kc_val_, 3 * nnz, headroom);
  for (Index c = 0; c < nk; ++c) {
    const KernelLine& k = m_kcol_[c];
    const Index b = m_b_start_[k.id] + m_uc_len_[k.id];
    for (Index t = 0; t < k.len; ++t) {
      m_kc_idx_[k.start + t] = local[m_b_idx_[b + t]];
      m_kc_val_[k.start + t] = m_b_val_[b + t];
    }
  }
  m_kc_end_ = nnz;
  // scratch of kernel_eliminate
  basis_lu_ensure(m_queue_, nk, headroom);
  basis_lu_ensure(m_tmp_idx_, nk, headroom);
  basis_lu_ensure(m_tmp_val_, nk, headroom);
  if (m_kw_.size() < nk) {
    basis_lu_ensure(m_kw_, nk, headroom);
  }
  std::fill_n(m_kw_.begin(), nk, 0.0);
  basis_lu_ensure(m_kseen_, nk, headroom);
  std::fill_n(m_kseen_.begin(), nk, 0);
  m_kstamp_ = 0;
  return nk;
}

Index BasisLu::kernel_find(const KernelLine& col, Index row) const noexcept
{
  for (Index q = col.start; q < col.start + col.len; ++q) {
    if (m_kc_idx_[q] == row) {
      return q;
    }
  }
  return -1;
}

double BasisLu::kernel_col_max(KernelLine& col) const noexcept
{
  if (col.max < 0.0) {
    double mx = 0.0;
    for (Index q = col.start; q < col.start + col.len; ++q) {
      mx = std::max(mx, std::abs(m_kc_val_[q]));
    }
    col.max = mx;
  }
  return col.max;
}

/// Moves a full kernel line to the end of the array, where it gets more
/// room; when the array is full, the live lines go to its front first.
void BasisLu::kernel_room(bool is_col, Index k)
{
  auto& lines = is_col ? m_kcol_ : m_krow_;
  auto& idx = is_col ? m_kc_idx_ : m_kr_idx_;
  Index& end = is_col ? m_kc_end_ : m_kr_end_;
  const Index len = lines[k].len;
  const Index cap = (2 * len) + 4;
  if (cap > idx.size() - end) {
    kernel_compact(is_col);
    basis_lu_ensure(idx, end + cap, m_opts_.storage_headroom);
    if (is_col) {
      basis_lu_ensure(m_kc_val_, end + cap, m_opts_.storage_headroom);
    }
  }
  KernelLine& line = lines[k];
  std::copy_n(idx.begin() + line.start, len, idx.begin() + end);
  if (is_col) {
    std::copy_n(m_kc_val_.begin() + line.start, len, m_kc_val_.begin() + end);
  }
  line.start = end;
  line.cap = cap;
  end += cap;
}

void BasisLu::kernel_compact(bool is_col)
{
  auto& lines = is_col ? m_kcol_ : m_krow_;
  auto& idx = is_col ? m_kc_idx_ : m_kr_idx_;
  // each live line gets its length + 4: that may exceed the old end (a
  // full line had no slack), so size the arrays for it first
  Index need = 0;
  for (Index k = 0; k < m_kn_; ++k) {
    need += lines[k].cap > 0 ? lines[k].len + 4 : 0;
  }
  basis_lu_ensure(m_kcopy_idx_, need, m_opts_.storage_headroom);
  basis_lu_ensure(idx, need, m_opts_.storage_headroom);
  if (is_col) {
    basis_lu_ensure(m_kcopy_val_, need, m_opts_.storage_headroom);
    basis_lu_ensure(m_kc_val_, need, m_opts_.storage_headroom);
  }
  Index p = 0;
  for (Index k = 0; k < m_kn_; ++k) {
    KernelLine& line = lines[k];
    if (line.cap <= 0) {
      continue;
    }
    std::copy_n(idx.begin() + line.start, line.len, m_kcopy_idx_.begin() + p);
    if (is_col) {
      std::copy_n(
          m_kc_val_.begin() + line.start, line.len, m_kcopy_val_.begin() + p);
    }
    line.start = p;
    line.cap = line.len + 4;
    p += line.cap;
  }
  std::copy_n(m_kcopy_idx_.begin(), p, idx.begin());
  if (is_col) {
    std::copy_n(m_kcopy_val_.begin(), p, m_kc_val_.begin());
  }
  (is_col ? m_kc_end_ : m_kr_end_) = p;
}

/// Files line k under its length (count buckets, doubly linked).
void BasisLu::bucket_insert(bool is_col, Index k) noexcept
{
  auto& lines = is_col ? m_kcol_ : m_krow_;
  auto& head = is_col ? m_bk_head_c_ : m_bk_head_r_;
  KernelLine& line = lines[k];
  const Index cnt = line.len;
  line.bucket = cnt;
  line.prev = -1;
  line.next = head[cnt];
  if (line.next >= 0) {
    lines[line.next].prev = k;
  }
  head[cnt] = k;
  m_bk_top_ = std::max(m_bk_top_, cnt);
}

/// Takes line k out of its bucket; nothing when it is in none (parked).
void BasisLu::bucket_remove(bool is_col, Index k) noexcept
{
  auto& lines = is_col ? m_kcol_ : m_krow_;
  KernelLine& line = lines[k];
  if (line.bucket < 0) {
    return;
  }
  if (line.prev >= 0) {
    lines[line.prev].next = line.next;
  } else {
    (is_col ? m_bk_head_c_ : m_bk_head_r_)[line.bucket] = line.next;
  }
  if (line.next >= 0) {
    lines[line.next].prev = line.prev;
  }
  line.bucket = -1;
}

bool BasisLu::markowitz_pick(Index& pr, Index& pc)
{
  const double u = m_opts_.pivot_threshold;
  const Index limit = std::max<Index>(1, m_opts_.search_limit);
  const bool park = m_opts_.park_rejected_rows;
  std::int64_t best = std::numeric_limits<std::int64_t>::max();
  double best_abs = 0.0;
  Index searched = 0;
  bool found = false;
  const auto consider = [&](Index r, Index c, double a, std::int64_t cost)
  {
    if (cost < best || (cost == best && a > best_abs)) {
      best = cost;
      best_abs = a;
      pr = r;
      pc = c;
      found = true;
    }
  };
  // a line none of whose entries is an acceptable pivot leaves its
  // bucket, so that later searches do not scan it again (Suhl and Suhl
  // 1990 keep such rows out of the search in the same way); a change of
  // the line brings it back, and so does a search that finds nothing
  const auto set_aside = [&](bool is_col, Index k)
  {
    bucket_remove(is_col, k);
    m_parked_list_.push_back(is_col ? k : -k - 1);
  };
  for (Index cnt = 1; cnt <= m_bk_top_; ++cnt) {
    const auto floor_cost = static_cast<std::int64_t>(cnt - 1) * (cnt - 1);
    const double u_row = cnt == 1 ? k_row_singleton_slack * u : u;
    for (Index c = m_bk_head_c_[cnt]; c >= 0;) {
      KernelLine& col = m_kcol_[c];
      const Index next = col.next;
      const double least = u * kernel_col_max(col);
      bool any = false;
      m_fwork_mk_ += 1 + col.len;
      for (Index q = col.start; q < col.start + col.len; ++q) {
        const double a = std::abs(m_kc_val_[q]);
        if (a < least) {
          continue;
        }
        const Index r = m_kc_idx_[q];
        const KernelLine& row = m_krow_[r];
        if (above_floor(a, row.floor, col.floor)) {
          any = true;
          consider(r, c, a, static_cast<std::int64_t>(row.len - 1) * (cnt - 1));
        }
      }
      if (!any && park) {
        set_aside(/*is_col=*/true, c);
      } else if (found && (++searched >= limit || best <= floor_cost)) {
        return true;
      }
      c = next;
    }
    for (Index r = m_bk_head_r_[cnt]; r >= 0;) {
      const KernelLine& row = m_krow_[r];
      const Index next = row.next;
      bool any = false;
      m_fwork_mk_ += 1 + row.len;
      for (Index t = row.start; t < row.start + row.len; ++t) {
        const Index c = m_kr_idx_[t];
        KernelLine& col = m_kcol_[c];
        m_fwork_mk_ += col.len;  // kernel_find
        const Index q = kernel_find(col, r);
        assert(q >= 0);
        const double a = std::abs(m_kc_val_[q]);
        if (a >= u_row * kernel_col_max(col)
            && above_floor(a, row.floor, col.floor))
        {
          any = true;
          consider(r, c, a, static_cast<std::int64_t>(cnt - 1) * (col.len - 1));
        }
      }
      if (!any && park) {
        set_aside(/*is_col=*/false, r);
      } else if (found && (++searched >= limit || best <= floor_cost)) {
        return true;
      }
      r = next;
    }
    if (found && best <= static_cast<std::int64_t>(cnt) * cnt) {
      return true;
    }
  }
  return found;
}

/// One step of the right-looking elimination, on the entry (pr, pc).
void BasisLu::kernel_eliminate(Index pr, Index pc, bool buckets)
{
  KernelLine& col_p = m_kcol_[pc];
  KernelLine& row_p = m_krow_[pr];
  const double piv = m_kc_val_[kernel_find(col_p, pr)];
  const Index gr = row_p.id;
  if (buckets) {
    bucket_remove(/*is_col=*/true, pc);
    bucket_remove(/*is_col=*/false, pr);
  }
  record_pivot(gr, col_p.id, piv);
  // L column: the other entries of column pc; pc leaves their rows.  It
  // is kept in kernel numbering too, and scattered in m_kw_.
  Index nl = 0;
  double lmax = 0.0;
  Index* const lrow = m_tmp_idx_.data();
  double* const lval = m_tmp_val_.data();
  double* const work = m_kw_.data();
  if (col_p.len > 1) {
    for (Index q = col_p.start; q < col_p.start + col_p.len; ++q) {
      const Index k = m_kc_idx_[q];
      if (k == pr) {
        continue;
      }
      KernelLine& row = m_krow_[k];
      Index at = row.start;
      while (m_kr_idx_[at] != pc) {
        ++at;
      }
      m_kr_idx_[at] = m_kr_idx_[row.start + --row.len];
      const double l = m_kc_val_[q] / piv;
      if (l == 0.0) {  // cancelled exactly: no elimination in this row
        if (buckets) {
          bucket_remove(/*is_col=*/false, k);
          bucket_insert(/*is_col=*/false, k);
        }
        continue;
      }
      lmax = std::max(lmax, std::abs(l));
      m_l_idx_.push_back(row.id);
      m_l_val_.push_back(l);
      lrow[nl] = k;
      lval[nl++] = l;
      work[k] = l;
    }
    close_l(gr);
  }
  col_p.len = 0;
  col_p.cap = 0;
  // U row: the other entries of row pr, each column updated by the L
  // column, fill appended.  The row is copied first when there may be
  // fill, which may compact the row storage and drop the done row pr.
  const Index rlen = row_p.len;
  const Index* slots = m_kr_idx_.data() + row_p.start;
  if (nl > 0) {
    std::copy_n(slots, rlen, m_queue_.data());
    slots = m_queue_.data();
  }
  row_p.len = 0;
  row_p.cap = 0;
  if (rlen > m_ur_idx_.size() - m_ur_end_) {
    basis_lu_ensure(m_ur_idx_, m_ur_end_ + rlen, m_opts_.storage_headroom);
    basis_lu_ensure(m_ur_val_, m_ur_end_ + rlen, m_opts_.storage_headroom);
  }
  Index* const ur_idx = m_ur_idx_.data();
  double* const ur_val = m_ur_val_.data();
  const Index ur_begin = m_ur_end_;
  Index ur_end = ur_begin;
  double umax = 0.0;
  m_fwork_ += static_cast<std::int64_t>(rlen) * (1 + nl);
  for (Index s = 0; s < rlen; ++s) {
    const Index c = slots[s];
    if (c == pc) {
      continue;
    }
    KernelLine& col = m_kcol_[c];
    m_fwork_ += col.len;
    Index* const idx = m_kc_idx_.data() + col.start;
    double* const val = m_kc_val_.data() + col.start;
    const Index len = col.len - 1;  // without row pr
    // The columns are short: whole passes without a branch in them cost
    // less than loops that stop at the entry they look for.
    Index at = 0;
    double mx = 0.0;
    if (nl <= 1) {
      // one row to eliminate (or none, k = -1): its entry and that of
      // row pr, and the largest of the others, in one pass
      const Index k = nl == 1 ? lrow[0] : -1;
      Index hit = -1;
      for (Index t = 0; t <= len; ++t) {
        const Index i = idx[t];
        const double a = std::abs(val[t]);
        at = i == pr ? t : at;
        hit = i == k ? t : hit;
        const double other = i == pr || i == k ? 0.0 : a;
        mx = other > mx ? other : mx;
      }
      const double uval = val[at];
      const double ua = std::abs(uval);
      if (k >= 0) {
        const double delta = lval[0] * uval;
        if (hit >= 0) {
          val[hit] -= delta;
          mx = std::max(mx, std::abs(val[hit]));
        }
        col.floor = std::max(col.floor, detail::k_pivot_roundoff * lmax * ua);
      }
      idx[at] = idx[len];
      val[at] = val[len];
      col.len = len;
      col.max = mx;
      ur_idx[ur_end] = col.id;
      ur_val[ur_end] = uval;
      const Index kept = uval != 0.0 ? 1 : 0;
      ur_end += kept;
      col.u_len += kept;
      umax = std::max(umax, ua);
      if (k >= 0 && hit < 0 && kept != 0) {
        const double v = -(lval[0] * uval);
        kernel_append(c, k, v);
        m_kcol_[c].max = std::max(mx, std::abs(v));
      }
    } else {
      Index hit = 0;
      for (Index t = 0; t <= len; ++t) {
        at = idx[t] == pr ? t : at;
        hit += work[idx[t]] != 0.0 ? 1 : 0;
      }
      const double uval = val[at];
      const double ua = std::abs(uval);
      idx[at] = idx[len];
      val[at] = val[len];
      col.len = len;
      if (uval == 0.0) {
        col.max = ua >= col.max ? -1.0 : col.max;
      } else {
        ur_idx[ur_end] = col.id;
        ur_val[ur_end++] = uval;
        ++col.u_len;
        umax = std::max(umax, ua);
        // what is subtracted in column c is at most lmax · |uval|, and in
        // a row k at most |l_k| · umax (below): the entry keeps the
        // rounding of the smaller of the two
        col.floor = std::max(col.floor, detail::k_pivot_roundoff * lmax * ua);
        for (Index t = 0; t < len; ++t) {
          const double v = val[t] - (work[idx[t]] * uval);
          const double a = std::abs(v);
          val[t] = v;
          mx = a > mx ? a : mx;
        }
        if (hit < nl) {
          mx = std::max(mx, kernel_fill(c, uval, nl));
        }
        m_kcol_[c].max = mx;
      }
    }
    if (buckets && m_kcol_[c].len != m_kcol_[c].bucket) {
      bucket_remove(/*is_col=*/true, c);
      bucket_insert(/*is_col=*/true, c);
    }
  }
  m_ur_start_[gr] = ur_begin;
  m_ur_len_[gr] = ur_end - ur_begin;
  m_ur_end_ = ur_end;
  for (Index e = 0; e < nl; ++e) {
    const Index k = lrow[e];
    work[k] = 0.0;
    KernelLine& row = m_krow_[k];
    row.floor = std::max(row.floor,
                         detail::k_pivot_roundoff * std::abs(lval[e]) * umax);
    if (buckets && row.len != row.bucket) {
      bucket_remove(/*is_col=*/false, k);
      bucket_insert(/*is_col=*/false, k);
    }
  }
}

/// A new entry of the kernel, at (row k, column c).
void BasisLu::kernel_append(Index c, Index k, double v)
{
  if (m_kcol_[c].len == m_kcol_[c].cap) {
    kernel_room(/*is_col=*/true, c);
  }
  KernelLine& col = m_kcol_[c];
  m_kc_idx_[col.start + col.len] = k;
  m_kc_val_[col.start + col.len++] = v;
  if (m_krow_[k].len == m_krow_[k].cap) {
    kernel_room(/*is_col=*/false, k);
  }
  KernelLine& row = m_krow_[k];
  m_kr_idx_[row.start + row.len++] = c;
}

/// The fill of column c in the step of the L column in m_tmp_*: its rows
/// that c does not hold yet.  Returns the largest magnitude added.
double BasisLu::kernel_fill(Index c, double uval, Index nl)
{
  const Index stamp = ++m_kstamp_;
  {
    const KernelLine& col = m_kcol_[c];
    for (Index q = col.start; q < col.start + col.len; ++q) {
      m_kseen_[m_kc_idx_[q]] = stamp;
    }
  }
  double mx = 0.0;
  for (Index e = 0; e < nl; ++e) {
    const Index k = m_tmp_idx_[e];
    if (m_kseen_[k] == stamp) {
      continue;
    }
    const double v = -m_tmp_val_[e] * uval;
    kernel_append(c, k, v);
    mx = std::max(mx, std::abs(v));
  }
  return mx;
}

/// The entries the kernel's columns got in its rows of U, added to those
/// they have in the rows of the singletons.
void BasisLu::kernel_close() noexcept
{
  for (Index c = 0; c < m_kn_; ++c) {
    m_uc_len_[m_kcol_[c].id] += m_kcol_[c].u_len;
  }
}

bool BasisLu::kernel_phase()
{
  const Index nk = m_m_ - m_np_;
  m_stats_.kernel_dim = nk;
  if (nk == 0) {
    return true;
  }
  kernel_load();
  basis_lu_assign(m_bk_head_c_, nk + 1, Index {-1});
  basis_lu_assign(m_bk_head_r_, nk + 1, Index {-1});
  m_bk_top_ = 0;
  for (Index k = 0; k < nk; ++k) {
    bucket_insert(/*is_col=*/true, k);
    bucket_insert(/*is_col=*/false, k);
  }
  m_parked_list_.clear();
  for (Index step = 0; step < nk; ++step) {
    Index pr = -1;
    Index pc = -1;
    bool picked = markowitz_pick(pr, pc);
    if (!picked && !m_parked_list_.empty()) {
      // the lines set aside back into the search, then once more
      for (const Index k : m_parked_list_) {
        const bool is_col = k >= 0;
        const Index at = is_col ? k : -k - 1;
        const KernelLine& line = is_col ? m_kcol_[at] : m_krow_[at];
        if (line.bucket < 0 && line.cap > 0) {
          bucket_insert(is_col, at);
        }
      }
      m_parked_list_.clear();
      picked = markowitz_pick(pr, pc);
    }
    if (!picked) {
      kernel_close();
      return false;
    }
    kernel_eliminate(pr, pc, /*buckets=*/true);
  }
  kernel_close();
  return true;
}

/// The kernel in the pivot order of m_seq_*, no Markowitz search: each
/// slot keeps its old pivot row when that row is active and its entry
/// passes the threshold test, else (unless `strict`) the active row of
/// fewest entries among those that pass (largest |a| on a tie).
bool BasisLu::kernel_in_order(bool strict)
{
  const Index m = m_m_;
  if (m_np_ == m) {
    return true;
  }
  // the kernel columns by their slot (m_mark_ ends up by row)
  const Index nk = kernel_load();
  basis_lu_ensure(m_slots_, m, m_opts_.storage_headroom);
  for (Index c = 0; c < nk; ++c) {
    m_slots_[m_kcol_[c].id] = c;
  }
  // An order made for another basis can fill the kernel without bound:
  // past four times the work of the last factor that chose its own pivots (and
  // a few passes over the kernel), choosing them again is cheaper.
  const std::int64_t most =
      (4 * m_fwork_ref_) + (8 * static_cast<std::int64_t>(m_kc_end_));
  const double u = m_opts_.pivot_threshold;
  for (Index t = 0; t < m; ++t) {
    const Index s = m_seq_slot_[t];
    if (m_col_done_[s] != 0) {
      continue;
    }
    const Index c = m_slots_[s];
    KernelLine& col = m_kcol_[c];
    const double least = u * kernel_col_max(col);
    const auto passes = [&](Index q)
    {
      const double a = std::abs(m_kc_val_[q]);
      const KernelLine& row = m_krow_[m_kc_idx_[q]];
      return a >= (row.len == 1 ? k_row_singleton_slack * least : least)
          && above_floor(a, row.floor, col.floor);
    };
    Index pr = -1;
    if (const Index r = m_seq_row_[t]; m_row_done_[r] == 0) {
      const Index q = kernel_find(col, m_mark_[r]);
      if (q >= 0 && passes(q)) {
        pr = m_mark_[r];
      }
    }
    if (pr < 0 && !strict) {
      Index best_len = std::numeric_limits<Index>::max();
      double best_abs = 0.0;
      for (Index q = col.start; q < col.start + col.len; ++q) {
        if (!passes(q)) {
          continue;
        }
        const Index k = m_kc_idx_[q];
        const double a = std::abs(m_kc_val_[q]);
        const Index len = m_krow_[k].len;
        if (len < best_len || (len == best_len && a > best_abs)) {
          best_len = len;
          best_abs = a;
          pr = k;
        }
      }
      m_fwork_ += col.len;
    }
    if (pr < 0) {
      return false;  // no acceptable pivot left: a fresh factor decides
    }
    if (!strict && m_fwork_ > most) {
      return false;  // the order no longer fits the basis
    }
    kernel_eliminate(pr, c, /*buckets=*/false);
  }
  kernel_close();
  return true;
}

Expected<> BasisLu::refactor_in_order(const CscView& a,
                                      std::span<const Index> basic,
                                      bool square)
{
  // the current pivot sequence, the update moves included
  const Index m = m_m_;
  basis_lu_ensure(m_seq_row_, m, m_opts_.storage_headroom);
  basis_lu_ensure(m_seq_slot_, m, m_opts_.storage_headroom);
  Index k = 0;
  for (const Index r : m_order_) {
    if (r >= 0) {
      m_seq_row_[k] = r;
      m_seq_slot_[k] = m_pcol_[r];
      ++k;
    }
  }
  assert(k == m);
  // with `refactor_triangular`, the singletons of the new basis first,
  // wherever the old order had them; else the whole basis in that order
  const bool triangular = m_opts_.refactor_triangular;
  if (auto ok = gather(a, basic, square, /*split=*/triangular); !ok) {
    return ok;
  }
  factor_begin();
  if (triangular) {
    column_singletons();
  }
  active_lines();
  if (triangular) {
    row_singletons();
    m_stats_.kernel_dim = m - m_np_;
  }
  if (!kernel_in_order(/*strict=*/!triangular)) {
    ++m_stats_.refactor_fallbacks;
    return factor_new(a, basic, square);
  }
  ++m_stats_.refactors;
  finish_factor();
  return {};
}

void BasisLu::finish_factor()
{
  const Index m = m_m_;
  // close the last L column
  if (m_np_ > 0) {
    const Index prev = m_order_[m_np_ - 1];
    const Index l_end = m_l_idx_.size();
    if (l_end > m_l_start_.back()) {
      m_l_of_row_[prev] = m_l_prow_.push_back(prev);
      m_l_start_.push_back(l_end);
    }
  }
  // U rows: no slack yet (a row that grows moves to the end); U by
  // column, from the rows (the column counts were kept by record_u)
  basis_lu_size(m_uc_start_, m);
  basis_lu_size(m_uc_cap_, m);
  // the columns laid out in pivot order, the order of the dense sweeps
  // (last to first): their reads of U stream through memory instead of
  // jumping by slot
  Index p = 0;
  for (Index k = 0; k < m; ++k) {
    m_ur_cap_[k] = m_ur_len_[k];
  }
  for (Index q = 0; q < m_order_.size(); ++q) {
    const Index r = m_order_[q];
    if (r < 0) {
      continue;
    }
    const Index k = m_pcol_[r];
    m_uc_start_[k] = p;
    m_uc_cap_[k] = m_uc_len_[k];
    p += m_uc_len_[k];
    m_uc_len_[k] = 0;
  }
  const Index unnz = p;
  // twice the room: Forrest–Tomlin appends new columns / row entries
  basis_lu_ensure(m_uc_idx_, (2 * unnz) + m, m_opts_.storage_headroom);
  basis_lu_ensure(m_uc_val_, (2 * unnz) + m, m_opts_.storage_headroom);
  basis_lu_ensure(m_ur_idx_, m_ur_end_ + unnz + m, m_opts_.storage_headroom);
  basis_lu_ensure(m_ur_val_, m_ur_end_ + unnz + m, m_opts_.storage_headroom);
  m_uc_end_ = unnz;
  double umax = 0.0;
  for (Index i = 0; i < m; ++i) {
    const Index b = m_ur_start_[i];
    for (Index t = 0; t < m_ur_len_[i]; ++t) {
      const Index s = m_ur_idx_[b + t];
      const Index at = m_uc_start_[s] + m_uc_len_[s]++;
      const double u = m_ur_val_[b + t];
      m_uc_idx_[at] = i;
      m_uc_val_[at] = u;
      umax = std::max(umax, std::abs(u));
    }
  }
  // L by row: the pivot rows each row's multipliers feed (btran); the
  // counts at each row's own index, their running ends, then each row
  // filled from its end in decreasing L order (same order as before,
  // and each start lands in place)
  const Index nl = m_l_prow_.size();
  basis_lu_assign(m_lr_start_, m + 1, Index {0});
  const Index lnnz = m_l_idx_.size();
  for (Index q = 0; q < lnnz; ++q) {
    ++m_lr_start_[m_l_idx_[q]];
  }
  {
    Index end = 0;
    for (Index i = 0; i < m; ++i) {
      end += m_lr_start_[i];
      m_lr_start_[i] = end;
    }
    m_lr_start_[m] = lnnz;
  }
  basis_lu_ensure(m_lr_idx_, lnnz, m_opts_.storage_headroom);
  basis_lu_ensure(m_lr_val_, lnnz, m_opts_.storage_headroom);
  for (Index k = nl - 1; k >= 0; --k) {
    const Index r = m_l_prow_[k];
    for (Index q = m_l_start_[k + 1] - 1; q >= m_l_start_[k]; --q) {
      const Index at = --m_lr_start_[m_l_idx_[q]];
      m_lr_idx_[at] = r;
      m_lr_val_[at] = m_l_val_[q];
    }
  }
  // the pivots with work for the dense sweeps
  m_ucd_.clear();
  basis_lu_assign(m_ucd_of_slot_, m, Index {-1});
  m_ur_list_.clear();
  m_lr_list_.clear();
  for (Index q = 0; q < m_order_.size(); ++q) {
    const Index r = m_order_[q];
    if (r < 0) {
      continue;
    }
    const Index s = m_pcol_[r];
    if (m_uc_len_[s] > 0) {
      m_ucd_of_slot_[s] = static_cast<Index>(m_ucd_.size());
      m_ucd_.push_back({
          .row = r,
          .slot = s,
          .start = m_uc_start_[s],
          .len = m_uc_len_[s],
          .diag = m_diag_[r],
      });
    }
    if (m_ur_len_[r] > 0) {
      m_ur_list_.push_back(q);
    }
    if (m_lr_start_[r + 1] > m_lr_start_[r]) {
      m_lr_list_.push_back(r);
    }
  }
  m_ur_list_dirty_ = false;
  m_ur_list_.reserve(m);  // rebuilt inside a solve (build_ur_list)
  // the updates append one entry each: room for them, kept over factors
  m_ucd_.reserve(m_ucd_.size()
                 + static_cast<std::size_t>(std::min(m_opts_.update_limit, m)));
  m_stats_.work_u_cols = static_cast<Index>(m_ucd_.size());
  m_stats_.work_u_rows = m_ur_list_.size();
  m_stats_.work_l_rows = m_lr_list_.size();
  // update file empty; its room follows the longest file so far
  {
    const double h = m_opts_.storage_headroom;
    basis_lu_room(m_eta_idx_, m_eta_idx_.size(), h);
    basis_lu_room(m_eta_val_, m_eta_val_.size(), h);
    basis_lu_room(m_eta_start_, m_eta_start_.size(), h);
    basis_lu_room(m_eta_pivot_, m_eta_pivot_.size(), h);
    basis_lu_room(m_eta_alpha_, m_eta_alpha_.size(), h);
    basis_lu_room(m_l_idx_, m_l_idx_.size(), h);
    basis_lu_room(m_l_val_, m_l_val_.size(), h);
    basis_lu_room(m_l_start_, m_l_start_.size(), h);
    basis_lu_room(m_l_prow_, m_l_prow_.size(), h);
  }
  // the eta-column marks are set only at entries of the eta file
  if (m_eta_col_.size() == m) {
    for (const Index i : m_eta_idx_) {
      m_eta_col_[i] = 0;
    }
  } else {
    basis_lu_assign(m_eta_col_, m, std::uint8_t {0});
  }
  m_eta_start_.clear();
  m_eta_start_.push_back(0);
  m_eta_pivot_.clear();
  m_eta_idx_.clear();
  m_eta_val_.clear();
  m_eta_alpha_.clear();
  m_lu_nnz_ = static_cast<std::int64_t>(lnnz) + unnz + m;
  // work estimate, in units of about 7 instructions (fitted to the
  // instruction counts of the refactors of 57 replayed simplex paths,
  // spread 6.0-7.7 per unit): a fixed part, per row (slack and singleton
  // detection, permutations), per entry of B, L and U (read, built,
  // transposed), per kernel row, and the kernel elimination and
  // Markowitz search counted where they run
  m_stats_.factor_work = 2200 + (40 * static_cast<std::int64_t>(m))
      + (6 * static_cast<std::int64_t>(m_b_start_[m]))
      + (40 * static_cast<std::int64_t>(lnnz))
      + (20 * static_cast<std::int64_t>(unnz))
      + (140 * static_cast<std::int64_t>(m_stats_.kernel_dim)) + (2 * m_fwork_)
      + m_fwork_mk_;
  m_stats_.solve_work_since_factor = 0;
  m_u_nnz_ = unnz;
  // statistics: pivot ratio and growth
  // (the diagonal range was kept by record_pivot)
  const double dmin = m_np_ > 0 ? m_dmin_ : 0.0;
  const double dmax = m_np_ > 0 ? m_dmax_ : 0.0;
  m_stats_.pivot_ratio = dmax > 0.0 ? dmin / dmax : 0.0;
  m_stats_.growth = m_b_max_ > 0.0 ? std::max(umax, dmax) / m_b_max_ : -1.0;
  m_drop_ = m_opts_.drop_in_solves ? m_opts_.drop_tolerance : 0.0;
  m_cancel_ = cancel_tolerance(m_opts_);
  // solve workspaces
  if (m_work_.size != m) {
    m_work_.resize(m);
  } else {
    m_work_.clear();
  }
  if (m_spike_.size != m) {
    m_spike_.resize(m);
  }
  // stamps run on over factors (next_stamp clears at wrap-around)
  if (m_visit_.size() != m) {
    basis_lu_assign(m_visit_, m, std::uint32_t {0});
    m_stamp_ = 0;
  }
  basis_lu_ensure(m_stack_, m, m_opts_.storage_headroom);
  basis_lu_ensure(m_stack_pos_, m, m_opts_.storage_headroom);
  basis_lu_ensure(m_topo_, m, m_opts_.storage_headroom);
  basis_lu_ensure(m_heap_, m, m_opts_.storage_headroom);
  // the update's row workspace: every entry it writes it zeroes again
  if (m_wk_.size() != m) {
    basis_lu_assign(m_wk_, m, 0.0);
  }
  m_factored_ = true;
}

std::int64_t BasisLu::l_nnz() const noexcept
{
  return m_l_idx_.size();
}

std::int64_t BasisLu::update_nnz() const noexcept
{
  return m_eta_idx_.size();
}

std::size_t BasisLu::memory_bytes() const noexcept
{
  std::size_t b = 0;
  const auto add = [&b](const auto& v)
  { b += v.capacity() * sizeof(*v.data()); };
  add(m_b_start_);
  add(m_b_idx_);
  add(m_b_val_);
  add(m_prow_);
  add(m_pcol_);
  add(m_diag_);
  add(m_order_);
  add(m_pos_);
  add(m_l_start_);
  add(m_l_idx_);
  add(m_l_prow_);
  add(m_l_val_);
  add(m_l_of_row_);
  add(m_lr_start_);
  add(m_lr_idx_);
  add(m_lr_val_);
  add(m_uc_start_);
  add(m_uc_len_);
  add(m_uc_cap_);
  add(m_uc_idx_);
  add(m_uc_val_);
  add(m_ucd_);
  add(m_ucd_of_slot_);
  add(m_ur_start_);
  add(m_ur_len_);
  add(m_ur_cap_);
  add(m_ur_idx_);
  add(m_ur_val_);
  add(m_eta_start_);
  add(m_eta_pivot_);
  add(m_eta_idx_);
  add(m_eta_val_);
  add(m_eta_alpha_);
  add(m_eta_tmp_idx_);
  add(m_eta_tmp_val_);
  add(m_dense_.index);
  add(m_dense_.array);
  add(m_row_done_);
  add(m_col_done_);
  add(m_rcount_);
  add(m_ccount_);
  add(m_queue_);
  add(m_slots_);
  add(m_rows_);
  add(m_kcol_);
  add(m_krow_);
  add(m_kw_);
  add(m_kseen_);
  add(m_kcopy_idx_);
  add(m_kcopy_val_);
  add(m_parked_list_);
  add(m_kc_idx_);
  add(m_kc_val_);
  add(m_kr_idx_);
  add(m_kc_max_);
  add(m_r_floor_);
  add(m_c_floor_);
  add(m_bk_head_c_);
  add(m_bk_head_r_);
  add(m_mark_);
  add(m_wk_);
  add(m_tmp_idx_);
  add(m_tmp_val_);
  add(m_seq_row_);
  add(m_seq_slot_);
  add(m_visit_);
  add(m_stack_);
  add(m_stack_pos_);
  add(m_topo_);
  add(m_heap_);
  add(m_work_.index);
  add(m_work_.array);
  add(m_spike_.index);
  add(m_spike_.array);
  return b;
}

}  // namespace gtlu
