// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      basis_lu.hpp
 * @brief     Simplex basis factorisation: Markowitz LU, hypersparse
 *            FTRAN / BTRAN and the Forrest–Tomlin update
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * `BasisLu` is the basis factorisation of a simplex method: the m x m
 * basis B (m columns of [A | I], "slots"), factored once (INVERT), then
 * kept current across basis changes by updates instead of refactors,
 * and solved with sparse right-hand sides:
 *
 * - `factor`: singleton (triangular) phase, then a Markowitz [1] search
 *   with threshold partial pivoting on the remaining kernel ("bump"), as
 *   described by Suhl and Suhl [2]: an LP basis is mostly triangular, so
 *   only the kernel needs a numerical pivot search.
 * - `ftran` (B x = a, a column, result by slot) and `btran` (B^T y = c,
 *   c by slot, result by row) on a `SparseVec`: each triangular factor
 *   visits only the pivots with a nonzero, taken in order from a bit
 *   set, so a sparse right-hand side costs time proportional to the
 *   flops (the aim of Gilbert and Peierls [3], who search the graph of
 *   the factor first); switched to the dense sweep per stage by the
 *   predicted density of the result, as in Hall and McKinnon [4].
 * - `update`: replaces the column of one slot by the entering column
 *   whose FTRAN the caller just made (`ftran(v, true)`).  Forrest–Tomlin
 *   [5]: the spike L^-1 a_q replaces the column of U, the row of the
 *   leaving pivot is eliminated by one row eta (the "R file") and the
 *   pivot moves to the end of the order.  The update checks its new
 *   pivot against the FTRAN pivot alpha_p (det B_new = alpha_p det B,
 *   the check of Koberstein's dual simplex [6]) and refuses an unstable
 *   one (`UpdateStatus::unstable`, factors left unchanged); after
 *   `update_limit` updates it asks for a refactor.  The product form
 *   (PFI, eta columns of B^-1 a_q; Dantzig and Orchard-Hays) is kept as
 *   the simpler baseline (`UpdateMethod::product_form`).
 * - `refactor`: a new factor that reuses the current pivot sequence
 *   (rows and slots, the update moves included) instead of searching.
 *   By default (`refactor_triangular`) the singleton phase runs as in
 *   `factor` and only the kernel follows the old order (its slots in the
 *   old order, each with its old row when that one passes the threshold
 *   test, else the active row of fewest entries that does): no
 *   Markowitz search.  It falls back to `factor` when a slot has no
 *   acceptable pivot.
 *
 * Written from the literature only:
 *  [1] H. M. Markowitz, The elimination form of the inverse and its
 *      application to linear programming, Management Sci. 3 (1957).
 *  [2] U. H. Suhl, L. M. Suhl, Computing sparse LU factorizations for
 *      large-scale linear programming bases, ORSA J. Comput. 2 (1990).
 *  [3] J. R. Gilbert, T. Peierls, Sparse partial pivoting in time
 *      proportional to arithmetic operations, SIAM J. Sci. Stat.
 *      Comput. 9 (1988).
 *  [4] J. A. J. Hall, K. I. M. McKinnon, Hyper-sparsity in the revised
 *      simplex method and how to exploit it, Comput. Optim. Appl. 32
 *      (2005).
 *  [5] J. J. H. Forrest, J. A. Tomlin, Updated triangular factors of the
 *      basis to maintain sparsity in the product form simplex method,
 *      Math. Programming 2 (1972).
 *  [6] A. Koberstein, The dual simplex method, techniques for a fast and
 *      stable implementation, PhD thesis, Paderborn (2005).
 *
 * Index spaces: a "row" is a row of B (0..m-1, the constraint), a "slot"
 * a column of B (0..m-1, the basis position).  `ftran` maps rows to
 * slots, `btran` slots to rows.
 *
 * Memory: every workspace is sized by the first `factor` and reused;
 * after it `ftran`, `btran` and `update` allocate nothing and `factor` /
 * `refactor` of a basis of similar size allocate nothing either (a
 * storage array grows only when a factor needs more room than any
 * before).  One `BasisLu` belongs to one thread at a time.  When an
 * allocation fails, `std::bad_alloc` leaves the call; a `factor`,
 * `refactor` or `update` that ends so drops the factors and the
 * workspaces (`factored()` false), and a later `factor` starts afresh.
 */

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include <gtlu/index_type.hpp>
#include <gtlu/index_vector.hpp>
#include <gtlu/sparse_lu.hpp>

namespace gtlu
{

/// A sparse vector of dimension `size`: the dense value array plus the
/// list of the positions that may be nonzero (the representation of a
/// simplex code's work vectors).  Invariant kept by the user and by the
/// solves: every i with array[i] != 0 is in index[0, count), each
/// position at most once.  `count` < 0 marks an unknown index list (a
/// dense vector): the solves then scan the array.
struct SparseVec
{
  Index size {0};
  Index count {0};
  IndexVector<Index> index {};
  IndexVector<double> array {};

  SparseVec() = default;
  explicit SparseVec(Index n) { resize(n); }

  /// Sizes the vector (all zero).  Allocates when n grows; if that
  /// fails, the vector is left with size 0.
  void resize(Index n);
  /// Zeroes the listed entries (all of them when the list is unknown or
  /// longer than size / 4).  No allocation.
  void clear() noexcept;
  /// Adds a nonzero at a position that is zero and not listed.
  void push(Index i, double v) noexcept
  {
    array[i] = v;
    index[count++] = i;
  }
  /// Rebuilds the index from the array (O(size)).
  void rebuild_index() noexcept;
  /// Drops |v| <= tol from the array and the list.
  void drop_small(double tol) noexcept;

  /// Caller storage handed in and out without copying (a simplex code's
  /// own work vectors, e.g. HiGHS's HVector index / array / count).
  struct Storage
  {
    std::vector<Index> index;
    std::vector<double> array;
    Index count {0};
  };
  /// Takes over `s` (moved in, O(1)): the dimension is array.size(); an
  /// index shorter than that is lengthened (the one allocation).  The
  /// struct's invariant must hold for the adopted content.
  void adopt(Storage&& s);
  /// Hands the storage back (moved out, O(1)) and leaves this vector
  /// empty (size 0).  After a solve they are the buffers handed
  /// in, with the solved vector.
  [[nodiscard]] Storage release() noexcept;
  [[nodiscard]] std::span<const Index> nonzeros() const noexcept
  {
    return {index.data(), static_cast<std::size_t>(count < 0 ? 0 : count)};
  }
};

/// A column-compressed view of a matrix (not owned): `n_cols + 1`
/// column pointers, row indices and values.  Row indices inside a
/// column need not be sorted; a row listed twice in a column is an error
/// (`Status::invalid`), not a sum.
struct CscView
{
  Index n_rows {0};
  Index n_cols {0};
  std::span<const Index> col_ptr {};
  std::span<const Index> row_idx {};
  std::span<const double> values {};
};

/// How `BasisLu::update` changes the factors.
enum class UpdateMethod : std::uint8_t
{
  forrest_tomlin,  ///< row eta on U, pivot moved to the end (default)
  product_form,  ///< eta column of B^-1 a_q appended (PFI baseline)
};

/// Per-solve choice between the dense and the hypersparse triangular
/// sweeps.
enum class SolveMode : std::uint8_t
{
  automatic,  ///< by the predicted density (Hall–McKinnon)
  dense,  ///< always the O(m + flops) sweep
  hypersparse,  ///< always by the queue of nonzeros (O(flops))
};

struct BasisLuOptions
{
  /// Kernel threshold u in (0, 1]: a pivot a_ij is acceptable when
  /// |a_ij| >= u · max_k |a_kj| over its active column.  0.1 bounds the
  /// multipliers by 10, the usual simplex choice.  A pivot alone in its
  /// row changes no other column, so its multipliers add nothing to the
  /// backward error of the factor: 0.01 u is enough there.
  double pivot_threshold {0.1};
  /// Relative floor of an acceptable pivot: |a_ij| > pivot_tolerance ·
  /// min(max |B(i, :)|, max |B(:, j)|), so that the decision does not
  /// depend on the units of B, its rows or its columns.  Besides, and
  /// whatever this option is, a pivot at c · eps times the terms that
  /// were subtracted to form it (`detail::k_pivot_roundoff`, as every
  /// other LU here) is what rounding left of a zero, and fails.  An
  /// update judges its new pivot in the same way, against the pivot row
  /// of U and the entering column.
  double pivot_tolerance {1e-11};
  /// `refactor`: true runs the triangular (singleton) phase of a fresh
  /// factor first and reuses the old pivot order only for the kernel
  /// (its slots in the old order, each with its old row when that one
  /// passes the threshold test); false eliminates the whole basis in the
  /// old order (no triangular phase), the original refactor.
  bool refactor_triangular {true};
  /// Markowitz search: rows / columns examined after the first
  /// acceptable pivot (Zlatev's limited search); >= 1.
  Index search_limit {4};
  /// Markowitz search: a row none of whose entries passes the threshold
  /// test leaves the search until its count changes (Suhl and Suhl
  /// 1990); false scans it again at every pivot.
  bool park_rejected_rows {true};
  /// When the kernel has no acceptable pivot (B singular): false = fail
  /// with `Status::singular` (`BasisLu::deficient_slots` /
  /// `deficient_rows` list the unpivoted ones); true = replace each
  /// unpivoted slot by the unit column of an unpivoted row, report them
  /// and succeed (a simplex then makes those logicals basic).
  bool replace_singular {false};
  UpdateMethod update {UpdateMethod::forrest_tomlin};
  /// Updates after which `update` returns `refactor_needed` (applied).
  Index update_limit {100};
  /// The update is unstable when its new pivot d differs from the FTRAN
  /// pivot alpha_p · d_old by more than this, relatively:
  /// |d − alpha_p · d_old| > tol · |d|.  The factors stay unchanged.
  /// A check of the pivot, not a bound on the error of the factors: on a
  /// basis whose rows differ by many orders of magnitude, Forrest-Tomlin
  /// updates can lose most digits without failing it.  Scale such a
  /// basis, or check the residual of a solve and call `factor`.
  double update_tolerance {1e-8};
  /// `refactor_needed` also when the update file (R etas / PF etas)
  /// holds more than `update_fill_limit` · nnz(L + U) entries.
  double update_fill_limit {1.0};
  /// Solve results with |x_i| <= drop_tolerance are dropped (0: only
  /// exact zeros).  Absolute, in the units of the result: the zero
  /// tolerance of a simplex code.  A basis or right-hand side whose
  /// results are that small by its units needs a smaller one.  Inside
  /// the solves a value z still to be divided by its pivot d is judged
  /// by the result it gives, z / d, and an entry of an updated U row by
  /// the pivot of that row.
  double drop_tolerance {1e-14};
  /// Cancellation test of the solves: an update x_i <- x_i - a · t whose
  /// result has |x_i| <= c · eps · |x_i before| (c = roundoff_drop, eps
  /// the double epsilon) left only the rounding error of two nearly
  /// equal terms, and x_i becomes 0: roundoff fill a simplex code would
  /// otherwise carry into PRICE and its updates.  The scale is the
  /// entry's own operands, never the vector's, so an entry small by the
  /// data (a badly scaled basis or right-hand side) is kept.  0 keeps
  /// only the absolute `drop_tolerance`.
  double roundoff_drop {1e3};
  /// Drop at that tolerance inside the triangular stages too, so that
  /// roundoff (values that cancel to ~1e-17) neither spreads fill nor
  /// costs flops (Koberstein 2005, sec. 6, zero tolerances of the
  /// solves); false drops at the end only.
  bool drop_in_solves {true};
  SolveMode solve_mode {SolveMode::automatic};
  /// `automatic`: the hypersparse sweep of a stage runs when the input
  /// density (count / m) is below this and the predicted output density
  /// too (Hall and McKinnon 2005).
  double hyper_density {0.3};
  /// A hypersparse stage that has visited more than this times m pivots
  /// goes on as the dense sweep.
  double hyper_budget {0.3};
  /// Work storage whose size follows the factor (B, kernel, L, U and
  /// their temporaries) is grown to this times the size the current
  /// factor needs, and written once, so the refactors of a basis whose
  /// fill grows a little reuse touched memory instead of reallocating
  /// and faulting in fresh pages; 1 sizes it exactly (growth then
  /// doubles).
  double storage_headroom {1.25};
  /// A solve or update given a vector of the wrong size (see `ftran`) is
  /// refused and counted in `BasisLuStats::size_mismatches`; with this
  /// set, debug builds (no NDEBUG) also assert.  Tests of the refusal
  /// clear it.
  bool assert_size_mismatch {true};
};

/// What `BasisLu::update` did.
enum class UpdateStatus : std::uint8_t
{
  ok,  ///< applied
  /// applied, and the update count or fill reached its limit: refactor
  /// before the next update
  refactor_needed,
  /// not applied: the new pivot failed the stability test (tiny, or off
  /// the FTRAN pivot); the factors are those of the old basis, the
  /// caller refactors the new one
  unstable,
  /// not applied: no saved FTRAN (`ftran(v, true)`), slot out of range,
  /// or no factor
  invalid,
};

[[nodiscard]] std::string_view update_status_name(UpdateStatus s) noexcept;

struct BasisLuStats
{
  std::int64_t factors {0};
  std::int64_t refactors {0};  ///< `refactor` calls that kept the order
  std::int64_t refactor_fallbacks {0};  ///< `refactor` that re-searched
  std::int64_t updates {0};
  std::int64_t unstable_updates {0};
  std::int64_t ftrans {0};
  std::int64_t btrans {0};
  /// Triangular stages run hypersparse / dense (L, U and their
  /// transposes counted separately).
  std::int64_t hyper_stages {0};
  std::int64_t dense_stages {0};
  std::int64_t hyper_bailouts {0};  ///< went on as a dense sweep
  std::int64_t eta_skips {0};  ///< FTRAN R stages skipped (no eta read)
  /// entries the cancellation test zeroed in the update-file stages (R
  /// and PF etas); the triangular sweeps do not count theirs (counting
  /// cost 7-10 % of the solve instructions)
  std::int64_t roundoff_drops {0};
  /// Dense stages by kind: L, U, U^T, L^T (FTRAN L, FTRAN U, BTRAN U,
  /// BTRAN L).
  std::array<std::int64_t, 4> dense_by_stage {};
  /// Factor entries applied (multiply-adds) by stage, L, U, U^T, L^T:
  /// with the instruction count, the cost per flop.
  std::array<std::int64_t, 4> flops_by_stage {};
  /// The last factor: pivots with a nonempty U column / U row, rows with
  /// a nonempty L row (the work of a dense sweep).
  Index work_u_cols {0};
  Index work_u_rows {0};
  Index work_l_rows {0};
  /// Pivots visited (all stages), and of the U / U^T stages the pivots
  /// visited and those whose result was kept: the gap is what became
  /// zero or small on the way.
  std::int64_t hyper_reach {0};
  /// Work estimates in one unit, about 7 instructions (for a simplex
  /// code's refactor clock, as HiGHS's synthetic ticks): the last factor
  /// or refactor (per row, per entry of B, L and U, per kernel row, the
  /// kernel elimination and Markowitz search); the last `ftran` /
  /// `btran` on a SparseVec (fixed part, pivots visited, sweep lengths,
  /// multiply-adds, result entries); the sum of the solves and updates
  /// (spike, eta entries, U edits, compaction) since the last factor.
  /// Calibrated on the instruction counts of replayed simplex paths: per
  /// unit 6.6-7.9 for factors, 5.8-9.7 for solves.
  std::int64_t factor_work {0};
  std::int64_t last_solve_work {0};
  std::int64_t solve_work_since_factor {0};
  std::int64_t solve_work {0};  ///< all solves (sum of last_solve_work)
  /// pivots visited by dense sweeps and eta entries read (all stages)
  std::int64_t sweep_work {0};
  std::int64_t hyper_reach_u {0};
  std::int64_t hyper_nonzero {0};
  Index kernel_dim {0};  ///< size of the last factor's kernel
  Index rank_deficiency {0};  ///< slots replaced (`replace_singular`)
  /// The last factor: min |d| / max |d| over the pivots, max |U| / max |B|.
  double pivot_ratio {-1.0};
  double growth {-1.0};
  /// The last update: |d − alpha_p · d_old| / |d| (−1 none).
  double last_update_error {-1.0};
  double max_update_error {0.0};
  /// Solves and updates refused for a vector of the wrong size: the
  /// vector was left unchanged, so the caller must not use it as a
  /// result (refactor, or solve with another factor).
  std::int64_t size_mismatches {0};
  /// Solves given a vector longer than m whose entries all lay below m
  /// (solved on the first m positions, the size left as it was).
  std::int64_t oversized_solves {0};
};

/// Number of density streams a BasisLu keeps (see `SolveHint`).
inline constexpr std::size_t max_density_streams = 4;

/// How a solve predicts the density of its stages (Hall and McKinnon
/// 2005).  A caller that solves several kinds of right-hand side (the
/// entering column, the DSE row, the BFRT column, the pivotal row...)
/// spoils one shared running average: the sparse kinds then take dense
/// sweeps and the dense ones hypersparse stages.
struct SolveHint
{
  /// Caller's predicted output density (fraction of m, as HiGHS'
  /// `expected_density`); >= 0 replaces the running averages.
  double expected_density {-1.0};
  /// Running-average stream of this kind of solve, in
  /// [0, max_density_streams); 0 is the shared default.
  std::size_t stream {0};
};

/// The basis factorisation.  See the file comment.
class BasisLu
{
public:
  BasisLu() = default;
  explicit BasisLu(BasisLuOptions opts)
      : m_opts_(opts)
      , m_update_(opts.update)
  {
  }

  [[nodiscard]] const BasisLuOptions& options() const noexcept
  {
    return m_opts_;
  }
  /// Changes the options (takes effect at the next call; the update
  /// method at the next factor when updates are live, since the solves
  /// read the update file of the method that wrote it).
  void set_options(const BasisLuOptions& opts)
  {
    m_opts_ = opts;
    if (m_n_updates_ == 0 && m_update_ != opts.update) {
      m_update_ = opts.update;
      m_spike_valid_ = false;  // saved for the other method
    }
    m_drop_ = opts.drop_in_solves ? opts.drop_tolerance : 0.0;
    m_cancel_ = cancel_tolerance(opts);
  }

  /// Factors B = the m x m matrix `b` (slot j = column j).  A malformed
  /// matrix (a row twice in a column included) is refused with
  /// `Status::invalid`, a NaN or Inf in B with `Status::invalid_value`
  /// (`Error::col` the slot).
  [[nodiscard]] Expected<> factor(const CscView& b);
  /// Factors B with column j = column `basic[j]` of [A | I]: basic[j] <
  /// a.n_cols a structural column, else the unit column e_i, i =
  /// basic[j] − a.n_cols (a logical).  m = a.n_rows = basic.size().
  [[nodiscard]] Expected<> factor(const CscView& a,
                                  std::span<const Index> basic);
  /// Refactors with the current pivot sequence (the update moves
  /// included); a pivot that fails the threshold test, or an order that
  /// costs over four times the last `factor`, makes it a `factor` (counted in
  /// `BasisLuStats::refactor_fallbacks`).
  [[nodiscard]] Expected<> refactor(const CscView& b);
  [[nodiscard]] Expected<> refactor(const CscView& a,
                                    std::span<const Index> basic);

  /// B x = v: v by row in, x by slot out (in place).  `save_spike`
  /// keeps what `update` needs to make the solved column the new column
  /// of some slot.
  ///
  /// Size: v.size == m, or v.size > m with every entry (the listed ones,
  /// or all when v.count < 0) below m: then the first m positions are
  /// solved and v.size stays.  Any other v is refused, never solved in
  /// part: v is left unchanged, `BasisLuStats::size_mismatches` counts
  /// it, and `last_solve_ok()` is false (debug builds assert, see
  /// `BasisLuOptions::assert_size_mismatch`).  The same holds for the
  /// dense overloads (the tail past m must be zero).
  ///
  /// Without a factor (none yet, or the last one failed) nothing is
  /// solved: v is left unchanged and `last_solve_ok()` is false.
  ///
  /// `hint` guides the hypersparse / dense switch of the stages (see
  /// `SolveHint`); the default keeps one running density average per
  /// stage shared by every solve.
  void ftran(SparseVec& v, bool save_spike = false, SolveHint hint = {});
  /// B^T y = v: v by slot in, y by row out (in place).
  void btran(SparseVec& v, SolveHint hint = {});
  /// Dense right-hand sides (dense sweeps; no index).
  void ftran(std::span<double> v);
  void btran(std::span<double> v);
  /// False when the last ftran / btran solved nothing: a vector of the
  /// wrong size, or no factor.
  [[nodiscard]] bool last_solve_ok() const noexcept { return m_last_solve_ok_; }

  /// Makes the entering column the column of `slot`.  `x` is the result
  /// of the last `ftran(x, true)` of that column, unchanged (x[slot] is
  /// the pivot alpha_p; the product form stores x itself).
  [[nodiscard]] UpdateStatus update(const SparseVec& x, Index slot);
  /// Forrest–Tomlin only: the entering column is `scale` times the
  /// column of the last `ftran(v, true)`, and `alpha` its pivot (the
  /// slot entry of its solve, as the caller has it).  The saved spike is
  /// scaled on use, so a column the caller rescaled (or solved in its
  /// own vector) needs no new FTRAN.  Product form: `invalid` (its eta
  /// is the whole solved column).
  [[nodiscard]] UpdateStatus update(Index slot,
                                    double alpha,
                                    double scale = 1.0);

  [[nodiscard]] Index dim() const noexcept { return m_m_; }
  [[nodiscard]] bool factored() const noexcept { return m_factored_; }
  [[nodiscard]] Index updates_since_factor() const noexcept
  {
    return m_n_updates_;
  }
  [[nodiscard]] const BasisLuStats& stats() const noexcept { return m_stats_; }
  /// nnz of L (off-diagonal), U (off-diagonal, current) and of the update
  /// file (R etas or PF etas).
  [[nodiscard]] std::int64_t l_nnz() const noexcept;
  [[nodiscard]] std::int64_t u_nnz() const noexcept { return m_u_nnz_; }
  [[nodiscard]] std::int64_t update_nnz() const noexcept;
  /// Slots / rows left unpivoted by the last factor (singular B), or
  /// replaced (`replace_singular`).
  [[nodiscard]] std::span<const Index> deficient_slots() const noexcept
  {
    return m_def_slots_;
  }
  [[nodiscard]] std::span<const Index> deficient_rows() const noexcept
  {
    return m_def_rows_;
  }
  /// The pivot row of `slot` (after updates).
  [[nodiscard]] Index pivot_row(Index slot) const noexcept
  {
    return m_prow_[slot];
  }
  /// Bytes held by the factors and the workspaces.
  [[nodiscard]] std::size_t memory_bytes() const noexcept;

private:
  // ---- factor ----
  /// Reads B by column and by row, the logicals pivoted at once
  /// (`split`).  An error (malformed `a`, or a value that is not finite)
  /// leaves the object without a factor.
  [[nodiscard]] Expected<> gather(const CscView& a,
                                  std::span<const Index> basic,
                                  bool square,
                                  bool split);
  [[nodiscard]] Error basis_fault(const CscView& a,
                                  std::span<const Index> basic,
                                  bool square);
  [[nodiscard]] Expected<> factor_new(const CscView& a,
                                      std::span<const Index> basic,
                                      bool square);
  [[nodiscard]] Expected<> refactor_in_order(const CscView& a,
                                             std::span<const Index> basic,
                                             bool square);
  void factor_begin();
  void column_singletons();
  void active_lines();
  void row_singletons();
  /// A row or column of the kernel: where its entries are, its place in
  /// the count buckets and its pivot floor.
  struct KernelLine
  {
    Index start {0};
    Index len {0};
    Index cap {0};  ///< room from `start` on; 0 once pivoted
    Index id {0};  ///< the row or slot of B
    Index bucket {-1};  ///< count it is filed under, −1 none
    Index prev {-1};
    Index next {-1};
    Index u_len {0};  ///< columns: entries in the kernel rows of U
    /// `pivot_tolerance` times the largest entry of the row / column in
    /// B, raised to c · eps times the largest product the elimination
    /// subtracted in it
    double floor {0.0};
    double max {-1.0};  ///< columns: largest magnitude, −1 stale
  };
  [[nodiscard]] bool kernel_phase();
  [[nodiscard]] bool kernel_in_order(bool strict);
  Index kernel_load();
  void kernel_close() noexcept;
  void kernel_eliminate(Index pr, Index pc, bool buckets);
  [[nodiscard]] double kernel_fill(Index c, double uval, Index nl);
  [[nodiscard]] Index kernel_find(const KernelLine& col,
                                  Index row) const noexcept;
  [[nodiscard]] double kernel_col_max(KernelLine& col) const noexcept;
  void kernel_append(Index c, Index k, double v);
  void kernel_room(bool is_col, Index k);
  void kernel_compact(bool is_col);
  /// Pivot test of an entry of magnitude `a` (> 0): above the floor of
  /// its row or of its column, i.e. above the smaller one.
  [[nodiscard]] static bool above_floor(double a,
                                        double row_floor,
                                        double col_floor) noexcept
  {
    return a > col_floor || a > row_floor;
  }
  void bucket_insert(bool is_col, Index k) noexcept;
  void bucket_remove(bool is_col, Index k) noexcept;
  [[nodiscard]] bool markowitz_pick(Index& pr, Index& pc);
  void record_pivot(Index row, Index slot, double d);
  void close_l(Index row);
  /// The recorded pivots, L and U to the pivot-ordered factors of the
  /// solves; nothing on a factor already finished.
  void finish_factor();
  /// Back to the state of a new object (options and statistics stay):
  /// after an exception, some workspaces are of the old size and some of
  /// the new one.
  void drop_factor() noexcept;

  // ---- solves ----
  [[nodiscard]] bool use_hyper(Index in_count, double& avg) const noexcept;
  // The queue of pivots a triangular stage has still to visit
  // (basis_lu_solve.cpp): what is kept of it, and the visits in order.
  void start_stage(double avg) noexcept;
  void note_stage(std::size_t stage) noexcept;
  void drop_queue(int queue) noexcept;
  void queue_mark(Index p) noexcept
  {
    if (m_level_ > 0) {
      const auto at = static_cast<std::uint32_t>(p);
      m_bits0_[static_cast<Index>(at >> 6U)] |= std::uint64_t {1} << (at & 63U);
      m_bits1_[static_cast<Index>(at >> 12U)] |= std::uint64_t {m_level_ > 1}
          << ((at >> 6U) & 63U);
    }
  }
  /// visited pivots after which a stage goes on as a dense sweep
  [[nodiscard]] Index sweep_from() const noexcept;
  template<class F>
  Index ascend(std::size_t stage, Index lo, Index hi, const F& f);
  template<class F>
  Index descend(std::size_t stage, Index hi, const F& f);
  void begin_hint(SolveHint hint) noexcept;
  void end_hint() noexcept;
  [[nodiscard]] bool tiny(double x) const noexcept
  {
    return std::abs(x) <= m_drop_;
  }
  /// The same for a value still to be divided by the pivot d: small
  /// itself, and so is z / d.
  [[nodiscard]] bool tiny_over(double z, double d) const noexcept
  {
    return tiny(z) && std::abs(z) <= m_drop_ * std::abs(d);
  }
  /// The right-hand side into the work vector, by pivot position, and
  /// its positions into the queue; `v` is left zero.
  void load(SparseVec& v, const IndexVector<Index>& position) noexcept;
  [[nodiscard]] bool l_tiny(double z, Index p) const noexcept;
  void ftran_l() noexcept;
  void ftran_r() noexcept;
  void save_the_spike();
  void ftran_u(SparseVec& v) noexcept;
  void ftran_pf(SparseVec& v) noexcept;
  void btran_pf(SparseVec& v) noexcept;
  void btran_u() noexcept;
  void btran_r() noexcept;
  void btran_l(SparseVec& v) noexcept;
  void finish_vec(SparseVec& v) noexcept;
  /// k = c · eps of the cancellation test (c = `roundoff_drop`, >= 0)
  [[nodiscard]] static double cancel_tolerance(
      const BasisLuOptions& opts) noexcept
  {
    return opts.roundoff_drop > 0.0
        ? opts.roundoff_drop * std::numeric_limits<double>::epsilon()
        : 0.0;
  }
  [[nodiscard]] std::int64_t solve_work_total() const noexcept;

  // ---- update ----
  void eliminate_row(Index o);
  [[nodiscard]] UpdateStatus update_ft(Index slot, double alpha, double scale);
  [[nodiscard]] UpdateStatus update_pf(const SparseVec& x, Index slot);
  [[nodiscard]] UpdateStatus update_done();
  [[nodiscard]] std::uint32_t next_stamp() noexcept;
  void push_new(SparseVec& v, Index i, double old) noexcept;
  [[nodiscard]] bool fits_size(const SparseVec& v) const noexcept;
  [[nodiscard]] bool fits_size(std::span<const double> v) const noexcept;
  void refuse_size() noexcept;
  void fit_in(const SparseVec& v);
  void fit_out(SparseVec& v);
  void ftran_m(SparseVec& v, bool save_spike, SolveHint hint);
  void btran_m(SparseVec& v, SolveHint hint);
  /// One pivot of U: its column (or its row) without the diagonal.
  struct UNode
  {
    double diag;
    Index start;
    Index len;
    Index cap;
    Index slot;
  };
  /// One pivot of L: its column (or its row), and the row it pivots.
  struct LNode
  {
    Index start;
    Index len;
    Index row;
  };
  void u_compact(IndexVector<UNode>& node,
                 IndexVector<Index>& idx,
                 IndexVector<double>& val,
                 Index& end);
  void u_room(IndexVector<UNode>& node,
              IndexVector<Index>& idx,
              IndexVector<double>& val,
              Index& end,
              Index cap);
  void u_row_grow(Index p);
  /// Makes room for `n` pivot positions in the solve workspaces.
  void size_positions(Index n);

  BasisLuOptions m_opts_ {};
  BasisLuStats m_stats_ {};

  // gathered B by column (m_b_start_[m]: its entries)
  IndexVector<Index> m_b_start_ {}, m_b_idx_ {};
  IndexVector<double> m_b_val_ {};

  // pivots: row <-> slot, diagonal by row, order of pivot rows
  IndexVector<Index> m_prow_ {}, m_pcol_ {};
  IndexVector<double> m_diag_ {};
  IndexVector<Index> m_order_ {};  ///< pivot rows by position, −1 dead
  IndexVector<Index> m_pos_ {};  ///< position of a pivot row in the factor
  IndexVector<Index> m_spos_ {};  ///< current position of a slot's pivot

  // The factors, indexed by pivot position throughout.  An update gives
  // the pivot it moves to the end of the order a new position; no other
  // position changes, and nothing refers to the old one any more except
  // L, which keeps the positions of the factor.

  // L: columns as recorded (m_l_start_ / m_l_prow_ by L column), and by
  // row for btran
  IndexVector<Index> m_l_start_ {}, m_l_idx_ {}, m_l_prow_ {};
  IndexVector<double> m_l_val_ {};
  IndexVector<LNode> m_lcol_ {}, m_lrow_ {};
  IndexVector<Index> m_lr_idx_ {};
  IndexVector<double> m_lr_val_ {};
  Index m_l_first_ {0};  ///< the pivots with an L column lie in
  Index m_l_last_ {0};  ///< [m_l_first_, m_l_last_)

  // U off-diagonal: by column and by row, with room
  IndexVector<UNode> m_ucol_ {}, m_urow_ {};
  IndexVector<Index> m_uc_len_ {};  ///< factor: U column counts by slot
  IndexVector<Index> m_uc_idx_ {};
  IndexVector<double> m_uc_val_ {};
  IndexVector<Index> m_ur_start_ {}, m_ur_len_ {};  ///< factor: by row
  IndexVector<Index> m_ur_idx_ {};
  IndexVector<double> m_ur_val_ {};

  // update file: R row etas (FT) or PF eta columns
  IndexVector<Index> m_eta_start_ {}, m_eta_pivot_ {};  ///< row (FT) / slot
  IndexVector<Index> m_eta_idx_ {};
  IndexVector<double> m_eta_val_ {};
  IndexVector<double> m_eta_alpha_ {};  ///< PF pivot
  /// positions some row eta reads, and the ones an update moved (with
  /// the position each went to), as bit sets like the queue: no common
  /// bit, nothing to do in the R stage of an FTRAN
  IndexVector<std::uint64_t> m_eta_bits0_ {}, m_eta_bits1_ {};
  IndexVector<std::uint64_t> m_moved_bits0_ {}, m_moved_bits1_ {};
  IndexVector<Index> m_moved_to_ {};
  /// the row etas that read a position, as a list from m_eta_head_ (valid
  /// where the bit above is set), one link per entry of the R file; and
  /// the updates an FTRAN has still to apply, as bits
  struct EtaRead
  {
    Index eta;
    Index next;
  };
  IndexVector<EtaRead> m_eta_reads_ {};
  IndexVector<Index> m_eta_head_ {};
  Index m_n_read_ {0};  ///< positions read by a row eta
  IndexVector<std::uint64_t> m_due_bits_ {};
  /// the U stage of the last BTRAN when its right-hand side was one slot
  /// (else m_row_slot_ is -1), until the factors change: by position, in
  /// order
  IndexVector<Index> m_row_idx_ {};
  IndexVector<double> m_row_val_ {};
  Index m_row_slot_ {-1};
  Index m_row_count_ {0};
  IndexVector<Index> m_eta_tmp_idx_ {};  ///< the eta being built
  IndexVector<double> m_eta_tmp_val_ {};

  // saved spike of ftran(v, true)
  SparseVec m_spike_ {};

  // factor workspaces
  IndexVector<std::uint8_t> m_row_done_ {}, m_col_done_ {};
  /// the slots of no logical, then those the column singletons left
  IndexVector<Index> m_slots_ {};
  IndexVector<Index> m_rows_ {};  ///< the rows the column singletons left
  IndexVector<Index> m_rcount_ {}, m_ccount_ {};  ///< active entries
  IndexVector<Index> m_queue_ {};
  IndexVector<double> m_kc_max_ {};  ///< largest active entry of a slot
  IndexVector<double> m_r_floor_ {}, m_c_floor_ {};  ///< see KernelLine
  // the kernel, in its own numbering
  IndexVector<KernelLine> m_kcol_ {}, m_krow_ {};
  IndexVector<Index> m_kc_idx_ {}, m_kr_idx_ {};
  IndexVector<double> m_kc_val_ {};
  IndexVector<Index> m_bk_head_c_ {}, m_bk_head_r_ {};  ///< by count
  /// kernel lines out of their count bucket: no entry was an acceptable
  /// pivot; back in when they change (column c, row r as −r − 1)
  IndexVector<Index> m_parked_list_ {};
  IndexVector<double> m_kw_ {};  ///< the L column of a step, scattered
  IndexVector<Index> m_kseen_ {};  ///< fill search: last stamp by row
  IndexVector<Index> m_kcopy_idx_ {};
  IndexVector<double> m_kcopy_val_ {};
  IndexVector<Index> m_mark_ {};  ///< row or slot -> kernel line
  IndexVector<double> m_wk_ {};
  IndexVector<Index> m_tmp_idx_ {};
  IndexVector<double> m_tmp_val_ {};
  IndexVector<Index> m_seq_row_ {}, m_seq_slot_ {};  ///< refactor order
  // recorded factor (built pivot by pivot)
  IndexVector<Index> m_def_slots_ {}, m_def_rows_ {};

  // solve workspaces, by pivot position; zero between the calls
  IndexVector<double> m_x_ {};  ///< the vector being solved
  /// The queue of the sparse stages: a bit per position that may be
  /// nonzero, and a bit per nonzero word of it.
  IndexVector<std::uint64_t> m_bits0_ {}, m_bits1_ {};
  SparseVec m_dense_ {};  ///< the dense-span solves
  IndexVector<std::uint32_t> m_visit_ {};
  IndexVector<Index> m_heap_ {};
  Index m_in_count_ {0};  ///< entries of the right-hand side
  /// what the queue holds of the nonzeros of m_x_: 2 both levels, 1 the
  /// positions only, 0 nothing
  int m_level_ {0};

  // scalars, grouped by size (no padding)
  std::array<double, 4> m_avg_ {};  ///< predicted density per stage
  /// per-stream copies of m_avg_ (stream 0 = the shared default)
  std::array<std::array<double, 4>, max_density_streams> m_avgs_ {};
  /// caller's predicted density of the current solve (< 0: none)
  double m_hint_ {-1.0};
  std::size_t m_stream_ {0};  ///< density stream of the current solve
  /// drop level inside the solves (`drop_in_solves`), set by the factor
  double m_drop_ {0.0};
  /// relative zero tolerance of the cancellation test (cancel_tolerance),
  /// set by the factor
  double m_cancel_ {0.0};
  std::int64_t m_fwork_ {0};  ///< kernel elimination work of the factor
  std::int64_t m_fwork_ref_ {0};  ///< m_fwork_ of the last fresh factor
  std::int64_t m_fwork_mk_ {0};  ///< its Markowitz search work
  /// work of the update in progress: the row eta's elimination, the
  /// U line edits and any compaction (update_ft, u_*_room)
  std::int64_t m_uwork_ {0};
  /// the last solve stage listed exactly the entries above the drop
  /// tolerance (no duplicates): finish_vec has nothing to do
  bool m_clean_ {false};
  double m_dmin_ {0.0};  ///< |diagonal| range of the factor (record_pivot)
  double m_dmax_ {0.0};
  double m_b_max_ {0.0};
  std::int64_t m_lu_nnz_ {0};
  std::int64_t m_u_nnz_ {0};  ///< U off-diagonal, kept by the updates
  Index m_m_ {0};
  Index m_n_updates_ {0};  ///< since the factor, all by `m_update_`
  Index m_uc_end_ {0};
  Index m_ur_end_ {0};
  Index m_kc_end_ {0};
  Index m_kr_end_ {0};
  Index m_np_ {0};  ///< pivots recorded
  Index m_n_slots_ {0};  ///< length of m_slots_
  Index m_n_rows_ {0};  ///< length of m_rows_
  Index m_queue_n_ {0};  ///< singletons found by the pass before
  Index m_kn_ {0};  ///< dimension of the kernel
  Index m_bk_top_ {0};  ///< no line has a larger count
  Index m_kstamp_ {0};
  std::uint32_t m_stamp_ {0};
  /// the update method of the current factors (`set_options` may ask
  /// for another one while its updates are live)
  UpdateMethod m_update_ {UpdateMethod::forrest_tomlin};
  bool m_factored_ {false};
  bool m_pushed_ {false};  ///< a solve listed a position (maybe twice)
  bool m_spike_valid_ {false};
  bool m_last_solve_ok_ {true};
  SparseVec m_fit_;  ///< size-m copy of a longer solve vector
};

}  // namespace gtlu
