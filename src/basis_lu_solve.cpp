// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      basis_lu_solve.cpp
 * @brief     BasisLu: hypersparse FTRAN / BTRAN, Forrest–Tomlin and
 *            product-form updates
 * @date      Mon Dec 14 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Operator form of the factors (basis_lu.cpp): B = L R^-1 U, so
 *
 *   FTRAN  x = B^-1 a   = U^-1 · R · L^-1 · a      (then the PF etas)
 *   BTRAN  y = B^-T c   = L^-T · R^T · U^-T · c    (PF etas first)
 *
 * with R = R_k ··· R_1, R_t = I − e_r eta_t^T the row eta of update t.
 *
 * The solves work by pivot position: the factors are relabelled so (see
 * finish_factor), and the work vector is indexed by it, so a sweep walks
 * memory in one direction.  An update gives the moved pivot a new
 * position at the end; the old one stays empty until the next factor.
 *
 * Each triangular stage (L, U, U^T, L^T) runs either as the dense sweep
 * over the pivots in order, O(pivots + flops), or hypersparse, visiting
 * only the nonzeros.  Which pivots those are is found on the way, with
 * no symbolic search beforehand (Gilbert and Peierls 1988 make one): the
 * pivots still to visit are a priority queue held as a set of bits by
 * position, with a second level of one bit per word.  A stage takes the
 * next position in order and queues the ones its column or row writes,
 * which all lie ahead: O(flops) and a scan of m / 4096 words.  Past
 * m / 256 visits only the first level is kept up, past `hyper_budget`
 * none.  The choice is made per stage as in Hall and McKinnon (Comput.
 * Optim. Appl. 32, 2005): hypersparse when the right-hand side is sparse
 * and the results of the stage have been sparse (a running average).
 * All ways do the same operations in the same order: same bits.
 *
 * The Forrest–Tomlin update (Math. Programming 2, 1972): with slot s
 * pivoted on row r, the spike L^-1 a_q (after the R etas) replaces
 * column s of U; row r's other entries lie right of the pivot, so they
 * are eliminated by the rows of U that pivot them, in pivot order (a
 * sparse U^T solve restricted to that row, driven by a heap of
 * positions), which gives the row eta and the new diagonal
 * d = spike_r − eta · spike; the pivot (r, s) moves to the end of the
 * order.  det B_new = alpha_p det B_old, so d must equal alpha_p · d_old
 * up to rounding: a relative mismatch above `update_tolerance`, a tiny
 * or non-finite d reject the update (Koberstein, PhD thesis 2005, uses
 * the same comparison to trigger a refactor).
 */

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

#include <gtlu/basis_lu.hpp>
#include <gtlu/sparse_lu_backend.hpp>

namespace gtlu
{

namespace
{

// the stages with a density prediction (index into m_avg_)
constexpr std::size_t stage_l = 0;
constexpr std::size_t stage_u = 1;
constexpr std::size_t stage_ut = 2;
constexpr std::size_t stage_lt = 3;

// work of a solve beyond its stages (solve_work_total): the fixed part
// and the result entries
constexpr std::int64_t solve_work_fixed = 100;
constexpr std::int64_t solve_work_result = 2;

/// x_i − a_i · t with the cancellation test: a result with |x_i| <=
/// k · |x_i before| is what is left of two nearly equal terms, the
/// rounding error of the larger one, so it becomes 0 (k = c · eps, the
/// relative zero tolerance of `roundoff_drop`).  The scale is the entry's
/// own operands, so an entry small by the data (a tiny right-hand side,
/// a badly scaled basis) is kept: no floor relative to the vector.  A NaN
/// stays.
[[nodiscard]] inline double basis_lu_cancel(double old,
                                            double now,
                                            double k) noexcept
{
  return std::abs(now) <= k * std::abs(old) ? 0.0 : now;
}

/// The same, counting a drop (the update-file stages: their entries are
/// few).
[[nodiscard]] inline double basis_lu_cancel(double old,
                                            double now,
                                            double k,
                                            std::int64_t& drops) noexcept
{
  const double kept = basis_lu_cancel(old, now, k);
  drops += static_cast<std::int64_t>(kept != now);
  return kept;
}

/// The queue of pivots a sparse triangular stage has still to visit: one
/// bit per pivot position (`b0`), one per word of `b0` (`b1`).
using Word = std::uint64_t;
constexpr int word_bits = 64;

/// The word of position i >= 0, its bit there, and the first position of
/// a word (the same from the words of b0 to those of b1).
[[nodiscard]] constexpr Index word_of(Index i) noexcept
{
  return static_cast<Index>(static_cast<std::uint32_t>(i) >> 6U);
}
[[nodiscard]] constexpr unsigned bit_no(Index i) noexcept
{
  return static_cast<std::uint32_t>(i) & 63U;
}
[[nodiscard]] constexpr Index word_start(Index w) noexcept
{
  return w * word_bits;
}
/// The words needed for n bits.
[[nodiscard]] constexpr Index words_for(Index n) noexcept
{
  return word_of(n + word_bits - 1);
}

/// The bit of position i in its word (a table: a shift by a variable
/// count is three operations on x86-64 without BMI2).
constexpr std::array<Word, 64> bit_of = []
{
  std::array<Word, 64> t {};
  for (std::size_t i = 0; i < t.size(); ++i) {
    t[i] = Word {1} << i;
  }
  return t;
}();
[[nodiscard]] inline Word basis_lu_bit(Index i) noexcept
{
  return bit_of[bit_no(i)];
}

/// How much of the queue a stage keeps: past some density the queue
/// costs more than the zeros it skips.
constexpr int queue_none = 0;  ///< a plain sweep over the positions
constexpr int queue_words = 1;  ///< b0 only, its words scanned in order
constexpr int queue_both = 2;  ///< b0 and b1
/// Two levels pay while fewer than 1 / 256 of the positions are visited:
/// beyond that a scan of the m / 64 words of b0 is cheaper than keeping
/// b1 up at every multiply-add.
constexpr Index two_level_share = 256;

template<int Queue>
inline void basis_lu_mark(Word* b0, Word* b1, Index i) noexcept
{
  if constexpr (Queue >= queue_words) {
    b0[word_of(i)] |= basis_lu_bit(i);
  }
  if constexpr (Queue >= queue_both) {
    b1[word_of(word_of(i))] |= basis_lu_bit(word_of(i));
  }
}

/// x_i -= a_i · t over one factor column / row, with the cancellation
/// test (raw pointers: the stores cannot alias the loop bounds), and
/// every position written queued (no test whether it was zero: that
/// branch is data dependent and mispredicts).  The drops are not counted
/// here: that cost 7-10 % of the solve instructions.
template<int Queue>
inline void basis_lu_axpy(double* x,
                          Word* b0,
                          Word* b1,
                          const Index* idx,
                          const double* val,
                          Index n,
                          double t,
                          double k) noexcept
{
  for (Index q = 0; q < n; ++q) {
    const Index i = idx[q];
    const double old = x[i];
    const double now = old - (val[q] * t);
    x[i] = basis_lu_cancel(old, now, k);
    basis_lu_mark<Queue>(b0, b1, i);
  }
}

/// Grows `v` to at least `n` elements, keeping its content: to the
/// larger of twice its size and `headroom` times `n`.
template<class T>
void basis_lu_solve_ensure(IndexVector<T>& v, Index n, double headroom)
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

/// The running density average of a stage (Hall–McKinnon's prediction).
void basis_lu_note_density(double& avg, Index count, Index m) noexcept
{
  const double d = m > 0 ? static_cast<double>(count) / m : 0.0;
  avg = (0.9 * avg) + (0.1 * d);
}

}  // namespace

std::uint32_t BasisLu::next_stamp() noexcept
{
  if (++m_stamp_ == 0) {
    std::ranges::fill(m_visit_, 0U);
    m_stamp_ = 1;
  }
  return m_stamp_;
}

void BasisLu::push_new(SparseVec& v, Index i, double old) noexcept
{
  // a position that was zero may be unlisted: list it (a duplicate is
  // harmless until finish_vec, which removes them)
  if (old == 0.0 && v.count >= 0) {
    m_pushed_ = true;
    if (v.count < v.index.size()) {
      v.index[v.count++] = i;
    } else {
      v.rebuild_index();
    }
  }
}

void BasisLu::begin_hint(SolveHint hint) noexcept
{
  m_hint_ = hint.expected_density;
  m_stream_ = std::min(hint.stream, max_density_streams - 1);
  if (m_stream_ != 0) {
    m_avgs_[0] = m_avg_;
    m_avg_ = m_avgs_[m_stream_];
  }
}

void BasisLu::end_hint() noexcept
{
  if (m_stream_ != 0) {
    m_avgs_[m_stream_] = m_avg_;
    m_avg_ = m_avgs_[0];
    m_stream_ = 0;
  }
  m_hint_ = -1.0;
}

void BasisLu::start_stage(double avg) noexcept
{
  // the queue the stage starts with: never more than the vector has now
  int want = queue_both;
  if (!use_hyper(m_in_count_, avg)) {
    want = queue_none;
  } else if (m_in_count_ > m_m_ / two_level_share) {
    want = queue_words;
  }
  drop_queue(std::min(want, m_level_));
}

void BasisLu::drop_queue(int queue) noexcept
{
  if (m_level_ >= queue_both && queue < queue_both) {
    std::ranges::fill(m_bits1_, Word {0});
  }
  if (m_level_ >= queue_words && queue < queue_words) {
    std::ranges::fill(m_bits0_, Word {0});
  }
  m_level_ = queue;
}

Index BasisLu::sweep_from() const noexcept
{
  return m_opts_.solve_mode == SolveMode::hypersparse
      ? std::numeric_limits<Index>::max()
      : static_cast<Index>(std::clamp(m_opts_.hyper_budget, 0.0, 1.0)
                           * static_cast<double>(m_m_));
}

template<class F>
Index BasisLu::ascend(std::size_t stage, Index lo, Index hi, const F& f)
{
  // the positions queued on the way lie above the one visited; the queue
  // is kept, since the next stage reads it too
  start_stage(m_avg_[stage]);
  note_stage(stage);
  Index visited = 0;
  if (lo >= hi) {
    return visited;
  }
  Word* b0 = m_bits0_.data();
  Word* b1 = m_bits1_.data();
  const Index w_end = word_of(hi - 1);
  Index w = word_of(lo);
  Word from = ~Word {0} << bit_no(lo);
  const auto drain = [&]<int Queue>(std::integral_constant<int, Queue>)
  {
    Word bits = b0[w] & from;
    while (bits != 0) {
      const int b = std::countr_zero(bits);
      f.template operator()<Queue>(word_start(w) + b);
      ++visited;
      bits = b0[w] & ~(basis_lu_bit(b) | (basis_lu_bit(b) - 1));
    }
    from = ~Word {0};
    ++w;
  };
  if (m_level_ == queue_both) {
    const Index room = m_m_ / two_level_share;
    while (w <= w_end) {
      if (visited > room) {
        drop_queue(queue_words);
        break;
      }
      Index j = word_of(w);
      Word m1 = b1[j] & (~Word {0} << bit_no(w));
      while (m1 == 0 && j < word_of(w_end)) {
        m1 = b1[++j];
      }
      if (m1 == 0) {
        return visited;
      }
      const Index next = word_start(j) + std::countr_zero(m1);
      if (next > w_end) {
        return visited;
      }
      if (next != w) {
        from = ~Word {0};
      }
      w = next;
      drain(std::integral_constant<int, queue_both> {});
    }
  }
  if (m_level_ == queue_words) {
    const Index room = sweep_from();
    while (w <= w_end) {
      if (visited > room) {
        ++m_stats_.hyper_bailouts;
        drop_queue(queue_none);
        break;
      }
      drain(std::integral_constant<int, queue_words> {});
    }
  }
  if (m_level_ == queue_none) {
    const double* x = m_x_.data();
    const Index p0 = std::max(lo, word_start(w));
    m_stats_.sweep_work += std::max(hi - p0, 0);
    for (Index p = p0; p < hi; ++p) {
      if (x[p] != 0.0) {
        f.template operator()<queue_none>(p);
        ++visited;
      }
    }
  }
  return visited;
}

template<class F>
Index BasisLu::descend(std::size_t stage, Index hi, const F& f)
{
  // the positions queued on the way lie below the one visited; the queue
  // is empty at the end
  start_stage(m_avg_[stage]);
  note_stage(stage);
  Index visited = 0;
  if (hi <= 0) {
    return visited;
  }
  Word* b0 = m_bits0_.data();
  Word* b1 = m_bits1_.data();
  Index w = word_of(hi - 1);
  const auto drain = [&]<int Queue>(std::integral_constant<int, Queue>)
  {
    Word bits = b0[w];
    while (bits != 0) {
      const int b = word_bits - 1 - std::countl_zero(bits);
      f.template operator()<Queue>(word_start(w) + b);
      ++visited;
      bits = b0[w] & (basis_lu_bit(b) - 1);
    }
    b0[w] = 0;
  };
  if (m_level_ == queue_both) {
    const Index room = m_m_ / two_level_share;
    for (Index j = m_bits1_.size() - 1; j >= 0 && visited <= room; --j) {
      while (b1[j] != 0) {
        const int k = word_bits - 1 - std::countl_zero(b1[j]);
        w = word_start(j) + k;
        drain(std::integral_constant<int, queue_both> {});
        b1[j] &= ~basis_lu_bit(k);
        --w;
        if (visited > room) {
          break;
        }
      }
    }
    if (visited <= room) {
      return visited;
    }
    drop_queue(queue_words);
  }
  if (m_level_ == queue_words) {
    const Index room = sweep_from();
    for (; w >= 0; --w) {
      if (visited > room) {
        ++m_stats_.hyper_bailouts;
        drop_queue(queue_none);
        break;
      }
      if (b0[w] != 0) {
        drain(std::integral_constant<int, queue_words> {});
      }
    }
  }
  if (m_level_ == queue_none) {
    const double* x = m_x_.data();
    const Index p1 = std::min(hi, word_start(w + 1));
    m_stats_.sweep_work += std::max(p1, 0);
    for (Index p = p1 - 1; p >= 0; --p) {
      if (x[p] != 0.0) {
        f.template operator()<queue_none>(p);
        ++visited;
      }
    }
  }
  return visited;
}

void BasisLu::note_stage(std::size_t stage) noexcept
{
  if (m_level_ == queue_none) {
    ++m_stats_.dense_stages;
    ++m_stats_.dense_by_stage[stage];
  } else {
    ++m_stats_.hyper_stages;
  }
}

bool BasisLu::use_hyper(Index in_count, double& avg) const noexcept
{
  switch (m_opts_.solve_mode) {
    case SolveMode::dense:
      return false;
    case SolveMode::hypersparse:
      return in_count >= 0;
    case SolveMode::automatic:
      break;
  }
  const double lim = m_opts_.hyper_density * m_m_;
  const double predicted = m_hint_ >= 0.0 ? m_hint_ : avg;
  return in_count >= 0 && in_count < lim && predicted * m_m_ < lim;
}

void BasisLu::finish_vec(SparseVec& v) noexcept
{
  if (m_clean_) {
    m_clean_ = false;  // the last stage listed exactly the kept entries
    return;
  }
  const double tol = m_opts_.drop_tolerance;
  if (v.count < 0) {
    v.drop_small(tol);
    return;
  }
  if (!m_pushed_) {
    // the list came from one sweep: no duplicates
    v.drop_small(tol);
    return;
  }
  // an update file listed positions: drop the small entries and the
  // positions listed twice
  m_pushed_ = false;
  const std::uint32_t st = next_stamp();
  Index c = 0;
  for (Index t = 0; t < v.count; ++t) {
    const Index i = v.index[t];
    const double a = v.array[i];
    if (a == 0.0 || m_visit_[i] == st) {
      continue;
    }
    if (std::abs(a) <= tol) {
      v.array[i] = 0.0;
      continue;
    }
    m_visit_[i] = st;
    v.index[c++] = i;
  }
  v.count = c;
}

std::int64_t BasisLu::solve_work_total() const noexcept
{
  // units of about 7 instructions, as factor_work (fitted to the solves
  // of 30 replayed simplex paths of 6 LPs, within 0.72-1.20 of the
  // count): a pivot visited, a position swept over or an eta entry read,
  // a multiply-add
  std::int64_t flops = 0;
  for (const auto f : m_stats_.flops_by_stage) {
    flops += f;
  }
  return ((9 * m_stats_.hyper_reach) + (4 * m_stats_.sweep_work) + (5 * flops))
      / 2;
}

// ------------------------------------------------------------------ FTRAN

void BasisLu::load(SparseVec& v, const IndexVector<Index>& position) noexcept
{
  double* x = m_x_.data();
  double* va = v.array.data();
  const Index* vi = v.index.data();
  const Index* pos = position.data();
  Word* b0 = m_bits0_.data();
  Word* b1 = m_bits1_.data();
  for (Index t = 0; t < v.count; ++t) {
    const Index i = vi[t];
    const double a = va[i];
    va[i] = 0.0;
    if (a != 0.0) {
      const Index p = pos[i];
      x[p] = a;
      basis_lu_mark<queue_both>(b0, b1, p);
    }
  }
  m_in_count_ = v.count;
  m_level_ = queue_both;
}

bool BasisLu::l_tiny(double z, Index p) const noexcept
{
  // a value still to be divided by its pivot (which an update may have
  // moved since the factor)
  return tiny(z)
      && tiny_over(z, m_ucol_[m_spos_[m_pcol_[m_lrow_[p].row]]].diag);
}

void BasisLu::ftran_l() noexcept
{
  if (m_l_first_ >= m_l_last_) {
    return;
  }
  double* x = m_x_.data();
  Word* b0 = m_bits0_.data();
  Word* b1 = m_bits1_.data();
  const LNode* node = m_lcol_.data();
  const Index* idx = m_l_idx_.data();
  const double* val = m_l_val_.data();
  const double k = m_cancel_;
  std::int64_t flops = 0;
  const Index visited =
      ascend(stage_l,
             m_l_first_,
             m_l_last_,
             [&]<int Queue>(Index p)
             {
               const double z = x[p];
               if (l_tiny(z, p)) {
                 x[p] = 0.0;  // roundoff: no fill from it
                 return;
               }
               const LNode& e = node[p];
               flops += e.len;
               basis_lu_axpy<Queue>(
                   x, b0, b1, idx + e.start, val + e.start, e.len, z, k);
             });
  m_stats_.hyper_reach += visited;
  m_stats_.flops_by_stage[stage_l] += flops;
  basis_lu_note_density(m_avg_[stage_l], std::max(visited, m_in_count_), m_m_);
}

void BasisLu::ftran_r() noexcept
{
  const Index ne = m_n_updates_;
  if (ne == 0) {
    return;
  }
  double* x = m_x_.data();
  const Index* start = m_eta_start_.data();
  const Index* idx = m_eta_idx_.data();
  const double* val = m_eta_val_.data();
  const Index* from = m_eta_pivot_.data();
  const Index base = m_order_.size() - ne;  // position of the first move
  // update t: the pivot's value moves, less what its row eta reads
  const auto apply = [&](Index t)
  {
    double dot = 0.0;
    for (Index q = start[t]; q < start[t + 1]; ++q) {
      dot += val[q] * x[idx[q]];
    }
    const double old = x[from[t]];
    if (old == 0.0 && dot == 0.0) {
      return false;
    }
    x[from[t]] = 0.0;
    x[base + t] =
        basis_lu_cancel(old, old - dot, m_cancel_, m_stats_.roundoff_drops);
    queue_mark(base + t);
    return x[base + t] != 0.0;
  };
  Index t0 = 0;
  if (m_level_ != queue_none) {
    // only the updates that move a nonzero or read one do anything: they
    // are found from the nonzeros (eta_reads) and taken in order from a
    // set of bits, until that costs a share of the plain pass
    const std::int64_t room = (m_eta_idx_.size() + ne) / 16;
    const Index nd = words_for(ne);
    Word* due = m_due_bits_.data();
    std::int64_t spent = 0;
    Index n_due = 0;
    const auto find = [&](Index p)
    {
      const Word bit = basis_lu_bit(p);
      if ((m_moved_bits0_[word_of(p)] & bit) != 0) {
        const Index t = m_moved_to_[p] - base;
        due[word_of(t)] |= basis_lu_bit(t);
        ++n_due;
      }
      if ((m_eta_bits0_[word_of(p)] & bit) != 0) {
        for (Index e = m_eta_head_[p]; e >= 0; e = m_eta_reads_[e].next) {
          const Index t = m_eta_reads_[e].eta;
          due[word_of(t)] |= basis_lu_bit(t);
          ++spent;
          ++n_due;
        }
      }
    };
    const Word* b0 = m_bits0_.data();
    // f(w, bits) for the queued positions an update moved or reads
    const auto hits = [&](const auto& f)
    {
      for (Index j = 0; j < m_bits1_.size(); ++j) {
        Word both = m_eta_bits1_[j] | m_moved_bits1_[j];
        if (m_level_ == queue_both) {
          both &= m_bits1_[j];
        }
        for (; both != 0; both &= both - 1) {
          const Index w = word_start(j) + std::countr_zero(both);
          f(w, b0[w] & (m_eta_bits0_[w] | m_moved_bits0_[w]));
        }
      }
    };
    // what they will take at least, by the mean readers of a position:
    // no list is walked when that is too much already
    std::int64_t n_hits = 0;
    hits([&](Index /*w*/, Word at) { n_hits += std::popcount(at); });
    const std::int64_t n_read = std::max<Index>(m_n_read_, 1);
    if (n_hits * (n_read + m_eta_idx_.size()) > room * n_read) {
      spent = room + 1;
    } else if (n_hits > 0) {
      hits(
          [&](Index w, Word at)
          {
            for (; at != 0; at &= at - 1) {
              const Index p = word_start(w) + std::countr_zero(at);
              if (x[p] != 0.0) {
                find(p);
              }
            }
          });
    }
    if (n_due == 0 && spent == 0) {
      ++m_stats_.eta_skips;
      return;
    }
    for (Index w = 0; w < nd && spent <= room; ++w) {
      while (due[w] != 0 && spent <= room) {
        const Index t = word_start(w) + std::countr_zero(due[w]);
        due[w] &= due[w] - 1;
        spent += 1 + start[t + 1] - start[t];
        if (apply(t)) {
          find(base + t);
        }
        t0 = t + 1;
      }
    }
    if (spent <= room) {
      m_stats_.sweep_work += spent;
      return;
    }
    std::fill_n(due, nd, Word {0});
  }
  m_stats_.sweep_work += m_eta_idx_.size() - start[t0] + ne - t0;
  for (Index t = t0; t < ne; ++t) {
    apply(t);
  }
}

void BasisLu::save_the_spike()
{
  m_spike_.clear();
  double* sa = m_spike_.array.data();
  Index* si = m_spike_.index.data();
  const double* x = m_x_.data();
  Index c = 0;
  const auto keep = [&](Index p)
  {
    const double a = x[p];
    if (a != 0.0) {
      sa[p] = a;
      si[c++] = p;
    }
  };
  const Word* b0 = m_bits0_.data();
  const auto keep_word = [&](Index w)
  {
    for (Word bits = b0[w]; bits != 0; bits &= bits - 1) {
      keep(word_start(w) + std::countr_zero(bits));
    }
  };
  if (m_level_ == queue_both) {
    for (Index j = 0; j < m_bits1_.size(); ++j) {
      for (Word m1 = m_bits1_[j]; m1 != 0; m1 &= m1 - 1) {
        keep_word(word_start(j) + std::countr_zero(m1));
      }
    }
  } else if (m_level_ == queue_words) {
    const Index n0 = words_for(m_order_.size());
    for (Index w = 0; w < n0; ++w) {
      keep_word(w);
    }
  } else {
    for (Index p = 0; p < m_order_.size(); ++p) {
      keep(p);
    }
  }
  m_spike_.count = c;
  m_spike_valid_ = true;
}

void BasisLu::ftran_u(SparseVec& v) noexcept
{
  double* x = m_x_.data();
  Word* b0 = m_bits0_.data();
  Word* b1 = m_bits1_.data();
  double* va = v.array.data();
  Index* vi = v.index.data();
  const UNode* node = m_ucol_.data();
  const Index* idx = m_uc_idx_.data();
  const double* val = m_uc_val_.data();
  const double k = m_cancel_;
  const double fin = m_opts_.drop_tolerance;
  std::int64_t flops = 0;
  Index c = 0;
  const Index visited =
      descend(stage_u,
              m_order_.size(),
              [&]<int Queue>(Index p)
              {
                const double z = x[p];
                x[p] = 0.0;
                const UNode& e = node[p];
                if (tiny_over(z, e.diag)) {
                  return;
                }
                const double xs = z / e.diag;
                if (std::abs(xs) > fin) {  // the final drop, done here
                  va[e.slot] = xs;
                  vi[c++] = e.slot;
                }
                flops += e.len;
                basis_lu_axpy<Queue>(
                    x, b0, b1, idx + e.start, val + e.start, e.len, xs, k);
              });
  m_stats_.hyper_reach += visited;
  m_stats_.hyper_reach_u += visited;
  m_stats_.hyper_nonzero += c;
  m_stats_.flops_by_stage[stage_u] += flops;
  v.count = c;
  m_pushed_ = false;  // the list has no duplicates
  m_clean_ = true;  // nor entries at the drop tolerance: no finish pass
  basis_lu_note_density(m_avg_[stage_u], c, m_m_);
}

void BasisLu::ftran_pf(SparseVec& v) noexcept
{
  const Index ne = m_eta_pivot_.size();
  m_stats_.sweep_work += m_eta_idx_.size() + ne;
  for (Index t = 0; t < ne; ++t) {
    const Index s = m_eta_pivot_[t];
    const double xs0 = v.array[s];
    if (tiny_over(xs0, m_eta_alpha_[t])) {
      v.array[s] = 0.0;
      continue;
    }
    const double xs = xs0 / m_eta_alpha_[t];
    v.array[s] = xs;
    for (Index q = m_eta_start_[t]; q < m_eta_start_[t + 1]; ++q) {
      const Index i = m_eta_idx_[q];
      const double old = v.array[i];
      v.array[i] = basis_lu_cancel(
          old, old - (m_eta_val_[q] * xs), m_cancel_, m_stats_.roundoff_drops);
      push_new(v, i, old);
    }
  }
}

bool BasisLu::fits_size(const SparseVec& v) const noexcept
{
  if (v.size == m_m_) {
    return true;
  }
  if (v.size < m_m_ || std::cmp_less(v.array.size(), v.size)) {
    return false;
  }
  if (v.count >= 0) {
    if (std::cmp_less(v.index.size(), v.count)) {
      return false;
    }
    for (Index t = 0; t < v.count; ++t) {
      if (v.index[t] < 0 || v.index[t] >= m_m_) {
        return false;
      }
    }
    return true;
  }
  for (Index i = m_m_; i < v.size; ++i) {
    if (v.array[i] != 0.0) {
      return false;
    }
  }
  return true;
}

bool BasisLu::fits_size(std::span<const double> v) const noexcept
{
  if (std::cmp_less(v.size(), m_m_)) {
    return false;
  }
  return std::ranges::all_of(v.subspan(static_cast<std::size_t>(m_m_)),
                             [](double x) { return x == 0.0; });
}

void BasisLu::fit_in(const SparseVec& v)
{
  if (m_fit_.size != m_m_) {
    m_fit_.resize(m_m_);
  }
  m_fit_.clear();
  if (v.count >= 0) {
    for (Index t = 0; t < v.count; ++t) {
      const Index i = v.index[t];
      if (v.array[i] != 0.0 && m_fit_.array[i] == 0.0) {
        m_fit_.push(i, v.array[i]);
      }
    }
  } else {
    for (Index i = 0; i < m_m_; ++i) {
      m_fit_.array[i] = v.array[i];
    }
    m_fit_.count = -1;
  }
}

void BasisLu::fit_out(SparseVec& v)
{
  if (v.count >= 0) {
    for (Index t = 0; t < v.count; ++t) {
      v.array[v.index[t]] = 0.0;
    }
  } else {
    for (Index i = 0; i < m_m_; ++i) {
      v.array[i] = 0.0;
    }
  }
  if (m_fit_.count >= 0) {
    for (Index t = 0; t < m_fit_.count; ++t) {
      const Index i = m_fit_.index[t];
      v.array[i] = m_fit_.array[i];
      v.index[t] = i;
    }
    v.count = m_fit_.count;
  } else {
    for (Index i = 0; i < m_m_; ++i) {
      v.array[i] = m_fit_.array[i];
    }
    v.count = -1;
  }
  m_fit_.clear();
}

void BasisLu::refuse_size() noexcept
{
  ++m_stats_.size_mismatches;
  m_last_solve_ok_ = false;
  assert(!m_opts_.assert_size_mismatch
         && "BasisLu: solve or update vector of the wrong size");
}

void BasisLu::ftran(SparseVec& v, bool save_spike, SolveHint hint)
{
  m_last_solve_ok_ = m_factored_;
  if (!m_factored_) {
    return;
  }
  if (v.size == m_m_) {
    ftran_m(v, save_spike, hint);
    return;
  }
  if (!fits_size(v)) {
    refuse_size();
    return;
  }
  // longer than m, entries below m: solve a copy of size m, then
  // write it back into v, whose storage and size stay
  ++m_stats_.oversized_solves;
  fit_in(v);
  ftran_m(m_fit_, save_spike, hint);
  fit_out(v);
}

void BasisLu::ftran_m(SparseVec& v, bool save_spike, SolveHint hint)
{
  begin_hint(hint);
  ++m_stats_.ftrans;
  const std::int64_t w0 = solve_work_total();
  m_pushed_ = false;
  m_clean_ = false;
  if (v.count < 0) {
    v.rebuild_index();
  }
  load(v, m_pos_);
  ftran_l();
  const bool ft = m_update_ == UpdateMethod::forrest_tomlin;
  if (ft) {
    ftran_r();
    if (save_spike) {
      save_the_spike();
    }
  }
  ftran_u(v);
  if (!ft) {
    m_clean_ = false;
    ftran_pf(v);
    m_spike_valid_ = save_spike || m_spike_valid_;
  }
  finish_vec(v);
  m_stats_.last_solve_work = solve_work_total() - w0 + solve_work_fixed
      + (solve_work_result * static_cast<std::int64_t>(v.count));
  m_stats_.solve_work_since_factor += m_stats_.last_solve_work;
  m_stats_.solve_work += m_stats_.last_solve_work;
  end_hint();
}

// ------------------------------------------------------------------ BTRAN

void BasisLu::btran_pf(SparseVec& v) noexcept
{
  m_stats_.sweep_work += m_eta_idx_.size() + m_eta_pivot_.size();
  for (Index t = m_eta_pivot_.size() - 1; t >= 0; --t) {
    const Index s = m_eta_pivot_[t];
    double dot = 0.0;
    for (Index q = m_eta_start_[t]; q < m_eta_start_[t + 1]; ++q) {
      dot += m_eta_val_[q] * v.array[m_eta_idx_[q]];
    }
    const double old = v.array[s];
    const double nv =
        basis_lu_cancel(old, old - dot, m_cancel_, m_stats_.roundoff_drops)
        / m_eta_alpha_[t];
    if (nv != old) {
      v.array[s] = nv;
      push_new(v, s, old);
    }
  }
}

void BasisLu::btran_u() noexcept
{
  double* x = m_x_.data();
  Word* b0 = m_bits0_.data();
  Word* b1 = m_bits1_.data();
  const UNode* node = m_urow_.data();
  const Index* idx = m_ur_idx_.data();
  const double* val = m_ur_val_.data();
  const double k = m_cancel_;
  // y of U^T y = e_o is the row eta of an update at o (update_ft): kept
  const bool keep = m_row_slot_ >= 0;
  Index* ri = m_row_idx_.data();
  double* rv = m_row_val_.data();
  std::int64_t flops = 0;
  Index c = 0;
  const Index visited =
      ascend(stage_ut,
             0,
             m_order_.size(),
             [&]<int Queue>(Index p)
             {
               const double z = x[p];
               const UNode& e = node[p];
               if (tiny_over(z, e.diag)) {
                 x[p] = 0.0;
                 return;
               }
               const double w = z / e.diag;
               if (keep) {
                 ri[c] = p;
                 rv[c] = w;
               }
               ++c;
               x[p] = w;
               flops += e.len;
               basis_lu_axpy<Queue>(
                   x, b0, b1, idx + e.start, val + e.start, e.len, w, k);
             });
  m_row_count_ = keep ? c : 0;
  m_stats_.hyper_reach += visited;
  m_stats_.hyper_reach_u += visited;
  m_stats_.hyper_nonzero += c;
  m_stats_.flops_by_stage[stage_ut] += flops;
  basis_lu_note_density(m_avg_[stage_ut], c, m_m_);
}

void BasisLu::btran_r() noexcept
{
  const Index ne = m_n_updates_;
  if (ne == 0) {
    return;
  }
  double* x = m_x_.data();
  Word* b0 = m_bits0_.data();
  const Index* start = m_eta_start_.data();
  const Index* idx = m_eta_idx_.data();
  const double* val = m_eta_val_.data();
  const Index base = m_order_.size() - ne;
  const auto apply = [&](Index p)
  {
    const double w = x[p];
    x[p] = 0.0;
    if (w == 0.0 || tiny(w)) {
      return;
    }
    const Index t = p - base;
    const Index to = m_eta_pivot_[t];
    x[to] = w;
    queue_mark(to);
    m_stats_.sweep_work += start[t + 1] - start[t];
    for (Index q = start[t]; q < start[t + 1]; ++q) {
      const Index i = idx[q];
      const double old = x[i];
      x[i] = basis_lu_cancel(
          old, old - (val[q] * w), m_cancel_, m_stats_.roundoff_drops);
      queue_mark(i);
    }
  };
  if (m_level_ == queue_none) {
    for (Index p = base + ne - 1; p >= base; --p) {
      apply(p);
    }
    return;
  }
  // only the moved pivots, the last positions, have a row eta; an eta
  // writes below its own position
  for (Index w = word_of(base + ne - 1); w >= word_of(base); --w) {
    const Word from =
        w == word_of(base) ? ~Word {0} << bit_no(base) : ~Word {0};
    Word bits = b0[w] & from;
    while (bits != 0) {
      const int b = word_bits - 1 - std::countl_zero(bits);
      apply(word_start(w) + b);
      bits = b0[w] & from & (basis_lu_bit(b) - 1);
    }
  }
}

void BasisLu::btran_l(SparseVec& v) noexcept
{
  double* x = m_x_.data();
  Word* b0 = m_bits0_.data();
  Word* b1 = m_bits1_.data();
  double* va = v.array.data();
  Index* vi = v.index.data();
  const LNode* node = m_lrow_.data();
  const Index* idx = m_lr_idx_.data();
  const double* val = m_lr_val_.data();
  const double k = m_cancel_;
  const double tol = m_drop_;
  const double fin = m_opts_.drop_tolerance;
  std::int64_t flops = 0;
  Index c = 0;
  // by rows of L, last pivot first: a row's value is final once the rows
  // pivoted after it are done, so it is handed over at once (the moved
  // positions past m are zero by now)
  const Index visited =
      descend(stage_lt,
              m_order_.size(),
              [&]<int Queue>(Index p)
              {
                const double z = x[p];
                x[p] = 0.0;
                if (std::abs(z) <= tol) {
                  return;
                }
                const LNode& e = node[p];
                if (std::abs(z) > fin) {
                  va[e.row] = z;
                  vi[c++] = e.row;
                }
                flops += e.len;
                basis_lu_axpy<Queue>(
                    x, b0, b1, idx + e.start, val + e.start, e.len, z, k);
              });
  m_stats_.hyper_reach += visited;
  m_stats_.flops_by_stage[stage_lt] += flops;
  v.count = c;
  m_pushed_ = false;
  m_clean_ = true;
  basis_lu_note_density(m_avg_[stage_lt], c, m_m_);
}

void BasisLu::btran(SparseVec& v, SolveHint hint)
{
  m_last_solve_ok_ = m_factored_;
  if (!m_factored_) {
    return;
  }
  if (v.size == m_m_) {
    btran_m(v, hint);
    return;
  }
  if (!fits_size(v)) {
    refuse_size();
    return;
  }
  // longer than m, entries below m: solve a copy of size m, then
  // write it back into v, whose storage and size stay
  ++m_stats_.oversized_solves;
  fit_in(v);
  btran_m(m_fit_, hint);
  fit_out(v);
}

void BasisLu::btran_m(SparseVec& v, SolveHint hint)
{
  begin_hint(hint);
  ++m_stats_.btrans;
  const std::int64_t w0 = solve_work_total();
  m_pushed_ = false;
  m_clean_ = false;
  if (v.count < 0) {
    v.rebuild_index();
  }
  const bool ft = m_update_ == UpdateMethod::forrest_tomlin;
  if (!ft) {
    btran_pf(v);
  }
  // a unit right-hand side, as for the leaving row: the row eta of an
  // update at its slot is -d_o times the result of the U stage, whose
  // drops are therefore judged after that factor too
  m_row_slot_ = ft && v.count == 1 ? v.index[0] : -1;
  const double drop = m_drop_;
  if (m_row_slot_ >= 0) {
    const double y = std::abs(v.array[m_row_slot_]);
    m_drop_ *= std::min(1.0, y)
        / std::max(1.0, std::abs(m_ucol_[m_spos_[m_row_slot_]].diag));
  }
  load(v, m_spos_);
  btran_u();
  m_drop_ = drop;
  if (ft) {
    btran_r();
  }
  btran_l(v);
  finish_vec(v);
  m_stats_.last_solve_work = solve_work_total() - w0 + solve_work_fixed
      + (solve_work_result * static_cast<std::int64_t>(v.count));
  m_stats_.solve_work_since_factor += m_stats_.last_solve_work;
  m_stats_.solve_work += m_stats_.last_solve_work;
  end_hint();
}

void BasisLu::ftran(std::span<double> v)
{
  m_last_solve_ok_ = m_factored_;
  if (!m_factored_) {
    return;
  }
  if (std::cmp_not_equal(v.size(), m_m_)) {
    if (!fits_size(v)) {
      refuse_size();
      return;
    }
    ++m_stats_.oversized_solves;
    v = v.first(static_cast<std::size_t>(m_m_));
  }
  if (m_dense_.size != m_m_) {
    m_dense_.resize(m_m_);
  }
  std::ranges::copy(v, m_dense_.array.begin());
  m_dense_.count = -1;
  const SolveMode keep = m_opts_.solve_mode;
  m_opts_.solve_mode = SolveMode::dense;
  ftran(m_dense_, /*save_spike=*/false);
  m_opts_.solve_mode = keep;
  std::ranges::copy(m_dense_.array, v.begin());
  m_dense_.clear();
}

void BasisLu::btran(std::span<double> v)
{
  m_last_solve_ok_ = m_factored_;
  if (!m_factored_) {
    return;
  }
  if (std::cmp_not_equal(v.size(), m_m_)) {
    if (!fits_size(v)) {
      refuse_size();
      return;
    }
    ++m_stats_.oversized_solves;
    v = v.first(static_cast<std::size_t>(m_m_));
  }
  if (m_dense_.size != m_m_) {
    m_dense_.resize(m_m_);
  }
  std::ranges::copy(v, m_dense_.array.begin());
  m_dense_.count = -1;
  const SolveMode keep = m_opts_.solve_mode;
  m_opts_.solve_mode = SolveMode::dense;
  btran(m_dense_);
  m_opts_.solve_mode = keep;
  std::ranges::copy(m_dense_.array, v.begin());
  m_dense_.clear();
}

// ------------------------------------------------------------------ update

UpdateStatus BasisLu::update(const SparseVec& x, Index slot)
try {
  if (m_factored_ && x.size != m_m_) {
    refuse_size();  // not applied: the caller refactors
    return UpdateStatus::invalid;
  }
  if (!m_factored_ || slot < 0 || slot >= m_m_) {
    return UpdateStatus::invalid;
  }
  const Index e0 = m_eta_idx_.size();
  m_uwork_ = 0;
  const UpdateStatus st = m_update_ == UpdateMethod::forrest_tomlin
      ? update_ft(slot, x.array[slot], 1.0)
      : update_pf(x, slot);
  // work: the spike read, the eta entries written, the U edits
  const std::int64_t w =
      (x.count < 0 ? m_m_ : x.count) + (m_eta_idx_.size() - e0) + 1 + m_uwork_;
  m_stats_.solve_work_since_factor += w;
  return st;
} catch (...) {
  drop_factor();
  throw;
}

UpdateStatus BasisLu::update_done()
{
  ++m_n_updates_;
  ++m_stats_.updates;
  m_spike_valid_ = false;
  m_row_slot_ = -1;
  const auto file = static_cast<double>(m_eta_idx_.size());
  if (m_n_updates_ >= m_opts_.update_limit
      || file > m_opts_.update_fill_limit * static_cast<double>(m_lu_nnz_))
  {
    return UpdateStatus::refactor_needed;
  }
  return UpdateStatus::ok;
}

UpdateStatus BasisLu::update_pf(const SparseVec& x, Index slot)
{
  const double alpha = x.array[slot];
  const Index e0 = m_eta_idx_.size();
  double xmax = std::abs(alpha);
  const auto add = [&](Index i)
  {
    const double a = x.array[i];
    if (i != slot && a != 0.0) {
      xmax = std::max(xmax, std::abs(a));
      m_eta_idx_.push_back(i);
      m_eta_val_.push_back(a);
    }
  };
  if (x.count < 0) {
    for (Index i = 0; i < m_m_; ++i) {
      add(i);
    }
  } else {
    for (Index t = 0; t < x.count; ++t) {
      add(x.index[t]);
    }
  }
  // the pivot against the column it belongs to
  if (!std::isfinite(alpha)
      || !(std::abs(alpha) > m_opts_.pivot_tolerance * xmax))
  {
    m_eta_idx_.resize(e0);
    m_eta_val_.resize(e0);
    ++m_stats_.unstable_updates;
    m_stats_.last_update_error = -1.0;
    return UpdateStatus::unstable;
  }
  m_eta_pivot_.push_back(slot);
  m_eta_alpha_.push_back(alpha);
  m_eta_start_.push_back(m_eta_idx_.size());
  m_stats_.last_update_error = 0.0;
  return update_done();
}

void BasisLu::u_compact(IndexVector<UNode>& node,
                        IndexVector<Index>& idx,
                        IndexVector<double>& val,
                        Index& end)
{
  // in pivot order, as finish_factor lays them out
  basis_lu_solve_ensure(m_tmp_idx_, end, m_opts_.storage_headroom);
  basis_lu_solve_ensure(m_tmp_val_, end, m_opts_.storage_headroom);
  Index p = 0;
  for (UNode& e : node) {
    std::copy_n(idx.data() + e.start, e.len, m_tmp_idx_.data() + p);
    std::copy_n(val.data() + e.start, e.len, m_tmp_val_.data() + p);
    e.start = p;
    e.cap = e.len;
    p += e.len;
  }
  std::copy_n(m_tmp_idx_.data(), p, idx.data());
  std::copy_n(m_tmp_val_.data(), p, val.data());
  end = p;
  m_uwork_ += m_m_ + (2 * static_cast<std::int64_t>(p));
}

void BasisLu::u_room(IndexVector<UNode>& node,
                     IndexVector<Index>& idx,
                     IndexVector<double>& val,
                     Index& end,
                     Index cap)
{
  if (end + cap > idx.size()) {
    u_compact(node, idx, val, end);
    if (end + cap > idx.size()) {
      basis_lu_solve_ensure(idx, end + cap, m_opts_.storage_headroom);
      basis_lu_solve_ensure(val, end + cap, m_opts_.storage_headroom);
    }
  }
}

void BasisLu::u_row_grow(Index p)
{
  const Index len = m_urow_[p].len;
  const Index cap = len + 1 + std::max<Index>(4, len / 2);
  u_room(m_urow_, m_ur_idx_, m_ur_val_, m_ur_end_, cap);
  UNode& e = m_urow_[p];
  std::copy_n(m_ur_idx_.data() + e.start, len, m_ur_idx_.data() + m_ur_end_);
  std::copy_n(m_ur_val_.data() + e.start, len, m_ur_val_.data() + m_ur_end_);
  m_uwork_ += len;
  e.start = m_ur_end_;
  e.cap = cap;
  m_ur_end_ += cap;
}

void BasisLu::size_positions(Index n)
{
  // whole words of the queue; x last: its size says that all are there
  if (n <= m_x_.size()) {
    return;
  }
  const Index n0 = words_for(n);
  const Index n1 = words_for(n0);
  m_bits0_.resize(word_start(n1), Word {0});
  m_bits1_.resize(n1, Word {0});
  m_eta_bits0_.resize(word_start(n1), Word {0});
  m_eta_bits1_.resize(n1, Word {0});
  m_moved_bits0_.resize(word_start(n1), Word {0});
  m_moved_bits1_.resize(n1, Word {0});
  m_moved_to_.resize(n);
  m_eta_head_.resize(n);
  m_row_idx_.resize(n);
  m_row_val_.resize(n);
  m_heap_.resize(n);
  m_wk_.resize(n, 0.0);
  if (m_visit_.size() < n) {
    m_visit_.resize(n, 0U);
  }
  m_spike_.index.resize(n);
  m_spike_.array.resize(n, 0.0);
  m_spike_.size = n;
  m_x_.resize(n, 0.0);
}

UpdateStatus BasisLu::update(Index slot, double alpha, double scale)
try {
  if (!m_factored_ || slot < 0 || slot >= m_m_
      || m_update_ != UpdateMethod::forrest_tomlin || !std::isfinite(scale)
      || scale == 0.0)
  {
    return UpdateStatus::invalid;
  }
  const Index e0 = m_eta_idx_.size();
  const Index spike = m_spike_.count;  // update_ft clears the spike
  m_uwork_ = 0;
  const UpdateStatus st = update_ft(slot, alpha, scale);
  // work: the spike read, the eta entries written, the U edits
  const std::int64_t w = spike + (m_eta_idx_.size() - e0) + 1 + m_uwork_;
  m_stats_.solve_work_since_factor += w;
  return st;
} catch (...) {
  drop_factor();
  throw;
}

void BasisLu::eliminate_row(Index o)
{
  // in pivot order (a heap of positions)
  const std::uint32_t st = next_stamp();
  Index hn = 0;
  const auto heap_push = [&](Index j)
  {
    ++m_uwork_;
    m_heap_[hn++] = j;
    std::push_heap(m_heap_.begin(), m_heap_.begin() + hn, std::greater<> {});
  };
  const UNode& row = m_urow_[o];
  for (Index t = 0; t < row.len; ++t) {
    const Index j = m_ur_idx_[row.start + t];
    m_wk_[j] = m_ur_val_[row.start + t];
    m_visit_[j] = st;
    heap_push(j);
  }
  while (hn > 0) {
    std::pop_heap(m_heap_.begin(), m_heap_.begin() + hn, std::greater<> {});
    const Index k = m_heap_[--hn];
    const double val = m_wk_[k];
    m_wk_[k] = 0.0;
    ++m_uwork_;
    if (val == 0.0) {
      continue;
    }
    const UNode& e = m_urow_[k];
    m_uwork_ += e.len;
    const double f = val / e.diag;
    m_eta_tmp_idx_.push_back(k);
    m_eta_tmp_val_.push_back(f);
    for (Index t = 0; t < e.len; ++t) {
      const Index j = m_ur_idx_[e.start + t];
      if (m_visit_[j] != st) {
        m_visit_[j] = st;
        heap_push(j);
      }
      m_wk_[j] -= f * m_ur_val_[e.start + t];
    }
  }
}

UpdateStatus BasisLu::update_ft(Index slot, double alpha, double scale)
{
  if (!m_spike_valid_) {
    return UpdateStatus::invalid;
  }
  const Index o = m_spos_[slot];  // the pivot's position, and its new one
  const Index at_end = m_order_.size();
  size_positions(at_end + 1);
  if (m_due_bits_.size() < words_for(m_n_updates_ + 1)) {
    m_due_bits_.resize(words_for(2 * (m_n_updates_ + 1)), Word {0});
  }
  const double d_old = m_urow_[o].diag;
  // 1. the row eta: row o eliminated right of its pivot, read-only on
  //    the factors.  A BTRAN of the leaving row on these factors has
  //    done it already
  m_eta_tmp_idx_.clear();
  m_eta_tmp_val_.clear();
  double row_max = std::abs(d_old);
  {
    const UNode& e = m_urow_[o];
    for (Index t = 0; t < e.len; ++t) {
      row_max = std::max(row_max, std::abs(m_ur_val_[e.start + t]));
    }
  }
  if (m_row_slot_ == slot && m_row_count_ > 0 && m_row_idx_[0] == o) {
    const double scale_row = -1.0 / m_row_val_[0];
    m_uwork_ += m_row_count_;
    for (Index t = 1; t < m_row_count_; ++t) {
      m_eta_tmp_idx_.push_back(m_row_idx_[t]);
      m_eta_tmp_val_.push_back(scale_row * m_row_val_[t]);
    }
  } else {
    eliminate_row(o);
  }
  // 2. the new diagonal and its check against the FTRAN pivot (the
  //    spike of the entering column is scale times the saved one)
  double d_new = m_spike_.array[o];
  double term_max = std::abs(d_new);
  for (Index t = 0; t < m_eta_tmp_idx_.size(); ++t) {
    const double term = m_eta_tmp_val_[t] * m_spike_.array[m_eta_tmp_idx_[t]];
    term_max = std::max(term_max, std::abs(term));
    d_new -= term;
  }
  d_new *= scale;
  // its floor, as in the factor: relative to the smaller of its row and
  // its column, and above the rounding of the terms it is the sum of
  double col_max = 0.0;
  for (Index t = 0; t < m_spike_.count; ++t) {
    col_max = std::max(col_max, std::abs(m_spike_.array[m_spike_.index[t]]));
  }
  const double floor = std::max(
      m_opts_.pivot_tolerance * std::min(row_max, std::abs(scale) * col_max),
      detail::k_pivot_roundoff * std::abs(scale) * term_max);
  const double expect = alpha * d_old;
  const double err = std::abs(d_new - expect)
      / std::max(std::abs(d_new), std::numeric_limits<double>::min());
  m_stats_.last_update_error = err;
  if (!std::isfinite(d_new) || !std::isfinite(err) || !(std::abs(d_new) > floor)
      || err > m_opts_.update_tolerance)
  {
    ++m_stats_.unstable_updates;
    return UpdateStatus::unstable;
  }
  m_stats_.max_update_error = std::max(m_stats_.max_update_error, err);
  // 3. remove the old column from the rows that hold it, and row o from
  //    the columns that hold it
  const auto unlink = [this](const UNode& line,
                             const IndexVector<Index>& line_idx,
                             IndexVector<UNode>& node,
                             IndexVector<Index>& idx,
                             IndexVector<double>& val,
                             Index what)
  {
    for (Index t = 0; t < line.len; ++t) {
      UNode& e = node[line_idx[line.start + t]];
      Index* i = idx.data() + e.start;
      double* a = val.data() + e.start;
      m_uwork_ += e.len;
      for (Index q = 0; q < e.len; ++q) {
        if (i[q] == what) {
          --e.len;
          i[q] = i[e.len];
          a[q] = a[e.len];
          break;
        }
      }
    }
    m_u_nnz_ -= line.len;
  };
  unlink(m_ucol_[o], m_uc_idx_, m_urow_, m_ur_idx_, m_ur_val_, o);
  unlink(m_urow_[o], m_ur_idx_, m_ucol_, m_uc_idx_, m_uc_val_, o);
  m_ucol_[o].len = 0;
  m_urow_[o].len = 0;
  // 4. the spike is the new column, its pivot last in the order
  const Index room = m_spike_.count;
  u_room(m_ucol_, m_uc_idx_, m_uc_val_, m_uc_end_, room);
  const double tol = m_opts_.drop_tolerance;
  Index end = m_uc_end_;
  for (Index t = 0; t < m_spike_.count; ++t) {
    const Index i = m_spike_.index[t];
    const double a = scale * m_spike_.array[i];
    // an entry of U row i ends up divided by the pivot of that row
    if (i == o || a == 0.0
        || (std::abs(a) <= tol
            && std::abs(a) <= tol * std::abs(m_urow_[i].diag)))
    {
      continue;
    }
    m_uc_idx_[end] = i;
    m_uc_val_[end] = a;
    ++end;
    if (m_urow_[i].len == m_urow_[i].cap) {
      u_row_grow(i);
    }
    UNode& e = m_urow_[i];
    const Index at = e.start + e.len++;
    m_ur_idx_[at] = at_end;
    m_ur_val_[at] = a;
  }
  const Index n = end - m_uc_end_;
  m_ucol_.push_back({
      .diag = d_new,
      .start = m_uc_end_,
      .len = n,
      .cap = n,
      .slot = slot,
  });
  m_urow_.push_back({
      .diag = d_new,
      .start = m_ur_end_,
      .len = 0,
      .cap = 0,
      .slot = slot,
  });
  m_uc_end_ = end;
  m_u_nnz_ += n;
  const Index r = m_prow_[slot];
  m_diag_[r] = d_new;
  m_order_[o] = -1;
  m_order_.push_back(r);
  m_spos_[slot] = at_end;
  // 5. the move (and its row eta) joins the R file
  const auto mark_eta = [this](Index p)
  { basis_lu_mark<queue_both>(m_eta_bits0_.data(), m_eta_bits1_.data(), p); };
  basis_lu_mark<queue_both>(m_moved_bits0_.data(), m_moved_bits1_.data(), o);
  m_moved_to_[o] = at_end;
  for (Index t = 0; t < m_eta_tmp_idx_.size(); ++t) {
    const Index p = m_eta_tmp_idx_[t];
    const bool read = (m_eta_bits0_[word_of(p)] & basis_lu_bit(p)) != 0;
    m_eta_reads_.push_back({
        .eta = m_n_updates_,
        .next = read ? m_eta_head_[p] : -1,
    });
    m_eta_head_[p] = m_eta_idx_.size();
    m_n_read_ += read ? 0 : 1;
    m_eta_idx_.push_back(p);
    m_eta_val_.push_back(m_eta_tmp_val_[t]);
    mark_eta(p);
  }
  m_eta_pivot_.push_back(o);
  m_eta_start_.push_back(m_eta_idx_.size());
  m_spike_.clear();
  return update_done();
}

}  // namespace gtlu
