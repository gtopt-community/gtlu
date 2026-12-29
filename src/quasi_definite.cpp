// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      quasi_definite.cpp
 * @brief     Numeric factor and solve of the quasi-definite L D L^T
 * @date      Thu Dec 24 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Left-looking by panels: panel s is assembled from the reduced matrix,
 * takes L_d D_d L_d^T of every descendant d in the order of its update
 * list, and is then factored by the kernels.  With threads, the bundles of
 * whole subtrees are taken first, then the panels of the top in order; a
 * top panel waits for each descendant when its turn in the list comes, so
 * the order of the sums, and with it every bit, is that of one thread.
 * No wait can last for ever: a panel only waits for panels taken before
 * it, and a started task is never suspended (executor.hpp).
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include <gtlu/quasi_definite.hpp>

#include "quasi_definite_internal.hpp"

namespace gtlu::qd
{

namespace
{

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t) noexcept
{
  return std::chrono::duration<double>(Clock::now() - t).count();
}

constexpr std::size_t elim_chunk = 4096;

/// The scratch of one thread.
struct Scratch
{
  std::vector<Index> map {};  ///< factor row -> row of the panel
  std::vector<Index> rel {};  ///< the same for the rows of one update
  AlignedDoubles w {};  ///< D L^T of an update, k x n
  AlignedDoubles c {};  ///< an update before it is scattered
  AlignedDoubles work {};
  detail::qd::BlockStats stats {};
};

}  // namespace

struct Numeric::Impl
{
  SymbolicPtr symbolic;
  std::shared_ptr<Executor> executor {};
  AlignedDoubles l;
  std::span<const double> values {};  ///< of K, during a factor
  std::vector<double> elim_inv;  ///< per eliminated column, 1 / pivot
  std::vector<double> elim_val;  ///< their entries of A, packed
  std::vector<double> elim_div;  ///< the same over the pivot
  // per factor row, in pivot order inside each panel
  std::vector<double> d, d2, p, p2, mag, reg, sign, shift;
  std::vector<double> reg_row;  ///< regularisation per factor row
  std::vector<Index> perm;  ///< position in the panel -> its column
  std::vector<double> out_shift, out_pivot;  ///< per row of K
  std::vector<Scratch> scratch;
  std::vector<std::atomic<std::uint8_t>> done;
  // solve
  std::vector<double> x;  ///< m, then the accumulators of the bundles
  std::vector<AlignedDoubles> t;  ///< per thread
  AlignedDoubles parts;  ///< L21^T x of each block of rows
  const Panel* top_panel {nullptr};  ///< the one `solve_top` has open
  double* top_vector {nullptr};
  bool top_down {true};
  Stats stats {};
  bool ok {false};

  explicit Impl(SymbolicPtr s)
      : symbolic(std::move(s))
      , done(symbolic->data().panels.size())
  {
    const Symbolic::Data& a = data();
    l = aligned_doubles(a.l_size);
    elim_inv.resize(a.elim.size());
    elim_val.resize(a.elim_rows.size());
    elim_div.resize(a.elim_rows.size());
    for (auto* v : {&d, &d2, &p, &p2, &mag, &reg, &sign, &shift, &reg_row}) {
      v->resize(at(a.m));
    }
    perm.resize(at(a.m));
    out_shift.resize(at(a.n));
    out_pivot.resize(at(a.n));
    x.resize(at(a.m) + a.ext_rows.size());
    const auto threads = at(a.opts.max_threads);
    scratch.resize(threads);
    t.resize(threads);
    const std::int64_t np = a.opts.max_panel;
    for (std::size_t q = 0; q < threads; ++q) {
      scratch[q].map.assign(at(a.m), 0);
      scratch[q].rel.assign(at(a.max_below), 0);
      scratch[q].w = aligned_doubles(np * np);
      scratch[q].c = aligned_doubles((std::int64_t {a.max_below} + 8) * np);
      scratch[q].work = aligned_doubles(detail::qd::panel_work(np));
      t[q] = aligned_doubles(np + a.max_below);
    }
    parts = aligned_doubles(np * a.max_blocks);
  }

  [[nodiscard]] const Symbolic::Data& data() const noexcept
  {
    return symbolic->data();
  }

  [[nodiscard]] int tasks(bool large)
  {
    return task_count(data(), executor, large);
  }

  template<class F>
  void run(int count, F& fn)
  {
    run_tasks(executor.get(), count, fn);
  }

  void eliminate(std::span<const double> r, int count);
  void gather(const Panel& s, Scratch& sc);
  void apply(const Panel& s, const Update& u, Scratch& sc);
  void factor_one(Index index, Scratch& sc, bool wait);
  void forward_block(const Panel& s, const double* t, Index block, double* y);
  void backward_block(const Panel& s, double* t, Index block, double* y);
  void load_all(std::span<const double> b);
  void load_rows(const Panel& s, std::span<const double> b);
  void store_rows(const Panel& s, std::span<double> b) const;
  void solve_top(int task, int tasks, BlockTeam& team, std::span<double> b);
  template<class Split>
  void forward_one(const Panel& s, double* buf, const Split& split);
  template<class Split>
  void backward_one(const Panel& s, double* buf, const Split& split);
};

/// The eliminated columns: their pivots and their entries over them.
void Numeric::Impl::eliminate(std::span<const double> r, int count)
{
  const Symbolic::Data& a = data();
  for (Index i = 0; i < a.m; ++i) {
    reg_row[at(i)] = r.empty() ? 0.0 : r[at(a.origin[at(i)])];
  }
  std::atomic<std::size_t> next {0};
  const std::size_t n = a.elim.size();
  auto columns = [&](int task)
  {
    detail::qd::BlockStats& st = scratch[at(task)].stats;
    for (std::size_t from = next.fetch_add(elim_chunk); from < n;
         from = next.fetch_add(elim_chunk))
    {
      const std::size_t to = std::min(from + elim_chunk, n);
      for (std::size_t e = from; e < to; ++e) {
        const Index j = a.elim[e];
        const double g = r.empty() ? 0.0 : r[at(j)];
        double h = values[at(a.col_ptr[at(j)])] - g;
        out_shift[at(j)] = 0.0;
        if (!(h < 0.0) && std::isfinite(h)) {
          // no curvature and no regularisation, or the wrong sign
          const double size = std::max(h, g);
          const double nh = size > 0.0 ? -size : -1.0;
          ++st.replaced;
          out_shift[at(j)] = nh - h;
          st.max_shift = std::max(st.max_shift, h - nh);
          h = nh;
        }
        out_pivot[at(j)] = h;
        const double inv = 1.0 / h;
        elim_inv[e] = inv;
        ++st.negative;
        for (std::int64_t q = a.elim_ptr[e]; q < a.elim_ptr[e + 1]; ++q) {
          const double v = values[at(a.elim_slot[at(q)])];
          elim_val[at(q)] = v;
          elim_div[at(q)] = v * inv;
        }
      }
    }
  };
  run(n > elim_chunk ? count : 1, columns);
}

/// The panel's own entries of the reduced matrix, and the row map.
void Numeric::Impl::gather(const Panel& s, Scratch& sc)
{
  const Symbolic::Data& a = data();
  double* ls = l.get() + s.values;
  std::fill_n(ls, s.ld * s.width, 0.0);
  Index* map = sc.map.data();
  for (Index c = 0; c < s.width; ++c) {
    map[s.first + c] = c;
  }
  const Index* rows = a.rows.data() + s.rows;
  for (Index i = 0; i < s.below; ++i) {
    map[rows[i]] = s.width + i;
  }
  const double* div = elim_div.data();
  const double* val = elim_val.data();
  const Index* left = a.left.data();
  const Index* right = a.right.data();
  for (Index c = 0; c < s.width; ++c) {
    const Index j = s.first + c;
    double* lc = ls + (c * s.ld);
    for (std::int64_t q = a.kp[at(j)]; q < a.kp[at(j) + 1]; ++q) {
      const Index own = a.source[at(q)];
      double v = own < 0 ? 0.0 : values[at(own)];
      for (std::int64_t t = a.pp[at(q)]; t < a.pp[at(q) + 1]; ++t) {
        v -= div[left[t]] * val[right[t]];
      }
      lc[map[a.ki[at(q)]]] = v;
    }
    const double own = a.origin[at(j)] < a.n1 ? -1.0 : 1.0;
    sign[at(j)] = own;
    mag[at(j)] = std::fabs(lc[c]);
    reg[at(j)] = reg_row[at(j)];
    perm[at(j)] = c;
  }
}

/// panel -= L_d D_d L_d^T, d = u.source, on the rows from u.first on.
void Numeric::Impl::apply(const Panel& s, const Update& u, Scratch& sc)
{
  const Symbolic::Data& a = data();
  const Panel& f = a.panels[at(u.source)];
  const Index w = f.width;
  const Index n = u.last - u.first;
  const Index m = f.below - u.first;
  const double* lf = l.get() + f.values + w + u.first;
  const Index* rows = a.rows.data() + f.rows + u.first;
  const Index* map = sc.map.data();
  double* ls = l.get() + s.values;
  double* ms = mag.data() + s.first;
  const double* df = d.data() + f.first;
  const double* of = d2.data() + f.first;
  if (w == 1) {
    for (Index j = 0; j < n; ++j) {
      const Index c = map[rows[j]];
      const double t = df[0] * lf[j];
      double* lc = ls + (c * s.ld);
      ms[c] += std::fabs(lf[j] * t);
      for (Index i = j; i < m; ++i) {
        lc[map[rows[i]]] -= lf[i] * t;
      }
    }
    return;
  }
  Index* rel = sc.rel.data();
  for (Index i = 0; i < m; ++i) {
    rel[i] = map[rows[i]];
  }
  double* wt = sc.w.get();
  for (Index j = 0; j < n; ++j) {
    double* wj = wt + (std::int64_t {j} * w);
    double g = 0.0;
    for (Index q = 0; q < w; ++q) {
      const double v = lf[j + (q * f.ld)];
      if (of[q] != 0.0) {
        const double v2 = lf[j + ((q + 1) * f.ld)];
        wj[q] = (df[q] * v) + (of[q] * v2);
        wj[q + 1] = (of[q] * v) + (df[q + 1] * v2);
        g += std::fabs(wj[q] * v) + std::fabs(wj[q + 1] * v2);
        ++q;
        continue;
      }
      wj[q] = df[q] * v;
      g += std::fabs(wj[q] * v);
    }
    ms[rel[j]] += g;
  }
  const Index c0 = rel[0];
  if (rel[m - 1] - c0 == m - 1) {
    a.kernels->gemm_sub(
        m, n, w, lf, f.ld, wt, w, ls + c0 + (c0 * s.ld), s.ld, true);
    return;
  }
  double* c = sc.c.get();
  const std::int64_t lc = (std::int64_t {m} + 7) / 8 * 8;
  for (Index j = 0; j < n; ++j) {
    std::fill(
        c + (j * lc) + (std::int64_t {j / 24} * 24), c + ((j + 1) * lc), 0.0);
  }
  a.kernels->gemm_sub(m, n, w, lf, f.ld, wt, w, c, lc, true);
  for (Index j = 0; j < n; ++j) {
    double* to = ls + (rel[j] * s.ld);
    const double* from = c + (j * lc);
    for (Index i = j; i < m; ++i) {
      to[rel[i]] += from[i];
    }
  }
}

void Numeric::Impl::factor_one(Index index, Scratch& sc, bool wait)
{
  const Symbolic::Data& a = data();
  const Panel& s = a.panels[at(index)];
  gather(s, sc);
  for (std::int64_t q = a.update_ptr[at(index)];
       q < a.update_ptr[at(index) + 1];
       ++q)
  {
    const Update& u = a.updates[at(q)];
    if (wait) {
      wait_for(done[at(u.source)]);
    }
    apply(s, u, sc);
  }
  const auto f = at(s.first);
  const detail::qd::Block b {
      .w = s.width,
      .h = s.width + s.below,
      .a = l.get() + s.values,
      .ld = s.ld,
      .sign = sign.data() + f,
      .mag = mag.data() + f,
      .reg = reg.data() + f,
      .shift = shift.data() + f,
      .perm = perm.data() + f,
      .d = d.data() + f,
      .d2 = d2.data() + f,
      .p = p.data() + f,
      .p2 = p2.data() + f,
      .alpha = a.opts.pivoting && a.kept > 0 ? a.opts.pivot_threshold : 0.0,
  };
  a.kernels->factor_panel(b, sc.stats, sc.work.get());
  done[at(index)].store(1, std::memory_order_release);
}

/// x -= L21 t on one block of the rows below.
void Numeric::Impl::forward_block(const Panel& s,
                                  const double* t,
                                  Index block,
                                  double* y)
{
  const Symbolic::Data& a = data();
  const Index first = block * solve_block;
  const Index n =
      solve_blocks(s) == 1 ? s.below : std::min(solve_block, s.below - first);
  const Index* rows = a.solve_rows.data() + s.rows + first;
  a.kernels->mult(n, s.width, l.get() + s.values + s.width + first, s.ld, t, y);
  for (Index i = 0; i < n; ++i) {
    x[at(rows[i])] -= y[i];
  }
}

/// t -= L21^T x of one block of the rows below.
void Numeric::Impl::backward_block(const Panel& s,
                                   double* t,
                                   Index block,
                                   double* y)
{
  const Symbolic::Data& a = data();
  const Index first = block * solve_block;
  const Index n =
      solve_blocks(s) == 1 ? s.below : std::min(solve_block, s.below - first);
  const Index* rows = a.solve_rows.data() + s.rows + first;
  for (Index i = 0; i < n; ++i) {
    y[i] = x[at(rows[i])];
  }
  a.kernels->mult_t(
      n, s.width, l.get() + s.values + s.width + first, s.ld, y, t);
}

/// `split(s, t, forward)` runs every block of a panel that has several.
template<class Split>
void Numeric::Impl::forward_one(const Panel& s, double* buf, const Split& split)
{
  const Symbolic::Data& a = data();
  const double* ls = l.get() + s.values;
  double* xs = x.data() + s.first;
  if (s.width == 1) {
    const Index* rows = a.solve_rows.data() + s.rows;
    const double v = xs[0];
    for (Index i = 0; i < s.below; ++i) {
      x[at(rows[i])] -= ls[1 + i] * v;
    }
    return;
  }
  const Index* pm = perm.data() + s.first;
  for (Index c = 0; c < s.width; ++c) {
    buf[c] = xs[pm[c]];
  }
  a.kernels->lower(s.width, ls, s.ld, buf);
  if (solve_blocks(s) > 1) {
    split(s, buf, true);
  } else {
    forward_block(s, buf, 0, buf + s.width);
  }
  std::copy_n(buf, s.width, xs);
}

template<class Split>
void Numeric::Impl::backward_one(const Panel& s,
                                 double* buf,
                                 const Split& split)
{
  const Symbolic::Data& a = data();
  const double* ls = l.get() + s.values;
  double* xs = x.data() + s.first;
  const double* ps = p.data() + s.first;
  if (s.width == 1) {
    const Index* rows = a.solve_rows.data() + s.rows;
    double v = xs[0] * ps[0];
    for (Index i = 0; i < s.below; ++i) {
      v -= ls[1 + i] * x[at(rows[i])];
    }
    xs[0] = v;
    return;
  }
  const double* qs = p2.data() + s.first;
  for (Index c = 0; c < s.width; ++c) {
    if (qs[c] != 0.0) {
      buf[c] = (ps[c] * xs[c]) + (qs[c] * xs[c + 1]);
      buf[c + 1] = (qs[c] * xs[c]) + (ps[c + 1] * xs[c + 1]);
      ++c;
      continue;
    }
    buf[c] = ps[c] * xs[c];
  }
  if (const Index blocks = solve_blocks(s); blocks > 1) {
    split(s, buf, false);
    // the blocks in order: the same sum for any number of threads
    for (Index q = 0; q < blocks; ++q) {
      const double* part = parts.get() + (std::int64_t {q} * s.width);
      for (Index c = 0; c < s.width; ++c) {
        buf[c] += part[c];
      }
    }
  } else {
    backward_block(s, buf, 0, buf + s.width);
  }
  a.kernels->upper(s.width, ls, s.ld, buf);
  const Index* pm = perm.data() + s.first;
  for (Index c = 0; c < s.width; ++c) {
    xs[pm[c]] = buf[c];
  }
}

/// The right-hand side of the reduced system on the panel's columns: the
/// terms of `load_all` in the same order.
void Numeric::Impl::load_rows(const Panel& s, std::span<const double> b)
{
  const Symbolic::Data& a = data();
  for (Index i = s.first; i < s.first + s.width; ++i) {
    double v = b[at(a.origin[at(i)])];
    for (std::int64_t q = a.by_row_ptr[at(i)]; q < a.by_row_ptr[at(i) + 1]; ++q)
    {
      v -= elim_div[at(a.by_row[at(q)])] * b[at(a.by_row_col[at(q)])];
    }
    x[at(i)] = v;
  }
}

/// `load_rows` for every panel, by columns: faster on one thread.
void Numeric::Impl::load_all(std::span<const double> b)
{
  const Symbolic::Data& a = data();
  for (Index i = 0; i < a.m; ++i) {
    x[at(i)] = b[at(a.origin[at(i)])];
  }
  for (std::size_t e = 0; e < a.elim.size(); ++e) {
    const double v = b[at(a.elim[e])];
    for (std::int64_t q = a.elim_ptr[e]; q < a.elim_ptr[e + 1]; ++q) {
      x[at(a.elim_rows[at(q)])] -= elim_div[at(q)] * v;
    }
  }
}

void Numeric::Impl::store_rows(const Panel& s, std::span<double> b) const
{
  const Symbolic::Data& a = data();
  for (Index i = s.first; i < s.first + s.width; ++i) {
    b[at(a.origin[at(i)])] = x[at(i)];
  }
}

/// Down and up the panels above the bundles, task 0 leading.
void Numeric::Impl::solve_top(int task,
                              int tasks,
                              BlockTeam& team,
                              std::span<double> b)
{
  const Symbolic::Data& a = data();
  double* own = t[at(task)].get();
  // of the open panel: written by task 0 before it opens it
  const Panel*& open = top_panel;
  double*& vec = top_vector;
  bool& down = top_down;
  auto block = [&](Index q)
  {
    double* y = own + open->width;
    if (down) {
      forward_block(*open, vec, q, y);
      return;
    }
    double* part = parts.get() + (std::int64_t {q} * open->width);
    std::fill_n(part, open->width, 0.0);
    backward_block(*open, part, q, y);
  };
  if (task != 0) {
    team.help(block);
    return;
  }
  const auto split = [&](const Panel& s, double* v, bool forward)
  {
    open = &s;
    vec = v;
    down = forward;
    const Index n = solve_blocks(s);
    if (tasks > 1) {
      team.split(n, block);
      return;
    }
    for (Index q = 0; q < n; ++q) {
      block(q);
    }
  };
  if (tasks > 1) {
    for (const Index s : a.top) {
      load_rows(a.panels[at(s)], b);
    }
  }
  for (std::size_t e = 0; e < a.ext_rows.size(); ++e) {
    x[at(a.ext_rows[e])] += x[at(a.m) + e];
  }
  for (const Index s : a.top) {
    forward_one(a.panels[at(s)], own, split);
  }
  for (std::size_t s = a.top.size(); s-- > 0;) {
    backward_one(a.panels[at(a.top[s])], own, split);
  }
  team.close();
}

Numeric::Numeric(SymbolicPtr symbolic)
    : m_impl_(std::make_unique<Impl>(std::move(symbolic)))
{
}
Numeric::~Numeric() = default;
Numeric::Numeric(Numeric&&) noexcept = default;
Numeric& Numeric::operator=(Numeric&&) noexcept = default;

void Numeric::set_executor(std::shared_ptr<Executor> executor)
{
  m_impl_->executor = std::move(executor);
}

Expected<void> Numeric::factor(std::span<const double> values,
                               std::span<const double> reg)
{
  Impl& f = *m_impl_;
  const Symbolic::Data& a = f.data();
  f.ok = false;
  if (values.size() != a.row_idx.size()
      || (!reg.empty() && reg.size() != at(a.n)))
  {
    return qd_error(Status::invalid, "factor: wrong size");
  }
  const auto t0 = Clock::now();
  f.stats = {};
  f.values = values;
  for (Scratch& s : f.scratch) {
    s.stats = {};
  }
  f.eliminate(reg, f.tasks(a.flops > parallel_flops));
  factor_panels(a,
                f.executor,
                f.done,
                [&](Index s, int task, bool wait)
                { f.factor_one(s, f.scratch[at(task)], wait); });

  bool finite = std::ranges::all_of(f.elim_inv,
                                    [](double v) { return std::isfinite(v); });
  for (const Scratch& s : f.scratch) {
    finite = finite && s.stats.finite;
    f.stats.positive += s.stats.positive;
    f.stats.negative += s.stats.negative;
    f.stats.two_by_two += s.stats.two_by_two;
    f.stats.replaced += s.stats.replaced;
    f.stats.max_shift = std::max(f.stats.max_shift, s.stats.max_shift);
  }
  for (const Panel& s : a.panels) {
    for (Index c = 0; c < s.width; ++c) {
      const Index row = s.first + c;
      const auto k = at(row);
      const Index column = s.first + f.perm[k];
      const auto o = at(a.origin[at(column)]);
      f.out_shift[o] = f.shift[k];
      const bool pair = f.d2[k] != 0.0 || (c > 0 && f.d2[k - 1] != 0.0);
      f.out_pivot[o] = pair ? std::numeric_limits<double>::infinity() : f.d[k];
    }
  }
  f.values = {};
  f.stats.seconds = seconds_since(t0);
  if (!finite) {
    return qd_error(Status::invalid_value, "a value or a pivot is not finite");
  }
  f.ok = true;
  return {};
}

Expected<void> Numeric::solve(std::span<double> b)
{
  Impl& f = *m_impl_;
  const Symbolic::Data& a = f.data();
  if (!f.ok || b.size() != at(a.n)) {
    return qd_error(Status::invalid,
                    f.ok ? "solve: wrong size" : "solve: no factor");
  }
  double* x = f.x.data();
  const std::size_t nb = a.bundles.size();
  const int tasks = f.tasks(a.stored_l > parallel_solve_nnz);
  const auto no_split = [](const Panel&, double*, bool) {};
  std::atomic<std::size_t> next {0};
  auto down = [&](int task)
  {
    double* buf = f.t[at(task)].get();
    for (std::size_t q = next++; q < nb; q = next++) {
      std::fill(x + a.m + a.ext_ptr[q], x + a.m + a.ext_ptr[q + 1], 0.0);
      if (tasks > 1) {
        for (const Index s : a.bundles[q]) {
          f.load_rows(a.panels[at(s)], b);
        }
      }
      for (const Index s : a.bundles[q]) {
        f.forward_one(a.panels[at(s)], buf, no_split);
      }
    }
  };
  if (tasks == 1) {
    f.load_all(b);
  }
  f.run(tasks, down);
  BlockTeam team;
  auto top = [&](int task) { f.solve_top(task, tasks, team, b); };
  f.run(tasks, top);
  next = 0;
  auto up = [&](int task)
  {
    double* own = f.t[at(task)].get();
    for (std::size_t q = next++; q < nb; q = next++) {
      for (std::int64_t e = a.ext_ptr[q]; e < a.ext_ptr[q + 1]; ++e) {
        x[a.m + e] = x[a.ext_rows[at(e)]];
      }
      const auto& panels = a.bundles[q];
      for (std::size_t s = panels.size(); s-- > 0;) {
        f.backward_one(a.panels[at(panels[s])], own, no_split);
      }
    }
  };
  f.run(tasks, up);
  next = 0;
  const std::size_t ne = a.elim.size();
  auto columns = [&](int)
  {
    for (std::size_t from = next.fetch_add(elim_chunk); from < ne;
         from = next.fetch_add(elim_chunk))
    {
      const std::size_t to = std::min(from + elim_chunk, ne);
      for (std::size_t e = from; e < to; ++e) {
        double t = b[at(a.elim[e])] * f.elim_inv[e];
        for (std::int64_t q = a.elim_ptr[e]; q < a.elim_ptr[e + 1]; ++q) {
          t -= f.elim_div[at(q)] * x[a.elim_rows[at(q)]];
        }
        b[at(a.elim[e])] = t;
      }
    }
  };
  f.run(tasks, columns);
  next = 0;
  constexpr std::size_t panel_chunk = 2048;
  const std::size_t np = a.panels.size();
  auto store = [&](int)
  {
    for (std::size_t from = next.fetch_add(panel_chunk); from < np;
         from = next.fetch_add(panel_chunk))
    {
      const std::size_t to = std::min(from + panel_chunk, np);
      for (std::size_t s = from; s < to; ++s) {
        f.store_rows(a.panels[s], b);
      }
    }
  };
  f.run(tasks, store);
  return {};
}

bool Numeric::factored() const noexcept
{
  return m_impl_->ok;
}
const Stats& Numeric::stats() const noexcept
{
  return m_impl_->stats;
}
std::span<const double> Numeric::pivot_shift() const noexcept
{
  return m_impl_->out_shift;
}
std::span<const double> Numeric::pivots() const noexcept
{
  return m_impl_->out_pivot;
}
std::size_t Numeric::bytes() const noexcept
{
  const Impl& f = *m_impl_;
  const Symbolic::Data& a = f.data();
  const auto np = at(a.opts.max_panel);
  std::size_t b = sizeof(Impl) + f.done.size()
      + (sizeof(double)
         * (at(a.l_size) + f.elim_inv.size() + (2 * f.elim_val.size())
            + (9 * f.d.size()) + f.x.size() + (2 * f.out_shift.size())))
      + (sizeof(Index) * f.perm.size());
  const std::size_t per_thread = (sizeof(Index) * (at(a.m) + at(a.max_below)))
      + (sizeof(double)
         * ((np * np) + ((at(a.max_below) + 8) * np) + (11 * np) + 64
            + at(a.max_below)));
  b += f.scratch.size() * per_thread;
  return b;
}

}  // namespace gtlu::qd
