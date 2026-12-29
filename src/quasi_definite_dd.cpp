// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      quasi_definite_dd.cpp
 * @brief     Factor and solve of the quasi-definite L D L^T in
 *            double-double arithmetic
 * @date      Fri Dec 25 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The same analysis, reduction and order of the panels as `Numeric`.  Any
 * symmetric permutation of a quasi-definite matrix has an L D L^T with a
 * diagonal D (Vanderbei, SIAM J. Optim. 5(1), 1995); what it can lose is
 * bounded by the growth of |L||D||L^T| (Gill, Saunders and Shinnerl, SIAM
 * J. Matrix Anal. Appl. 17(1), 1996), which twice the digits absorb.  So
 * there is no interchange here, and no 2x2 pivot.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <gtlu/quasi_definite.hpp>

#include "qd_dd_kernels.hpp"
#include "quasi_definite_internal.hpp"

namespace gtlu::qd
{

namespace
{

using detail::qd::DDConst;
using detail::qd::DDPtr;

/// An array of double-double numbers, the two parts apart.
struct DDArray
{
  AlignedDoubles h {};
  AlignedDoubles l {};
  DDArray() = default;
  explicit DDArray(std::int64_t n)
      : h(aligned_doubles(n))
      , l(aligned_doubles(n))
  {
  }
  [[nodiscard]] DDPtr ptr(std::int64_t i = 0) const noexcept
  {
    return {.h = h.get() + i, .l = l.get() + i};
  }
};

void clear(DDPtr p, std::int64_t n)
{
  std::fill_n(p.h, n, 0.0);
  std::fill_n(p.l, n, 0.0);
}

/// Rows of a panel above the bundles that a thread takes at a time.
constexpr std::int64_t solve_rows_block = 256;
static_assert(solve_rows_block % detail::qd::dd_pad == 0);

struct DDScratch
{
  std::vector<Index> map {};  ///< factor row -> row of the panel
  std::vector<Index> rel {};
  DDArray w {};  ///< D L^T of an update
  DDArray c {};  ///< an update before it is scattered
  DDArray y {};  ///< the rows below a panel, in a solve
  AlignedDoubles work {};
  detail::qd::BlockStats stats {};
};

[[nodiscard]] const detail::qd::DDKernels& pick_dd_kernels(
    const Symbolic::Data& a) noexcept
{
  if (std::string_view(a.kernels->name) == "portable") {
    return detail::qd::portable_dd_kernels();
  }
  // unlike in double, the arithmetic is most of the time: the wider vectors
  // are worth their lower clock
  bool wide = false;
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
  wide = a.opts.simd != Simd::avx2 && __builtin_cpu_supports("avx512f");
#endif
  const auto* k = wide ? detail::qd::avx512_dd_kernels() : nullptr;
  k = k == nullptr ? detail::qd::avx2_dd_kernels() : k;
  return k == nullptr ? detail::qd::portable_dd_kernels() : *k;
}

}  // namespace

struct NumericDD::Impl
{
  SymbolicPtr symbolic;
  const detail::qd::DDKernels* kernels;
  std::shared_ptr<Executor> executor {};
  std::vector<std::int64_t> start {};  ///< of each panel in `l`
  std::int64_t l_size {0};
  DDArray l {};
  DDArray d {}, p {};  ///< per factor row, D and D^-1
  DDArray elim_p {}, elim_div {};  ///< of the eliminated columns
  std::vector<double> elim_val;
  std::span<const double> values {};  ///< of K, during a factor
  std::vector<double> mag, reg, sign, shift;  ///< per factor row
  std::vector<double> out_shift, out_pivot;  ///< per row of K
  std::vector<DDScratch> scratch;
  std::vector<std::atomic<std::uint8_t>> done;
  DDArray x {};  ///< the factor rows, then the accumulators of the bundles
  DDArray y {}, parts {};  ///< the open panel of `solve_top`
  Stats stats {};
  Index open {0};
  bool down {true};
  bool ok {false};

  explicit Impl(SymbolicPtr s)
      : symbolic(std::move(s))
      , kernels(&pick_dd_kernels(symbolic->data()))
      , done(symbolic->data().panels.size())
  {
    const Symbolic::Data& a = data();
    start.reserve(a.panels.size());
    std::int64_t largest = 0;
    for (const Panel& q : a.panels) {
      start.push_back(l_size);
      const std::int64_t ld = rows_of(q);
      l_size += ld * q.width;
      largest = std::max(largest, detail::qd::dd_panel_work(ld, q.width));
    }
    l = DDArray(l_size);
    d = DDArray(a.m);
    p = DDArray(a.m);
    elim_p = DDArray(std::ssize(a.elim));
    elim_div = DDArray(std::ssize(a.elim_rows));
    elim_val.resize(a.elim_rows.size());
    for (auto* v : {&mag, &reg, &sign, &shift}) {
      v->resize(at(a.m));
    }
    out_shift.resize(at(a.n));
    out_pivot.resize(at(a.n));
    const std::int64_t np = a.opts.max_panel;
    const std::int64_t below = detail::qd::dd_round(np + a.max_below);
    x = DDArray(std::int64_t {a.m} + std::ssize(a.ext_rows));
    y = DDArray(below);
    parts = DDArray(((below / solve_rows_block) + 1) * np);
    scratch.resize(at(a.opts.max_threads));
    for (DDScratch& q : scratch) {
      q.map.assign(at(a.m), 0);
      q.rel.assign(at(a.max_below), 0);
      q.w = DDArray(np * np);
      q.c = DDArray(below * np);
      q.y = DDArray(below);
      q.work = aligned_doubles(largest);
    }
  }

  [[nodiscard]] const Symbolic::Data& data() const noexcept
  {
    return symbolic->data();
  }
  /// The padded length of its columns, also their stride.
  [[nodiscard]] static std::int64_t rows_of(const Panel& s) noexcept
  {
    return detail::qd::dd_round(std::int64_t {s.width} + s.below);
  }

  [[nodiscard]] int tasks(bool large)
  {
    return task_count(data(), executor, large);
  }
  /// fn(i) for i in [0, n), some at a time
  template<class F>
  void each(int count, std::size_t n, std::size_t chunk, F fn)
  {
    std::atomic<std::size_t> next {0};
    auto body = [&](int task)
    {
      for (std::size_t from = next.fetch_add(chunk); from < n;
           from = next.fetch_add(chunk))
      {
        const std::size_t to = std::min(from + chunk, n);
        for (std::size_t i = from; i < to; ++i) {
          fn(i, task);
        }
      }
    };
    run_tasks(executor.get(), n > chunk ? count : 1, body);
  }

  void eliminate(std::span<const double> r);
  void gather(Index index, DDScratch& sc);
  void apply(Index index, const Update& u, DDScratch& sc);
  void factor_one(Index index, DDScratch& sc, bool wait);
  void load_rows(const Panel& s, std::span<const double> b) const;
  /// The rows below a panel, in whole vectors: [first, stride).
  [[nodiscard]] static std::int64_t first_row(const Panel& s) noexcept
  {
    return s.width / detail::qd::dd_pad * detail::qd::dd_pad;
  }
  void forward_rows(Index index, std::int64_t from, std::int64_t to, DDPtr y);
  void backward_rows(
      Index index, std::int64_t from, std::int64_t to, DDPtr y, DDPtr t);
  void forward_one(Index index, DDPtr y);
  void backward_one(Index index, DDPtr y);
  void solve_top(int task, int tasks, BlockTeam& team);
};

void NumericDD::Impl::eliminate(std::span<const double> r)
{
  const Symbolic::Data& a = data();
  for (Index i = 0; i < a.m; ++i) {
    reg[at(i)] = r.empty() ? 0.0 : r[at(a.origin[at(i)])];
  }
  const auto one = [&](std::size_t e, int task)
  {
    detail::qd::BlockStats& st = scratch[at(task)].stats;
    for (std::int64_t q = a.elim_ptr[e]; q < a.elim_ptr[e + 1]; ++q) {
      elim_val[at(q)] = values[at(a.elim_slot[at(q)])];
    }
    const Index j = a.elim[e];
    const double g = r.empty() ? 0.0 : r[at(j)];
    const double h = values[at(a.col_ptr[at(j)])];
    const std::int64_t first = a.elim_ptr[e];
    const std::int64_t n = a.elim_ptr[e + 1] - first;
    const auto i = static_cast<std::int64_t>(e);
    const auto column = [&](double v, double u)
    {
      double lo = 0.0;
      return kernels->eliminate(v,
                                u,
                                n,
                                elim_val.data() + first,
                                {.h = &out_pivot[at(j)], .l = &lo},
                                elim_p.ptr(i),
                                elim_div.ptr(first));
    };
    out_shift[at(j)] = 0.0;
    if (!column(h, g)) {
      const double sum = h - g;
      if (!std::isfinite(sum)) {
        st.finite = false;
        return;
      }
      // no curvature and no regularisation, or the wrong sign
      const double size = std::max(sum, g);
      const double nh = size > 0.0 ? -size : -1.0;
      column(nh, 0.0);
      ++st.replaced;
      out_shift[at(j)] = nh - sum;
      st.max_shift = std::max(st.max_shift, sum - nh);
    }
    ++st.negative;
  };
  each(tasks(a.flops > parallel_flops), a.elim.size(), 1024, one);
}

/// The panel's own entries of the reduced matrix, and the row map.
void NumericDD::Impl::gather(Index index, DDScratch& sc)
{
  const Symbolic::Data& a = data();
  const Panel& s = a.panels[at(index)];
  const DDPtr ls = l.ptr(start[at(index)]);
  const std::int64_t ld = rows_of(s);
  clear(ls, ld * s.width);
  Index* map = sc.map.data();
  for (Index c = 0; c < s.width; ++c) {
    map[s.first + c] = c;
  }
  const Index* rows = a.rows.data() + s.rows;
  for (Index i = 0; i < s.below; ++i) {
    map[rows[i]] = s.width + i;
  }
  for (Index c = 0; c < s.width; ++c) {
    const Index j = s.first + c;
    const DDPtr lc = ls + (c * ld);
    for (std::int64_t q = a.kp[at(j)]; q < a.kp[at(j) + 1]; ++q) {
      const Index own = a.source[at(q)];
      const DDPtr v = lc + map[a.ki[at(q)]];
      v.h[0] = own < 0 ? 0.0 : values[at(own)];
      const std::int64_t from = a.pp[at(q)];
      if (const std::int64_t n = a.pp[at(q) + 1] - from; n > 0) {
        kernels->products(n,
                          a.left.data() + from,
                          a.right.data() + from,
                          elim_div.ptr(),
                          elim_val.data(),
                          v);
      }
    }
    sign[at(j)] = a.origin[at(j)] < a.n1 ? -1.0 : 1.0;
    mag[at(j)] = std::fabs(lc.h[c]);
  }
}

/// panel -= L_d D_d L_d^T, d = u.source, on the rows from u.first on.
void NumericDD::Impl::apply(Index index, const Update& u, DDScratch& sc)
{
  const Symbolic::Data& a = data();
  const Panel& s = a.panels[at(index)];
  const Panel& f = a.panels[at(u.source)];
  const DDPtr ls = l.ptr(start[at(index)]);
  const std::int64_t ld = rows_of(s);
  const std::int64_t lf = rows_of(f);
  const Index w = f.width;
  const Index n = u.last - u.first;
  const Index m = f.below - u.first;
  const std::int64_t skip = std::int64_t {w} + u.first;
  const DDPtr from = l.ptr(start[at(u.source)]);
  const DDConst df = d.ptr(f.first);
  const Index* rows = a.rows.data() + f.rows + u.first;
  const Index* map = sc.map.data();
  const DDPtr wt = sc.w.ptr();
  kernels->scale(n, w, from + skip, lf, df, wt);
  double* ms = mag.data() + s.first;
  for (Index j = 0; j < n; ++j) {
    double g = 0.0;
    for (Index q = 0; q < w; ++q) {
      g += std::fabs(wt.h[q + (std::int64_t {j} * w)]
                     * from.h[skip + j + (q * lf)]);
    }
    ms[map[rows[j]]] += g;
  }
  if (w == 1) {
    for (Index j = 0; j < n; ++j) {
      kernels->axpy_scatter(m - j,
                            rows + j,
                            map,
                            from + (skip + j),
                            wt + j,
                            ls + (map[rows[j]] * ld));
    }
    return;
  }
  Index* rel = sc.rel.data();
  for (Index i = 0; i < m; ++i) {
    rel[i] = map[rows[i]];
  }
  // whole vectors from the last multiple of the padding before the rows
  const std::int64_t first = skip / detail::qd::dd_pad * detail::qd::dd_pad;
  const std::int64_t off = skip - first;
  const std::int64_t lc = lf - first;
  const DDPtr c = sc.c.ptr();
  clear(c, lc * n);
  kernels->gemm_sub(lc, n, w, from + first, lf, wt, w, c, lc, off);
  for (Index j = 0; j < n; ++j) {
    kernels->scatter(
        m - j, rel + j, c + (off + j + (j * lc)), ls + (rel[j] * ld));
  }
}

void NumericDD::Impl::factor_one(Index index, DDScratch& sc, bool wait)
{
  const Symbolic::Data& a = data();
  const Panel& s = a.panels[at(index)];
  gather(index, sc);
  for (std::int64_t q = a.update_ptr[at(index)];
       q < a.update_ptr[at(index) + 1];
       ++q)
  {
    const Update& u = a.updates[at(q)];
    if (wait) {
      wait_for(done[at(u.source)]);
    }
    apply(index, u, sc);
  }
  const auto f = at(s.first);
  const detail::qd::DDBlock b {
      .w = s.width,
      .h = std::int64_t {s.width} + s.below,
      .a = l.ptr(start[at(index)]),
      .ld = rows_of(s),
      .sign = sign.data() + f,
      .reg = reg.data() + f,
      .mag = mag.data() + f,
      .shift = shift.data() + f,
      .d = d.ptr(s.first),
      .p = p.ptr(s.first),
  };
  kernels->factor_panel(b, sc.stats, sc.work.get());
  done[at(index)].store(1, std::memory_order_release);
}

/// The right-hand side of the reduced system on the panel's columns.
void NumericDD::Impl::load_rows(const Panel& s, std::span<const double> b) const
{
  const Symbolic::Data& a = data();
  for (Index i = s.first; i < s.first + s.width; ++i) {
    const DDPtr v = x.ptr(i);
    v.h[0] = b[at(a.origin[at(i)])];
    v.l[0] = 0.0;
    const std::int64_t from = a.by_row_ptr[at(i)];
    if (const std::int64_t n = a.by_row_ptr[at(i) + 1] - from; n > 0) {
      kernels->products(n,
                        a.by_row.data() + from,
                        a.by_row_col.data() + from,
                        elim_div.ptr(),
                        b.data(),
                        v);
    }
  }
}

/// x -= L21 t on the rows [from, to) of the panel, whole vectors: the first
/// ones may be of the diagonal block, where what y gets is not looked at.
void NumericDD::Impl::forward_rows(Index index,
                                   std::int64_t from,
                                   std::int64_t to,
                                   DDPtr y)
{
  const Symbolic::Data& a = data();
  const Panel& s = a.panels[at(index)];
  const std::int64_t ld = rows_of(s);
  const std::int64_t w = s.width;
  clear(y, to - from);
  kernels->gemm_sub(to - from,
                    1,
                    w,
                    l.ptr(start[at(index)] + from),
                    ld,
                    x.ptr(s.first),
                    w,
                    y,
                    ld,
                    -1);
  const std::int64_t own = std::max(from, w);
  const std::int64_t n = std::min(to, w + s.below) - own;
  kernels->scatter(
      n, a.solve_rows.data() + s.rows + (own - w), y + (own - from), x.ptr());
}

/// t -= L21^T x of the same rows.
void NumericDD::Impl::backward_rows(
    Index index, std::int64_t from, std::int64_t to, DDPtr y, DDPtr t)
{
  const Symbolic::Data& a = data();
  const Panel& s = a.panels[at(index)];
  const std::int64_t w = s.width;
  clear(y, to - from);
  const Index* rows = a.solve_rows.data() + s.rows;
  const std::int64_t last = std::min(to, w + s.below);
  for (std::int64_t i = std::max(from, w); i < last; ++i) {
    y.h[i - from] = x.ptr().h[rows[i - w]];
    y.l[i - from] = x.ptr().l[rows[i - w]];
  }
  kernels->mult_t_sub(
      to - from, w, l.ptr(start[at(index)] + from), rows_of(s), y, t);
}

void NumericDD::Impl::forward_one(Index index, DDPtr y)
{
  const Panel& s = data().panels[at(index)];
  kernels->lower(s.width, l.ptr(start[at(index)]), rows_of(s), x.ptr(s.first));
  if (s.below > 0) {
    forward_rows(index, first_row(s), rows_of(s), y);
  }
}

void NumericDD::Impl::backward_one(Index index, DDPtr y)
{
  const Panel& s = data().panels[at(index)];
  const DDPtr xs = x.ptr(s.first);
  kernels->multiply(s.width, p.ptr(s.first), xs);
  if (s.below > 0) {
    backward_rows(index, first_row(s), rows_of(s), y, xs);
  }
  kernels->upper(s.width, l.ptr(start[at(index)]), rows_of(s), xs);
}

/// Down and up the panels above the bundles, their rows in blocks; task 0
/// leads.  The blocks are the same for any number of threads.
void NumericDD::Impl::solve_top(int task, int tasks, BlockTeam& team)
{
  const Symbolic::Data& a = data();
  auto block = [&](Index q)
  {
    const Panel& s = a.panels[at(open)];
    const std::int64_t from =
        first_row(s) + (std::int64_t {q} * solve_rows_block);
    const std::int64_t to = std::min(from + solve_rows_block, rows_of(s));
    if (down) {
      forward_rows(open, from, to, y.ptr(from));
      return;
    }
    const DDPtr part = parts.ptr(std::int64_t {q} * s.width);
    clear(part, s.width);
    backward_rows(open, from, to, y.ptr(from), part);
  };
  if (task != 0) {
    team.help(block);
    return;
  }
  const auto blocks = [&](Index index, bool forward) -> Index
  {
    const Panel& s = a.panels[at(index)];
    if (s.below == 0) {
      return 0;
    }
    const auto n = static_cast<Index>(
        (rows_of(s) - first_row(s) + solve_rows_block - 1) / solve_rows_block);
    open = index;
    down = forward;
    if (tasks > 1 && n > 1) {
      team.split(n, block);
      return n;
    }
    for (Index q = 0; q < n; ++q) {
      block(q);
    }
    return n;
  };
  for (const Index i : a.top) {
    const Panel& s = a.panels[at(i)];
    kernels->lower(s.width, l.ptr(start[at(i)]), rows_of(s), x.ptr(s.first));
    blocks(i, true);
  }
  for (std::size_t q = a.top.size(); q-- > 0;) {
    const Index i = a.top[q];
    const Panel& s = a.panels[at(i)];
    const DDPtr xs = x.ptr(s.first);
    kernels->multiply(s.width, p.ptr(s.first), xs);
    const Index n = blocks(i, false);
    for (Index part = 0; part < n; ++part) {
      kernels->sum(s.width, parts.ptr(std::int64_t {part} * s.width), xs);
    }
    kernels->upper(s.width, l.ptr(start[at(i)]), rows_of(s), xs);
  }
  team.close();
}

NumericDD::NumericDD(SymbolicPtr symbolic)
    : m_impl_(std::make_unique<Impl>(std::move(symbolic)))
{
}
NumericDD::~NumericDD() = default;
NumericDD::NumericDD(NumericDD&&) noexcept = default;
NumericDD& NumericDD::operator=(NumericDD&&) noexcept = default;

void NumericDD::set_executor(std::shared_ptr<Executor> executor)
{
  m_impl_->executor = std::move(executor);
}

Expected<void> NumericDD::factor(std::span<const double> values,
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
  const auto t0 = std::chrono::steady_clock::now();
  f.stats = {};
  f.values = values;
  for (DDScratch& s : f.scratch) {
    s.stats = {};
  }
  f.eliminate(reg);
  bool finite = std::ranges::all_of(
      f.scratch, [](const DDScratch& s) { return s.stats.finite; });
  if (finite) {
    factor_panels(a,
                  f.executor,
                  f.done,
                  [&](Index s, int task, bool wait)
                  { f.factor_one(s, f.scratch[at(task)], wait); });
  }
  for (const DDScratch& s : f.scratch) {
    finite = finite && s.stats.finite;
    f.stats.positive += s.stats.positive;
    f.stats.negative += s.stats.negative;
    f.stats.replaced += s.stats.replaced;
    f.stats.max_shift = std::max(f.stats.max_shift, s.stats.max_shift);
  }
  for (Index i = 0; i < a.m; ++i) {
    const auto o = at(a.origin[at(i)]);
    f.out_shift[o] = f.shift[at(i)];
    f.out_pivot[o] = f.d.h[i];
  }
  f.values = {};
  f.stats.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  if (!finite) {
    return qd_error(Status::invalid_value, "a value or a pivot is not finite");
  }
  f.ok = true;
  return {};
}

Expected<void> NumericDD::solve(std::span<double> b)
{
  Impl& f = *m_impl_;
  const Symbolic::Data& a = f.data();
  if (!f.ok || b.size() != at(a.n)) {
    return qd_error(Status::invalid,
                    f.ok ? "solve: wrong size" : "solve: no factor");
  }
  constexpr std::size_t chunk = 1024;
  const DDPtr x = f.x.ptr();
  const int tasks = f.tasks(a.stored_l > parallel_solve_nnz);
  const auto y = [&](int task) { return f.scratch[at(task)].y.ptr(); };
  // a bundle keeps what it adds to the rows above it apart: the same sums
  // for any number of threads
  f.each(tasks,
         a.bundles.size(),
         1,
         [&](std::size_t q, int task)
         {
           clear(x + a.m + a.ext_ptr[q], a.ext_ptr[q + 1] - a.ext_ptr[q]);
           for (const Index s : a.bundles[q]) {
             f.load_rows(a.panels[at(s)], b);
           }
           for (const Index s : a.bundles[q]) {
             f.forward_one(s, y(task));
           }
         });
  for (const Index s : a.top) {
    f.load_rows(a.panels[at(s)], b);
  }
  f.kernels->scatter(std::ssize(a.ext_rows), a.ext_rows.data(), x + a.m, x);
  BlockTeam team;
  auto top = [&](int task) { f.solve_top(task, tasks, team); };
  run_tasks(f.executor.get(), tasks, top);
  f.each(tasks,
         a.bundles.size(),
         1,
         [&](std::size_t q, int task)
         {
           for (std::int64_t e = a.ext_ptr[q]; e < a.ext_ptr[q + 1]; ++e) {
             x.h[a.m + e] = x.h[a.ext_rows[at(e)]];
             x.l[a.m + e] = x.l[a.ext_rows[at(e)]];
           }
           const auto& panels = a.bundles[q];
           for (std::size_t s = panels.size(); s-- > 0;) {
             f.backward_one(panels[s], y(task));
           }
         });
  f.each(tasks,
         a.elim.size(),
         chunk,
         [&](std::size_t e, int)
         {
           double& t = b[at(a.elim[e])];
           t = f.kernels->column(t,
                                 f.elim_p.ptr(static_cast<std::int64_t>(e)),
                                 a.elim_ptr[e + 1] - a.elim_ptr[e],
                                 f.elim_div.ptr(a.elim_ptr[e]),
                                 a.elim_rows.data() + a.elim_ptr[e],
                                 x);
         });
  for (Index i = 0; i < a.m; ++i) {
    b[at(a.origin[at(i)])] = x.h[i];
  }
  return {};
}

bool NumericDD::factored() const noexcept
{
  return m_impl_->ok;
}
const Stats& NumericDD::stats() const noexcept
{
  return m_impl_->stats;
}
std::span<const double> NumericDD::pivot_shift() const noexcept
{
  return m_impl_->out_shift;
}
std::span<const double> NumericDD::pivots() const noexcept
{
  return m_impl_->out_pivot;
}
std::size_t NumericDD::bytes() const noexcept
{
  const Impl& f = *m_impl_;
  const Symbolic::Data& a = f.data();
  const auto np = at(a.opts.max_panel);
  const std::size_t below = np + at(a.max_below) + 8;
  const std::size_t doubles = (2 * at(f.l_size)) + (10 * at(a.m))
      + (3 * f.elim_val.size()) + (2 * a.elim.size()) + (2 * at(a.n))
      + (2 * a.ext_rows.size()) + (2 * below)
      + (2 * np * ((below / at(solve_rows_block)) + 1));
  const std::size_t per_thread = (sizeof(Index) * (at(a.m) + below))
      + (2 * sizeof(double) * ((np * np) + (below * np) + (10 * below)));
  return sizeof(Impl) + (sizeof(double) * doubles)
      + (f.scratch.size() * per_thread)
      + (f.start.size() * (sizeof(std::int64_t) + 1));
}

}  // namespace gtlu::qd
