// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      lu_replay.cpp
 * @brief     Replays recorded simplex linear algebra through HiGHS's
 *            HFactor and through gtlu::BasisLu
 *
 *   lu_replay --mat A.mat --ops W.ops [--side both|hf|gtlu] [--reps N]
 *             [--cadence own|recorded] [--check K] [--json FILE]
 *             [--name S] [--class S] [--tick-scale 8] [--hint 0|1|2]
 *             [--update-limit 5000]
 *
 * The recording holds every INVERT, FTRAN, BTRAN and UPDATE of a window
 * of a real simplex run with its right-hand side; right-hand sides are
 * keyed by row (FTRAN) or by basic variable (BTRAN), so each side keeps
 * its own slot order.  Both sides solve the same systems.  The adapter
 * steps HiGHS does around a gtlu solve are included in the gtlu time
 * (index rebuild, packing of the vectors an update reads); loading the
 * right-hand sides is not timed on either side.
 *
 * Cadence: `recorded` refactors both sides at the recorded INVERTs.
 * `own`: HFactor as recorded (its synthetic clock decided them), gtlu by
 * the rule of the HiGHS adapter: solve work since the factor against
 * tick-scale times the factor work, after at least 50 updates; the
 * INVERTs the clock did not ask for (optimality checks) are kept.
 *
 * Time, cycles and instructions of the user mode per phase come from the
 * same pass (rdtsc and rdpmc, about 0.1 us per operation).  `--check K`
 * is a separate untimed pass: normwise backward error of every K-th
 * solve against the basis formed from the recording.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/basis_lu.hpp>
#include <linux/perf_event.h>
#include <malloc.h>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <x86intrin.h>

#include "util/HFactor.h"
#include "util/HVector.h"

namespace
{

using Json = nlohmann::ordered_json;

constexpr double k_tiny = 1e-14;  // kHighsTiny, the adapter's drop level
constexpr int k_reason_clock = 2;  // kRebuildReasonSyntheticClockSaysInvert
constexpr int k_min_updates = 50;

// ---------------------------------------------------------------- probe

struct Sample
{
  std::uint64_t tsc {0};
  std::uint64_t cyc {0};
  std::uint64_t ins {0};
};

/// Counters read in user mode (rdpmc); without them only the time.
class Probe
{
public:
  Probe()
  {
    m_page_[0] = open_counter(PERF_COUNT_HW_CPU_CYCLES);
    m_page_[1] = open_counter(PERF_COUNT_HW_INSTRUCTIONS);
  }
  [[nodiscard]] bool counters() const
  {
    return m_page_[0] != nullptr && m_page_[1] != nullptr;
  }
  [[nodiscard]] Sample now() const
  {
    Sample s;
    s.cyc = read(m_page_[0]);
    s.ins = read(m_page_[1]);
    unsigned aux = 0;
    s.tsc = __rdtscp(&aux);
    return s;
  }

private:
  static perf_event_mmap_page* open_counter(std::uint64_t config)
  {
    perf_event_attr a {};
    a.type = PERF_TYPE_HARDWARE;
    a.size = sizeof a;
    a.config = config;
    a.exclude_kernel = 1;
    a.exclude_hv = 1;
    const auto fd = static_cast<int>(
        syscall(SYS_perf_event_open, &a, 0, -1, -1, 0));  // NOLINT
    if (fd < 0) {
      return nullptr;
    }
    void* p = mmap(nullptr,
                   static_cast<std::size_t>(sysconf(_SC_PAGESIZE)),
                   PROT_READ,
                   MAP_SHARED,
                   fd,
                   0);
    if (p == MAP_FAILED) {
      return nullptr;
    }
    return static_cast<perf_event_mmap_page*>(p);
  }
  static std::uint64_t read(const perf_event_mmap_page* pc)
  {
    if (pc == nullptr) {
      return 0;
    }
    for (;;) {
      const std::uint32_t seq = __atomic_load_n(&pc->lock, __ATOMIC_ACQUIRE);
      const std::uint32_t idx = pc->index;
      std::int64_t count = pc->offset;
      if (pc->cap_user_rdpmc != 0U && idx != 0) {
        const int shift = 64 - pc->pmc_width;
        auto v = static_cast<std::int64_t>(__rdpmc(static_cast<int>(idx) - 1));
        v = static_cast<std::int64_t>(static_cast<std::uint64_t>(v) << shift)
            >> shift;
        count += v;
      }
      if (__atomic_load_n(&pc->lock, __ATOMIC_ACQUIRE) == seq) {
        return static_cast<std::uint64_t>(count);
      }
    }
  }
  std::array<perf_event_mmap_page*, 2> m_page_ {};
};

enum Phase : std::uint8_t
{
  ph_factor,
  ph_ftran_aq,
  ph_ftran_dse,
  ph_ftran_other,
  ph_btran_ep,
  ph_btran_other,
  ph_update,
  ph_count,
};
constexpr std::array<const char*, ph_count> k_phase {
    "factor",
    "ftran_aq",
    "ftran_dse",
    "ftran_other",
    "btran_ep",
    "btran_other",
    "update",
};

struct Totals
{
  std::array<double, ph_count> sec {};
  std::array<double, ph_count> cyc {};
  std::array<double, ph_count> ins {};
  std::array<std::int64_t, ph_count> calls {};
  std::array<double, ph_count> nnz_in {};
  std::array<double, ph_count> nnz_out {};
  double fill_sum {0.0};  // nnz(L + U) after each INVERT
  double basis_nnz_sum {0.0};
  double kernel_sum {0.0};
  double memory_mb {0.0};  // heap of the side at the end of the window
  std::int64_t refactors {0};
  std::int64_t refused_updates {0};
  std::int64_t singular {0};
  double err_max {0.0};
  double err_log_sum {0.0};
  std::int64_t err_n {0};
  std::int64_t err_bad {0};  // above 1e-9
  std::map<std::string, double> extra;

  [[nodiscard]] double total(const std::array<double, ph_count>& a) const
  {
    double s = 0.0;
    for (const double x : a) {
      s += x;
    }
    return s;
  }
};

// -------------------------------------------------------------- recording

struct Matrix
{
  int n {0};
  int m {0};
  std::vector<int> start;
  std::vector<int> index;
  std::vector<double> value;
};

struct Op
{
  char type {0};  // B F T U
  std::uint8_t kind {0};  // solves: 0 other, 1 ep, 2 aq, 3 dse, 4 bfrt
  std::uint8_t pack {0};
  std::uint8_t reason {0};
  double density {0.0};
  std::size_t at {0};  // first entry (solve) or basis position (B)
  int n {0};  // entries; B: num_row when a new basis follows
  int out {0};
  int in {0};
};

struct Recording
{
  std::vector<int> basis;
  std::vector<int> bases;  // of the B records that carry one
  std::vector<Op> ops;
  std::vector<int> id;
  std::vector<double> val;
  std::int64_t updates_before {0};
  std::int64_t updates {0};
};

template<class T>
void get(std::istream& in, T* p, std::size_t n)
{
  in.read(reinterpret_cast<char*>(p),  // NOLINT
          static_cast<std::streamsize>(n * sizeof(T)));
  if (!in) {
    throw std::runtime_error("truncated recording");
  }
}
template<class T>
T get1(std::istream& in)
{
  T v {};
  get(in, &v, 1);
  return v;
}

Matrix read_matrix(const std::string& path)
{
  std::ifstream in(path, std::ios::binary);
  std::array<char, 8> magic {};
  get(in, magic.data(), 8);
  if (std::memcmp(magic.data(), "LUMAT001", 8) != 0) {
    throw std::runtime_error(path + ": not a LUMAT001 file");
  }
  Matrix a;
  a.n = get1<std::int32_t>(in);
  a.m = get1<std::int32_t>(in);
  const auto nnz = static_cast<std::size_t>(get1<std::int64_t>(in));
  a.start.resize(static_cast<std::size_t>(a.n) + 1);
  a.index.resize(nnz);
  a.value.resize(nnz);
  get(in, a.start.data(), a.start.size());
  get(in, a.index.data(), nnz);
  get(in, a.value.data(), nnz);
  return a;
}

Recording read_ops(const std::string& path, int m)
{
  std::ifstream in(path, std::ios::binary);
  std::array<char, 8> magic {};
  get(in, magic.data(), 8);
  if (std::memcmp(magic.data(), "LUOPS001", 8) != 0
      || get1<std::int32_t>(in) != m)
  {
    throw std::runtime_error(path + ": not an ops file of this matrix");
  }
  Recording r;
  r.updates_before = get1<std::int64_t>(in);
  r.basis.resize(static_cast<std::size_t>(m));
  get(in, r.basis.data(), r.basis.size());
  for (;;) {
    int c = in.get();
    if (c == EOF || c == 'E') {
      break;
    }
    Op op;
    op.type = static_cast<char>(c);
    if (c == 'B') {
      op.reason = get1<std::uint8_t>(in);
      if (get1<std::uint8_t>(in) != 0) {
        op.at = r.bases.size();
        op.n = m;
        r.bases.resize(r.bases.size() + static_cast<std::size_t>(m));
        get(in, r.bases.data() + op.at, static_cast<std::size_t>(m));
      }
    } else if (c == 'F' || c == 'T') {
      op.kind = get1<std::uint8_t>(in);
      op.pack = get1<std::uint8_t>(in);
      if (c == 'T' && op.pack != 0) {
        op.kind = 1;  // only the pivotal row is packed
      }
      op.density = get1<double>(in);
      op.n = get1<std::int32_t>(in);
      op.at = r.id.size();
      for (int k = 0; k < op.n; ++k) {
        r.id.push_back(get1<std::int32_t>(in));
        r.val.push_back(get1<double>(in));
      }
    } else if (c == 'U') {
      op.out = get1<std::int32_t>(in);
      op.in = get1<std::int32_t>(in);
      op.reason = get1<std::uint8_t>(in);
      ++r.updates;
    } else {
      throw std::runtime_error(path + ": bad record");
    }
    r.ops.push_back(op);
  }
  return r;
}

Phase phase_of(const Op& op)
{
  if (op.type == 'T') {
    return op.kind == 1 ? ph_btran_ep : ph_btran_other;
  }
  return op.kind == 2 ? ph_ftran_aq
      : op.kind == 3  ? ph_ftran_dse
                      : ph_ftran_other;
}

// ------------------------------------------------------------------ sides

/// HiGHS HFactor, called as HSimplexNla does.
struct HfSide
{
  static constexpr bool is_gtlu = false;
  HfSide(const Matrix& a, std::vector<int>& basis, double, int, int)
      : m_a(a)
  {
    f.setup(
        a.n, a.m, a.start.data(), a.index.data(), a.value.data(), basis.data());
    for (auto& x : v) {
      x.setup(a.m);
    }
  }
  bool factor() { return f.build() == 0; }
  [[nodiscard]] double factor_ticks() const { return f.build_synthetic_tick; }
  static int buffer(const Op& op)
  {
    return op.type == 'T' && op.kind == 1 ? 0 : op.kind == 2 ? 1 : 2;
  }
  void load(const Op& op, const int* id, const double* val, const int* slot)
  {
    auto& x = v[static_cast<std::size_t>(buffer(op))];
    x.clear();
    x.packFlag = op.pack != 0;
    for (int k = 0; k < op.n; ++k) {
      const int i = slot != nullptr ? slot[id[k]] : id[k];
      x.index[static_cast<std::size_t>(k)] = i;
      x.array[static_cast<std::size_t>(i)] = val[k];
    }
    x.count = op.n;
  }
  void solve(const Op& op)
  {
    auto& x = v[static_cast<std::size_t>(buffer(op))];
    if (op.type == 'T') {
      f.btranCall(x, op.density);
    } else {
      f.ftranCall(x, op.density);
    }
  }
  [[nodiscard]] double ticks(const Op& op) const
  {
    return v[static_cast<std::size_t>(buffer(op))].synthetic_tick;
  }
  [[nodiscard]] int count(const Op& op) const
  {
    return v[static_cast<std::size_t>(buffer(op))].count;
  }
  [[nodiscard]] const double* result(const Op& op) const
  {
    return v[static_cast<std::size_t>(buffer(op))].array.data();
  }
  /// 0 done, 1 refactor asked, 2 refused
  int update(int slot)
  {
    int hint = 0;
    f.update(&v[1], &v[0], &slot, &hint);
    return hint != 0 ? 1 : 0;
  }
  void after_factor(Totals& t) const
  {
    t.fill_sum += f.invert_num_el;
    t.basis_nnz_sum += f.basis_matrix_num_el;
    t.kernel_sum += f.kernel_dim;
  }
  void finish(Totals& /*t*/) const {}

  const Matrix& m_a;
  mutable HFactor f;
  std::array<HVector, 3> v;
};

/// gtlu::BasisLu, set up and called as the HiGHS gtlu_basis adapter does.
struct GtSide
{
  static constexpr bool is_gtlu = true;
  GtSide(const Matrix& a,
         std::vector<int>& basis,
         double scale,
         int hint,
         int update_limit)
      : m_a(a)
      , m_basis(basis)
      , m_scale(scale)
      , m_hint(hint)
  {
    gtlu::BasisLuOptions o;
    o.replace_singular = false;
    o.update = gtlu::UpdateMethod::forrest_tomlin;
    o.update_limit = update_limit;
    o.update_fill_limit = 5.0;
    o.drop_tolerance = k_tiny;
    lu.set_options(o);
    for (auto& x : v) {
      x.resize(a.m);
    }
    pack_i.resize(static_cast<std::size_t>(a.m));
    pack_v.resize(static_cast<std::size_t>(a.m));
  }
  bool factor()
  {
    const gtlu::CscView view {
        .n_rows = m_a.m,
        .n_cols = m_a.n,
        .col_ptr = m_a.start,
        .row_idx = m_a.index,
        .values = m_a.value,
    };
    return lu.factor(view, m_basis).has_value();
  }
  [[nodiscard]] double factor_ticks() const
  {
    return m_scale * static_cast<double>(lu.stats().factor_work);
  }
  void load(const Op& op, const int* id, const double* val, const int* slot)
  {
    auto& x = v[static_cast<std::size_t>(HfSide::buffer(op))];
    x.clear();
    for (int k = 0; k < op.n; ++k) {
      x.push(slot != nullptr ? slot[id[k]] : id[k], val[k]);
    }
  }
  void solve(const Op& op)
  {
    auto& x = v[static_cast<std::size_t>(HfSide::buffer(op))];
    gtlu::SolveHint h;
    if (m_hint == 1) {
      h.expected_density = op.density;
    } else if (m_hint == 2) {
      h.stream = op.type == 'T' ? 1U : op.pack != 0 ? 2U : 3U;
    }
    if (op.type == 'T') {
      lu.btran(x, h);
    } else {
      lu.ftran(x, op.pack != 0, h);
    }
    // a dense BTRAN result is listed in row order, for the PRICE that
    // follows it (HFactor lists every dense result so)
    if (x.count < 0 || (op.type == 'T' && x.count > 0.1 * x.size)) {
      x.rebuild_index();
    }
    if (op.pack != 0) {
      const gtlu::Index* idx = x.index.data();
      const double* arr = x.array.data();
      for (int k = 0; k < x.count; ++k) {
        pack_i[static_cast<std::size_t>(k)] = idx[k];
        pack_v[static_cast<std::size_t>(k)] = arr[idx[k]];
      }
    }
  }
  [[nodiscard]] double ticks(const Op& /*op*/) const
  {
    return static_cast<double>(lu.stats().last_solve_work);
  }
  [[nodiscard]] int count(const Op& op) const
  {
    return v[static_cast<std::size_t>(HfSide::buffer(op))].count;
  }
  [[nodiscard]] const double* result(const Op& op) const
  {
    return v[static_cast<std::size_t>(HfSide::buffer(op))].array.data();
  }
  int update(int slot)
  {
    switch (lu.update(v[1], slot)) {
      case gtlu::UpdateStatus::ok:
        return 0;
      case gtlu::UpdateStatus::refactor_needed:
        return 1;
      default:
        return 2;
    }
  }
  void after_factor(Totals& t) const
  {
    t.fill_sum += static_cast<double>(lu.l_nnz() + lu.u_nnz() + m_a.m);
    t.kernel_sum += lu.stats().kernel_dim;
    double nnz = 0.0;
    for (const int j : m_basis) {
      nnz += j < m_a.n ? m_a.start[static_cast<std::size_t>(j) + 1]
              - m_a.start[static_cast<std::size_t>(j)]
                       : 1;
    }
    t.basis_nnz_sum += nnz;
  }
  void finish(Totals& t) const
  {
    const auto& s = lu.stats();
    t.extra["hyper_stages"] = static_cast<double>(s.hyper_stages);
    t.extra["dense_stages"] = static_cast<double>(s.dense_stages);
    t.extra["hyper_bailouts"] = static_cast<double>(s.hyper_bailouts);
    t.extra["max_update_error"] = s.max_update_error;
  }

  const Matrix& m_a;
  std::vector<int>& m_basis;
  double m_scale;
  int m_hint;
  gtlu::BasisLu lu;
  std::array<gtlu::SparseVec, 3> v;
  std::vector<int> pack_i;
  std::vector<double> pack_v;
};

// ----------------------------------------------------------------- replay

/// Normwise backward error |Bx - b| / (max|b| + max (|B| |x|)), inf norm.
double backward_error(const Matrix& a,
                      const std::vector<int>& basis,
                      const Op& op,
                      const int* id,
                      const double* val,
                      const int* slot,
                      const double* x,
                      std::vector<double>& r,
                      std::vector<double>& s)
{
  std::ranges::fill(r, 0.0);
  std::ranges::fill(s, 0.0);
  double b_max = 0.0;
  for (int k = 0; k < op.n; ++k) {
    r[static_cast<std::size_t>(slot != nullptr ? slot[id[k]] : id[k])] =
        -val[k];
    b_max = std::max(b_max, std::abs(val[k]));
  }
  for (std::size_t j = 0; j < basis.size(); ++j) {
    const int c = basis[j];
    const auto each = [&](int i, double v)
    {
      const auto row = static_cast<std::size_t>(i);
      const std::size_t to = op.type == 'T' ? j : row;
      const double t = v * x[op.type == 'T' ? row : j];
      r[to] += t;
      s[to] += std::abs(t);
    };
    if (c >= a.n) {
      each(c - a.n, 1.0);
    } else {
      for (int k = a.start[static_cast<std::size_t>(c)];
           k < a.start[static_cast<std::size_t>(c) + 1];
           ++k)
      {
        each(a.index[static_cast<std::size_t>(k)],
             a.value[static_cast<std::size_t>(k)]);
      }
    }
  }
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < r.size(); ++i) {
    num = std::max(num, std::abs(r[i]));
    den = std::max(den, s[i]);
  }
  // Both sides drop results below k_tiny: a right-hand side near that
  // level has no meaningful relative error.
  return b_max > 1e5 * k_tiny ? num / (den + b_max) : 0.0;
}

/// Heap in use, the large (mapped) blocks included.
double heap_bytes()
{
  const auto mi = mallinfo2();
  return static_cast<double>(mi.uordblks) + static_cast<double>(mi.hblkhd);
}

template<class Side>
Totals replay(const Matrix& a,
              const Recording& rec,
              const Probe& probe,
              bool own,
              double scale,
              int hint,
              int update_limit,
              int check,
              double tsc_hz)
{
  Totals t;
  std::vector<int> basis = rec.basis;
  std::vector<int> slot(static_cast<std::size_t>(a.n + a.m), -1);
  const double heap0 = heap_bytes();
  Side side(a, basis, scale, hint, update_limit);
  int since = 0;
  double solve_ticks = 0.0;
  double build_ticks = 0.0;
  std::vector<double> r;
  std::vector<double> s;
  if (check > 0) {
    r.resize(static_cast<std::size_t>(a.m));
    s.resize(static_cast<std::size_t>(a.m));
  }
  const auto add = [&](Phase p, const Sample& s0, const Sample& s1)
  {
    t.sec[p] += static_cast<double>(s1.tsc - s0.tsc) / tsc_hz;
    t.cyc[p] += static_cast<double>(s1.cyc - s0.cyc);
    t.ins[p] += static_cast<double>(s1.ins - s0.ins);
    ++t.calls[p];
  };
  const auto renumber = [&]
  {
    for (std::size_t i = 0; i < basis.size(); ++i) {
      slot[static_cast<std::size_t>(basis[i])] = static_cast<int>(i);
    }
  };
  const auto factor = [&](bool timed)
  {
    const Sample s0 = probe.now();
    const bool ok = side.factor();
    const Sample s1 = probe.now();
    if (!ok) {
      ++t.singular;
      throw std::runtime_error("singular basis in the replay");
    }
    if (timed) {
      add(ph_factor, s0, s1);
      ++t.refactors;
      side.after_factor(t);
    }
    build_ticks = side.factor_ticks();
    solve_ticks = 0.0;
    since = 0;
    renumber();
  };
  factor(false);  // sizes the storage: a simplex run factors many times
  factor(true);
  bool pending = false;
  std::int64_t n_solve = 0;
  for (const Op& op : rec.ops) {
    if (op.type == 'B') {
      if (op.n > 0) {
        // Same set: keep this side's order, as the slots are its own.
        const int* nb = rec.bases.data() + op.at;
        bool same = true;
        for (int i = 0; i < a.m && same; ++i) {
          const int sl = slot[static_cast<std::size_t>(nb[i])];
          same = sl >= 0 && basis[static_cast<std::size_t>(sl)] == nb[i];
        }
        if (!same) {
          basis.assign(nb, nb + a.m);
          factor(true);
          pending = false;
          continue;
        }
      }
      if (own && Side::is_gtlu && op.reason == k_reason_clock && !pending) {
        continue;
      }
      if (since > 0 || pending) {
        factor(true);
      }
      pending = false;
      continue;
    }
    if (op.type == 'U') {
      const int p = slot[static_cast<std::size_t>(op.out)];
      const Sample s0 = probe.now();
      const int st = side.update(p);
      const Sample s1 = probe.now();
      add(ph_update, s0, s1);
      basis[static_cast<std::size_t>(p)] = op.in;
      slot[static_cast<std::size_t>(op.out)] = -1;
      slot[static_cast<std::size_t>(op.in)] = p;
      ++since;
      if (st == 2) {
        ++t.refused_updates;
      }
      if (st == 2
          || (own && Side::is_gtlu
              && (st == 1
                  || (since >= k_min_updates && solve_ticks >= build_ticks))))
      {
        factor(true);
      }
      continue;
    }
    const int* id = rec.id.data() + op.at;
    const double* val = rec.val.data() + op.at;
    const int* sl = op.type == 'T' ? slot.data() : nullptr;
    const Phase ph = phase_of(op);
    side.load(op, id, val, sl);
    const Sample s0 = probe.now();
    side.solve(op);
    const Sample s1 = probe.now();
    add(ph, s0, s1);
    t.nnz_in[ph] += op.n;
    t.nnz_out[ph] += side.count(op);
    if (op.kind >= 1 && op.kind <= 3) {
      solve_ticks += side.ticks(op);
    }
    if (check > 0 && ++n_solve % check == 0) {
      const double e =
          backward_error(a, basis, op, id, val, sl, side.result(op), r, s);
      t.err_max = std::max(t.err_max, e);
      t.err_log_sum += std::log10(std::max(e, 1e-20));
      ++t.err_n;
      t.err_bad += e > 1e-9 || !std::isfinite(e) ? 1 : 0;
    }
  }
  side.finish(t);
  t.memory_mb = (heap_bytes() - heap0) / 1e6;
  return t;
}

double tsc_frequency()
{
  using Clock = std::chrono::steady_clock;
  unsigned aux = 0;
  const auto t0 = Clock::now();
  const auto c0 = __rdtscp(&aux);
  while (Clock::now() - t0 < std::chrono::milliseconds(50)) {}
  const auto c1 = __rdtscp(&aux);
  return static_cast<double>(c1 - c0)
      / std::chrono::duration<double>(Clock::now() - t0).count();
}

double median(std::vector<double> v)
{
  std::ranges::sort(v);
  const std::size_t n = v.size();
  return n == 0    ? 0.0
      : n % 2 == 1 ? v[n / 2]
                   : 0.5 * (v[(n / 2) - 1] + v[n / 2]);
}

Json report(const std::vector<Totals>& runs, const Totals* chk, const Matrix& a)
{
  Json j;
  const Totals& t = runs.front();
  std::vector<double> tot;
  for (const auto& r : runs) {
    tot.push_back(r.total(r.sec));
  }
  const auto med = [&](auto pick)
  {
    std::vector<double> v;
    for (const auto& r : runs) {
      v.push_back(pick(r));
    }
    return median(v);
  };
  j["sec_median"] = median(tot);
  j["sec_min"] = *std::ranges::min_element(tot);
  j["cycles"] = med([](const Totals& r) { return r.total(r.cyc); });
  j["instructions"] = med([](const Totals& r) { return r.total(r.ins); });
  j["memory_mb"] = t.memory_mb;
  j["refactors"] = t.refactors;
  j["refused_updates"] = t.refused_updates;
  j["fill_ratio"] = t.fill_sum / std::max(1.0, t.basis_nnz_sum);
  j["fill_nnz"] = t.fill_sum / std::max<double>(1.0, t.refactors);
  j["kernel_dim"] = t.kernel_sum / std::max<double>(1.0, t.refactors);
  for (std::size_t p = 0; p < ph_count; ++p) {
    Json q;
    q["calls"] = t.calls[p];
    q["sec"] = med([p](const Totals& r) { return r.sec[p]; });
    q["cycles"] = med([p](const Totals& r) { return r.cyc[p]; });
    q["instructions"] = med([p](const Totals& r) { return r.ins[p]; });
    const double n = std::max<double>(1.0, t.calls[p]) * a.m;
    q["density_in"] = t.nnz_in[p] / n;
    q["density_out"] = t.nnz_out[p] / n;
    j["phases"][k_phase[p]] = q;
  }
  for (const auto& [k, v] : t.extra) {
    j["extra"][k] = v;
  }
  if (chk != nullptr) {
    j["check"] = {
        {"solves", chk->err_n},
        {"max_backward_error", chk->err_max},
        {"geomean_backward_error",
         std::pow(10.0, chk->err_log_sum / std::max<double>(1.0, chk->err_n))},
        {"above_1e-9", chk->err_bad},
    };
  }
  return j;
}

int run(int argc, char** argv)
{
  std::map<std::string, std::string> opt {
      {"--side", "both"},
      {"--reps", "3"},
      {"--cadence", "own"},
      {"--check", "0"},
      {"--tick-scale", "8"},
      {"--hint", "0"},
      {"--update-limit", "5000"},
      {"--name", ""},
      {"--class", ""},
      {"--json", ""},
      {"--mat", ""},
      {"--ops", ""},
  };
  for (int k = 1; k + 1 < argc; k += 2) {
    const auto it = opt.find(argv[k]);
    if (it == opt.end()) {
      throw std::runtime_error(std::string("unknown option ") + argv[k]);
    }
    it->second = argv[k + 1];
  }
  const Matrix a = read_matrix(opt["--mat"]);
  const Recording rec = read_ops(opt["--ops"], a.m);
  const int reps = std::max(1, std::stoi(opt["--reps"]));
  const int check = std::stoi(opt["--check"]);
  const bool own = opt["--cadence"] == "own";
  const double scale = std::stod(opt["--tick-scale"]);
  const int hint = std::stoi(opt["--hint"]);
  const int update_limit = std::stoi(opt["--update-limit"]);
  const bool hf = opt["--side"] != "gtlu";
  const bool gt = opt["--side"] != "hf";
  const Probe probe;
  const double hz = tsc_frequency();
  std::vector<Totals> th;
  std::vector<Totals> tg;
  const auto go_h = [&](int c)
  {
    return replay<HfSide>(a, rec, probe, own, scale, hint, update_limit, c, hz);
  };
  const auto go_g = [&](int c)
  {
    return replay<GtSide>(a, rec, probe, own, scale, hint, update_limit, c, hz);
  };
  for (int k = 0; k < reps; ++k) {  // interleaved, order swapped
    for (int s = 0; s < 2; ++s) {
      if ((s + k) % 2 == 0 && hf) {
        th.push_back(go_h(0));
      }
      if ((s + k) % 2 == 1 && gt) {
        tg.push_back(go_g(0));
      }
    }
  }
  Json j;
  j["name"] = opt["--name"].empty() ? opt["--ops"] : opt["--name"];
  j["class"] = opt["--class"];
  j["cadence"] = opt["--cadence"];
  j["rows"] = a.m;
  j["cols"] = a.n;
  j["updates_before"] = rec.updates_before;
  j["updates"] = rec.updates;
  j["reps"] = reps;
  j["counters"] = probe.counters();
  if (hf) {
    Totals c;
    if (check > 0) {
      c = go_h(check);
    }
    j["hfactor"] = report(th, check > 0 ? &c : nullptr, a);
  }
  if (gt) {
    Totals c;
    if (check > 0) {
      c = go_g(check);
    }
    j["gtlu"] = report(tg, check > 0 ? &c : nullptr, a);
  }
  const std::string text = j.dump(1);
  if (opt["--json"].empty()) {
    std::puts(text.c_str());
  } else {
    std::ofstream(opt["--json"]) << text << '\n';
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "lu_replay: %s\n", e.what());
    return 1;
  }
}
