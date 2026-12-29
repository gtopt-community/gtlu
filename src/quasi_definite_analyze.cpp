// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      quasi_definite_analyze.cpp
 * @brief     Analysis of the quasi-definite L D L^T: reduction, order,
 *            supernodes, panels, updates and the parallel partition
 * @date      Thu Dec 24 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * Elimination tree with path compression (Liu, SIAM J. Matrix Anal.
 * Appl. 11(1), 1990); column counts by walking the row subtrees; merging
 * of a supernode into its parent when the zeros it stores are few
 * (Ashcraft and Grimes, ACM TOMS 15(4), 1989).
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <gtlu/quasi_definite.hpp>
#include <gtlu/sparse_chol.hpp>

#include "quasi_definite_internal.hpp"

namespace gtlu::qd
{

namespace
{

/// A solve costs about this many flops per entry of L compared with the
/// flops of the factor, five solves with refinement per factor.
constexpr double solve_weight = 64.0;

// ---------------------------------------------------------------------
// The reduction
// ---------------------------------------------------------------------

/// Which columns of the first block the reduction c eliminates.
std::vector<char> eliminated_columns(const std::vector<Index>& ptr,
                                     const std::vector<Index>& row,
                                     Index n1,
                                     Index c)
{
  std::vector<char> elim(at(n1), 1);
  for (Index j = 0; j < n1; ++j) {
    if (ptr[at(j) + 1] - ptr[at(j)] - 1 > c) {
      elim[at(j)] = 0;
    }
    for (Index q = ptr[at(j)]; q < ptr[at(j) + 1]; ++q) {
      // coupled to another row of the first block: both stay
      if (const Index i = row[at(q)]; i != j && i < n1) {
        elim[at(j)] = 0;
        elim[at(i)] = 0;
      }
    }
  }
  if (c <= 0) {
    std::ranges::fill(elim, 0);
  }
  return elim;
}

/// Adjacency (both triangles and the diagonal, rows ascending) of the
/// reduced system; `id` row of K -> its row (-1: eliminated).
struct Adjacency
{
  Index m {0};
  std::vector<Index> ptr {};
  std::vector<Index> row {};
  std::vector<Index> id {};
  std::vector<Index> origin {};
};

/// nullopt-like: m = -1 when the products would be too many to index.
Adjacency reduce_pattern(const std::vector<Index>& ptr,
                         const std::vector<Index>& row,
                         Index n,
                         Index n1,
                         const std::vector<char>& elim)
{
  Adjacency g;
  g.id.assign(at(n), -1);
  for (Index i = 0; i < n; ++i) {
    if (i >= n1 || elim[at(i)] == 0) {
      g.id[at(i)] = g.m++;
      g.origin.push_back(i);
    }
  }
  // per reduced row, the columns of K that connect it
  std::vector<std::int64_t> cnt(at(g.m) + 1, 0);
  double products = 0.0;
  for (Index j = 0; j < n; ++j) {
    const bool e = j < n1 && elim[at(j)] != 0;
    const double l = ptr[at(j) + 1] - ptr[at(j)] - 1;
    products += e ? l * l : 2.0 * l;
    for (Index q = ptr[at(j)]; q < ptr[at(j) + 1]; ++q) {
      if (const Index i = row[at(q)]; i != j) {
        ++cnt[at(g.id[at(i)]) + 1];
        if (!e) {
          ++cnt[at(g.id[at(j)]) + 1];
        }
      }
    }
  }
  if (products > 2.0e9) {
    g.m = -1;
    return g;
  }
  std::partial_sum(cnt.begin(), cnt.end(), cnt.begin());
  // entry >= 0: the row itself; -1 - j: all the rows of column j
  std::vector<Index> link(at(cnt.back()));
  {
    std::vector<std::int64_t> next(cnt.begin(), cnt.end() - 1);
    for (Index j = 0; j < n; ++j) {
      const bool e = j < n1 && elim[at(j)] != 0;
      for (Index q = ptr[at(j)]; q < ptr[at(j) + 1]; ++q) {
        if (const Index i = row[at(q)]; i != j) {
          const Index a = g.id[at(i)];
          link[at(next[at(a)]++)] = e ? -1 - j : g.id[at(j)];
          if (!e) {
            link[at(next[at(g.id[at(j)])]++)] = a;
          }
        }
      }
    }
  }
  std::vector<Index> mark(at(g.m), -1);
  std::vector<std::int64_t> fptr(at(g.m) + 1, 0);
  std::vector<Index> frow;
  frow.reserve(link.size() + at(g.m));
  for (Index a = 0; a < g.m; ++a) {
    const auto add = [&](Index b)
    {
      if (mark[at(b)] != a) {
        mark[at(b)] = a;
        frow.push_back(b);
      }
    };
    add(a);
    for (std::int64_t t = cnt[at(a)]; t < cnt[at(a) + 1]; ++t) {
      const Index v = link[at(t)];
      if (v >= 0) {
        add(v);
        continue;
      }
      const Index j = -1 - v;
      for (Index q = ptr[at(j)]; q < ptr[at(j) + 1]; ++q) {
        if (row[at(q)] != j) {
          add(g.id[at(row[at(q)])]);
        }
      }
    }
    fptr[at(a) + 1] = static_cast<std::int64_t>(frow.size());
  }
  if (fptr.back() > std::numeric_limits<Index>::max()) {
    g.m = -1;
    return g;
  }
  // the pattern is symmetric: its transpose is itself with sorted rows
  g.ptr.assign(fptr.begin(), fptr.end());
  g.row.resize(frow.size());
  std::vector<Index> next(g.ptr.begin(), g.ptr.end() - 1);
  for (Index a = 0; a < g.m; ++a) {
    for (std::int64_t t = fptr[at(a)]; t < fptr[at(a) + 1]; ++t) {
      g.row[at(next[at(frow[at(t)])]++)] = a;
    }
  }
  return g;
}

Pattern to_pattern(const Adjacency& g)
{
  Pattern p;
  p.n = g.m;
  p.col_ptr = IndexVector<Index>(g.ptr.begin(), g.ptr.end());
  p.row_idx = IndexVector<Index>(g.row.begin(), g.row.end());
  return p;
}

// ---------------------------------------------------------------------
// Orders
// ---------------------------------------------------------------------

[[nodiscard]] bool is_permutation_of(const std::vector<Index>& p, Index m)
{
  if (p.size() != at(m)) {
    return false;
  }
  std::vector<char> seen(at(m), 0);
  for (const Index v : p) {
    if (v < 0 || v >= m || seen[at(v)] != 0) {
      return false;
    }
    seen[at(v)] = 1;
  }
  return true;
}

/// Elimination tree and column counts of an order, postordered.
struct Tree
{
  std::vector<Index> perm {};  ///< new -> old
  std::vector<Index> parent {};
  std::vector<Index> below {};  ///< entries of L below the diagonal
  double nnz {0.0};
  double flops {0.0};
  [[nodiscard]] double cost() const noexcept
  {
    return flops + (solve_weight * nnz);
  }
};

std::vector<Index> etree_of(const Adjacency& g, const std::vector<Index>& perm)
{
  std::vector<Index> inv(at(g.m));
  for (Index k = 0; k < g.m; ++k) {
    inv[at(perm[at(k)])] = k;
  }
  std::vector<Index> parent(at(g.m), -1);
  std::vector<Index> anc(at(g.m), -1);
  for (Index k = 0; k < g.m; ++k) {
    const Index o = perm[at(k)];
    for (Index q = g.ptr[at(o)]; q < g.ptr[at(o) + 1]; ++q) {
      for (Index i = inv[at(g.row[at(q)])]; i != -1 && i < k;) {
        const Index next = anc[at(i)];
        anc[at(i)] = k;
        if (next == -1) {
          parent[at(i)] = k;
        }
        i = next;
      }
    }
  }
  return parent;
}

/// Children lists, first child ascending.
struct Children
{
  std::vector<Index> head, next;
  explicit Children(const std::vector<Index>& parent)
      : head(parent.size() + 1, -1)
      , next(parent.size(), -1)
  {
    const auto n = static_cast<Index>(parent.size());
    for (Index k = n; k-- > 0;) {
      const Index p = parent[at(k)] < 0 ? n : parent[at(k)];
      next[at(k)] = head[at(p)];
      head[at(p)] = k;
    }
  }
};

std::vector<Index> postorder(const std::vector<Index>& parent)
{
  const auto n = static_cast<Index>(parent.size());
  Children ch(parent);
  std::vector<Index> post;
  post.reserve(parent.size());
  std::vector<Index> stack;
  for (Index r = ch.head[at(n)]; r != -1; r = ch.next[at(r)]) {
    stack.push_back(r);
    while (!stack.empty()) {
      const Index k = stack.back();
      if (const Index c = ch.head[at(k)]; c != -1) {
        ch.head[at(k)] = ch.next[at(c)];
        stack.push_back(c);
      } else {
        post.push_back(k);
        stack.pop_back();
      }
    }
  }
  return post;
}

Tree analyse_order(const Adjacency& g, const std::vector<Index>& order)
{
  Tree t;
  const std::vector<Index> post = postorder(etree_of(g, order));
  t.perm.resize(at(g.m));
  for (Index k = 0; k < g.m; ++k) {
    t.perm[at(k)] = order[at(post[at(k)])];
  }
  t.parent = etree_of(g, t.perm);
  std::vector<Index> inv(at(g.m));
  for (Index k = 0; k < g.m; ++k) {
    inv[at(t.perm[at(k)])] = k;
  }
  t.below.assign(at(g.m), 0);
  std::vector<Index> mark(at(g.m), -1);
  for (Index k = 0; k < g.m; ++k) {
    mark[at(k)] = k;
    const Index o = t.perm[at(k)];
    for (Index q = g.ptr[at(o)]; q < g.ptr[at(o) + 1]; ++q) {
      for (Index i = inv[at(g.row[at(q)])]; i < k && mark[at(i)] != k;
           i = t.parent[at(i)])
      {
        ++t.below[at(i)];
        mark[at(i)] = k;
      }
    }
  }
  for (const Index c : t.below) {
    t.nnz += c + 1.0;
    t.flops += static_cast<double>(c) * (c + 1.0);
  }
  return t;
}

// ---------------------------------------------------------------------
// Supernodes
// ---------------------------------------------------------------------

/// Zeros accepted in a merged supernode of width w, as a share of what it
/// stores: narrow ones gain most from being merged.
double zeros_allowed(double w, double scale)
{
  if (w <= 4.0) {
    return 0.5 * scale;
  }
  if (w <= 16.0) {
    return 0.25 * scale;
  }
  if (w <= 64.0) {
    return 0.1 * scale;
  }
  return 0.03 * scale;
}

double trapezoid(double w, double r)
{
  return (w * (w + 1.0) / 2.0) + (w * r);
}

/// The final order and the supernodes over it: columns [first[s],
/// first[s + 1]) with `parent` among them.
struct Supernodes
{
  std::vector<Index> perm {};  ///< new -> old of the reduced system
  std::vector<Index> first {};
  std::vector<Index> parent {};
};

Supernodes find_supernodes(const Tree& t, double merge)
{
  const auto m = static_cast<Index>(t.perm.size());
  std::vector<Index> of(at(m));
  std::vector<Index> width;
  std::vector<Index> below;
  std::vector<Index> last;
  for (Index k = 0; k < m; ++k) {
    if (k > 0 && t.parent[at(k) - 1] == k
        && t.below[at(k) - 1] == t.below[at(k)] + 1)
    {
      ++width.back();
      below.back() = t.below[at(k)];
      last.back() = k;
    } else {
      width.push_back(1);
      below.push_back(t.below[at(k)]);
      last.push_back(k);
    }
    of[at(k)] = static_cast<Index>(width.size()) - 1;
  }
  const auto ns = static_cast<Index>(width.size());
  std::vector<Index> parent(at(ns), -1);
  std::vector<double> nnz(at(ns));
  for (Index s = 0; s < ns; ++s) {
    if (const Index p = t.parent[at(last[at(s)])]; p >= 0) {
      parent[at(s)] = of[at(p)];
    }
    nnz[at(s)] = trapezoid(width[at(s)], below[at(s)]);
  }
  // merge children into parents, parents ascending: when s is a parent its
  // children have taken theirs already
  std::vector<Index> into(at(ns), -1);
  if (merge > 0.0) {
    const Children ch(parent);
    std::vector<std::pair<double, Index>> order;
    for (Index p = 0; p < ns; ++p) {
      order.clear();
      for (Index c = ch.head[at(p)]; c != -1; c = ch.next[at(c)]) {
        // fewest new zeros first
        order.emplace_back(static_cast<double>(width[at(c)])
                               * (width[at(p)] + below[at(p)] - below[at(c)]),
                           c);
      }
      std::ranges::sort(order);
      for (const auto& [zeros, c] : order) {
        const double w = static_cast<double>(width[at(c)]) + width[at(p)];
        const double all = trapezoid(w, below[at(p)]);
        const double have = nnz[at(c)] + nnz[at(p)];
        if (all - have <= zeros_allowed(w, merge) * all) {
          into[at(c)] = p;
          width[at(p)] += width[at(c)];
          nnz[at(p)] = have;
        }
      }
    }
  }
  for (Index s = ns; s-- > 0;) {
    if (into[at(s)] >= 0 && into[at(into[at(s)])] >= 0) {
      into[at(s)] = into[at(into[at(s)])];
    }
  }
  // the merged tree, its postorder, and the columns of each in order
  const auto rep = [&](Index s) { return into[at(s)] < 0 ? s : into[at(s)]; };
  std::vector<Index> number(at(ns), -1);
  std::vector<Index> reps;
  for (Index s = 0; s < ns; ++s) {
    if (into[at(s)] < 0) {
      number[at(s)] = static_cast<Index>(reps.size());
      reps.push_back(s);
    }
  }
  std::vector<Index> rparent(reps.size(), -1);
  for (std::size_t r = 0; r < reps.size(); ++r) {
    if (const Index p = parent[at(reps[r])]; p >= 0) {
      rparent[r] = number[at(rep(p))];
    }
  }
  const std::vector<Index> post = postorder(rparent);
  std::vector<Index> pos(reps.size());
  Supernodes out;
  out.first.assign(reps.size() + 1, 0);
  out.parent.assign(reps.size(), -1);
  for (std::size_t k = 0; k < post.size(); ++k) {
    pos[at(post[k])] = static_cast<Index>(k);
    out.first[k + 1] = out.first[k] + width[at(reps[at(post[k])])];
  }
  for (std::size_t r = 0; r < reps.size(); ++r) {
    if (rparent[r] >= 0) {
      out.parent[at(pos[r])] = pos[at(rparent[r])];
    }
  }
  out.perm.resize(at(m));
  std::vector<Index> next(out.first.begin(), out.first.end() - 1);
  for (Index k = 0; k < m; ++k) {
    const Index s = pos[at(number[at(rep(of[at(k)]))])];
    out.perm[at(next[at(s)]++)] = t.perm[at(k)];
  }
  return out;
}

/// Rows below each supernode, ascending.
std::vector<std::vector<Index>> structures(const Adjacency& g,
                                           const Supernodes& sn)
{
  const std::size_t ns = sn.parent.size();
  std::vector<Index> inv(at(g.m));
  for (Index k = 0; k < g.m; ++k) {
    inv[at(sn.perm[at(k)])] = k;
  }
  std::vector<std::vector<Index>> rows(ns);
  const Children ch(sn.parent);
  std::vector<Index> mark(at(g.m), -1);
  for (std::size_t s = 0; s < ns; ++s) {
    const Index end = sn.first[s + 1];
    const auto id = static_cast<Index>(s);
    auto& out = rows[s];
    const auto add = [&](Index r)
    {
      if (r >= end && mark[at(r)] != id) {
        mark[at(r)] = id;
        out.push_back(r);
      }
    };
    for (Index k = sn.first[s]; k < end; ++k) {
      const Index o = sn.perm[at(k)];
      for (Index q = g.ptr[at(o)]; q < g.ptr[at(o) + 1]; ++q) {
        add(inv[at(g.row[at(q)])]);
      }
    }
    for (Index c = ch.head[s]; c != -1; c = ch.next[at(c)]) {
      for (const Index r : rows[at(c)]) {
        add(r);
      }
    }
    std::ranges::sort(out);
  }
  return rows;
}

// ---------------------------------------------------------------------
// Panels, updates, partition
// ---------------------------------------------------------------------

/// The panels in factor order, their rows, their place in L and the
/// updates each one gathers.  Returns the parent panel of each.
std::vector<Index> build_panels(Symbolic::Data& d,
                                const Supernodes& sn,
                                const std::vector<std::vector<Index>>& below)
{
  std::vector<Index> of(at(d.m));
  for (std::size_t s = 0; s < below.size(); ++s) {
    const Index w = sn.first[s + 1] - sn.first[s];
    const Index parts = (w + d.opts.max_panel - 1) / d.opts.max_panel;
    Index c = sn.first[s];
    for (Index p = 0; p < parts; ++p) {
      const Index pw = (w / parts) + (p < w % parts ? 1 : 0);
      Panel q {};
      q.first = c;
      q.width = pw;
      q.bundle = -1;
      q.rows = static_cast<std::int64_t>(d.rows.size());
      for (Index r = c + pw; r < sn.first[s + 1]; ++r) {
        d.rows.push_back(r);
      }
      d.rows.insert(d.rows.end(), below[s].begin(), below[s].end());
      q.below =
          static_cast<Index>(static_cast<std::int64_t>(d.rows.size()) - q.rows);
      const std::int64_t h = std::int64_t {pw} + q.below;
      // columns on cache lines once they are long enough to matter
      q.ld = h >= 16 ? (h + 7) / 8 * 8 : h;
      if (h >= 16) {
        d.l_size = (d.l_size + 7) / 8 * 8;
      }
      q.values = d.l_size;
      d.l_size += q.ld * pw;
      d.stored_l += at((std::int64_t {pw} * (pw + 1) / 2)
                       + (std::int64_t {pw} * q.below));
      d.max_below = std::max(d.max_below, q.below);
      std::fill_n(of.begin() + c, pw, static_cast<Index>(d.panels.size()));
      d.panels.push_back(q);
      c += pw;
    }
  }
  const std::size_t np = d.panels.size();
  std::vector<Index> parent(np, -1);
  d.update_ptr.assign(np + 1, 0);
  const auto segments = [&](const auto& visit)
  {
    for (std::size_t s = 0; s < np; ++s) {
      const Panel& p = d.panels[s];
      const Index* r = d.rows.data() + p.rows;
      for (Index i = 0; i < p.below;) {
        const Index t = of[at(r[i])];
        const Index end = d.panels[at(t)].first + d.panels[at(t)].width;
        Index e = i + 1;
        while (e < p.below && r[e] < end) {
          ++e;
        }
        visit(static_cast<Index>(s), t, i, e);
        i = e;
      }
    }
  };
  segments(
      [&](Index s, Index t, Index i, Index)
      {
        ++d.update_ptr[at(t) + 1];
        if (i == 0) {
          parent[at(s)] = t;
        }
      });
  std::partial_sum(
      d.update_ptr.begin(), d.update_ptr.end(), d.update_ptr.begin());
  d.updates.resize(at(d.update_ptr.back()));
  std::vector<std::int64_t> next(d.update_ptr.begin(), d.update_ptr.end() - 1);
  segments(
      [&](Index s, Index t, Index i, Index e)
      {
        d.updates[at(next[at(t)]++)] =
            Update {.source = s, .first = i, .last = e};
      });
  return parent;
}

/// Whole subtrees grouped into bundles of similar work; what is above them
/// is the top.  Depends on the matrix only, never on the threads.
void partition(Symbolic::Data& d, const std::vector<Index>& parent)
{
  const std::size_t np = d.panels.size();
  std::vector<double> cost(np, 0.0);
  double total = 0.0;
  for (std::size_t s = 0; s < np; ++s) {
    const Panel& p = d.panels[s];
    const double w = p.width;
    const double h = w + p.below;
    const double own = (w * h * h) + (solve_weight * w * h) + 500.0;
    cost[s] += own;
    total += own;
    if (parent[s] >= 0) {
      cost[at(parent[s])] += cost[s];
    }
  }
  const double piece = std::max(total / 32.0, 4.0e6);
  std::vector<char> inside(np, 0);  // in a subtree small enough
  std::vector<Index> root(np, -1);
  double open = 0.0;
  const Children ch(parent);
  for (std::size_t s = np; s-- > 0;) {
    const Index p = parent[s];
    if (p >= 0 && inside[at(p)] != 0) {
      inside[s] = 1;
      root[s] = root[at(p)];
    } else if (cost[s] <= piece) {
      inside[s] = 1;
      root[s] = static_cast<Index>(s);
    }
  }
  // roots ascending, packed in turn
  std::vector<Index> bundle(np, -1);
  for (std::size_t s = 0; s < np; ++s) {
    if (std::cmp_not_equal(root[s], s)) {
      continue;
    }
    if (d.bundles.empty() || open + cost[s] > piece) {
      d.bundles.emplace_back();
      open = 0.0;
    }
    open += cost[s];
    bundle[s] = static_cast<Index>(d.bundles.size()) - 1;
  }
  for (std::size_t s = 0; s < np; ++s) {
    if (inside[s] != 0) {
      const Index b = bundle[at(root[s])];
      d.panels[s].bundle = b;
      d.bundles[at(b)].push_back(static_cast<Index>(s));
    } else {
      d.top.push_back(static_cast<Index>(s));
      d.max_blocks = std::max(d.max_blocks, solve_blocks(d.panels[s]));
    }
  }
  // the rows a bundle touches outside itself get an accumulator
  std::vector<Index> of(at(d.m));
  for (std::size_t s = 0; s < np; ++s) {
    std::fill_n(
        of.begin() + d.panels[s].first, d.panels[s].width, d.panels[s].bundle);
  }
  d.solve_rows = d.rows;
  d.ext_ptr.assign(1, 0);
  std::vector<Index> slot(at(d.m), -1);
  for (std::size_t b = 0; b < d.bundles.size(); ++b) {
    const std::size_t start = d.ext_rows.size();
    for (const Index s : d.bundles[b]) {
      const Panel& p = d.panels[at(s)];
      for (std::int64_t q = p.rows; q < p.rows + p.below; ++q) {
        const Index r = d.rows[at(q)];
        if (std::cmp_equal(of[at(r)], b)) {
          continue;
        }
        if (slot[at(r)] < 0) {
          slot[at(r)] = static_cast<Index>(d.ext_rows.size());
          d.ext_rows.push_back(r);
        }
        d.solve_rows[at(q)] = d.m + slot[at(r)];
      }
    }
    for (std::size_t e = start; e < d.ext_rows.size(); ++e) {
      slot[at(d.ext_rows[e])] = -1;
    }
    d.ext_ptr.push_back(static_cast<std::int64_t>(d.ext_rows.size()));
  }
}

/// The eliminated columns packed, and what each entry of the reduced
/// matrix is the sum of.
void build_values(Symbolic::Data& d, const std::vector<char>& elim)
{
  // columns that touch neighbouring rows of the factor follow each other
  std::vector<std::pair<Index, Index>> order;
  for (Index j = 0; j < d.n1; ++j) {
    if (elim[at(j)] != 0) {
      Index low = d.m;
      for (Index q = d.col_ptr[at(j)] + 1; q < d.col_ptr[at(j) + 1]; ++q) {
        low = std::min(low, d.position[at(d.row_idx[at(q)])]);
      }
      order.emplace_back(low, j);
    }
  }
  std::ranges::sort(order);
  d.elim_ptr.assign(1, 0);
  for (const auto& [low, j] : order) {
    d.elim.push_back(j);
    for (Index q = d.col_ptr[at(j)] + 1; q < d.col_ptr[at(j) + 1]; ++q) {
      d.elim_rows.push_back(d.position[at(d.row_idx[at(q)])]);
      d.elim_slot.push_back(q);
    }
    d.elim_ptr.push_back(static_cast<std::int64_t>(d.elim_rows.size()));
  }

  d.by_row_ptr.assign(at(d.m) + 1, 0);
  for (const Index r : d.elim_rows) {
    ++d.by_row_ptr[at(r) + 1];
  }
  std::partial_sum(
      d.by_row_ptr.begin(), d.by_row_ptr.end(), d.by_row_ptr.begin());
  d.by_row.resize(d.elim_rows.size());
  d.by_row_col.resize(d.elim_rows.size());
  {
    std::vector<std::int64_t> next(d.by_row_ptr.begin(),
                                   d.by_row_ptr.end() - 1);
    for (std::size_t e = 0; e < d.elim.size(); ++e) {
      for (std::int64_t q = d.elim_ptr[e]; q < d.elim_ptr[e + 1]; ++q) {
        const auto k = at(next[at(d.elim_rows[at(q)])]++);
        d.by_row[k] = static_cast<Index>(q);
        d.by_row_col[k] = d.elim[e];
      }
    }
  }

  // every term: a copied slot of K (right -1) or a product
  const auto terms = [&](const auto& visit)
  {
    for (Index j = 0; j < d.n; ++j) {
      if (j >= d.n1 || elim[at(j)] == 0) {
        for (Index q = d.col_ptr[at(j)]; q < d.col_ptr[at(j) + 1]; ++q) {
          visit(d.position[at(d.row_idx[at(q)])],
                d.position[at(j)],
                q,
                Index {-1});
        }
      }
    }
    for (std::size_t e = 0; e < d.elim.size(); ++e) {
      for (std::int64_t p = d.elim_ptr[e]; p < d.elim_ptr[e + 1]; ++p) {
        for (std::int64_t q = p; q < d.elim_ptr[e + 1]; ++q) {
          visit(d.elim_rows[at(p)],
                d.elim_rows[at(q)],
                static_cast<Index>(p),
                static_cast<Index>(q));
        }
      }
    }
  };
  std::vector<std::int64_t> cnt(at(d.m) + 1, 0);
  terms([&](Index r, Index c, Index, Index) { ++cnt[at(std::min(r, c)) + 1]; });
  std::partial_sum(cnt.begin(), cnt.end(), cnt.begin());
  struct Term
  {
    Index row, left, right;
  };
  std::vector<Term> all(at(cnt.back()));
  {
    std::vector<std::int64_t> next(cnt.begin(), cnt.end() - 1);
    terms(
        [&](Index r, Index c, Index left, Index right)
        {
          all[at(next[at(std::min(r, c))]++)] =
              Term {.row = std::max(r, c), .left = left, .right = right};
        });
  }
  d.kp.assign(1, 0);
  d.pp.assign(1, 0);
  for (Index c = 0; c < d.m; ++c) {
    const auto begin = all.begin() + cnt[at(c)];
    const auto end = all.begin() + cnt[at(c) + 1];
    std::ranges::stable_sort(begin, end, {}, &Term::row);
    for (auto t = begin; t != end; ++t) {
      if (t == begin || t->row != (t - 1)->row) {
        d.ki.push_back(t->row);
        d.source.push_back(-1);
        d.pp.push_back(d.pp.back());
      }
      if (t->right < 0) {
        d.source.back() = t->left;
      } else {
        d.left.push_back(t->left);
        d.right.push_back(t->right);
        ++d.pp.back();
      }
    }
    d.kp.push_back(static_cast<std::int64_t>(d.ki.size()));
  }
}

[[nodiscard]] const detail::qd::Kernels* pick_kernels(Simd want)
{
  bool has2 = false;
  bool has512 = false;
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
  has2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  has512 = __builtin_cpu_supports("avx512f");
#endif
  const auto* k2 = has2 ? detail::qd::avx2_kernels() : nullptr;
  const auto* k512 = has512 ? detail::qd::avx512_kernels() : nullptr;
  switch (want) {
    case Simd::portable:
      return &detail::qd::portable_kernels();
    case Simd::avx2:
      return k2;
    case Simd::avx512:
      return k512;
    case Simd::automatic:
      break;
  }
  // AVX-512 needs fewer cycles, but the clock it runs at costs more than
  // that on small fronts and in every solve: only on request
  return k2 != nullptr ? k2 : &detail::qd::portable_kernels();
}

/// Empty when `lower` is a valid lower triangle with its diagonal.
std::string check_pattern(const Pattern& a, Index n1)
{
  if (a.n < 0 || n1 < 0 || n1 > a.n) {
    return "bad size";
  }
  if (a.col_ptr.size() != a.n + 1 || a.col_ptr[0] != 0
      || a.col_ptr[a.n] != a.row_idx.size())
  {
    return "bad column pointers";
  }
  for (Index j = 0; j < a.n; ++j) {
    const Index b = a.col_ptr[j];
    const Index e = a.col_ptr[j + 1];
    if (b >= e || e > a.row_idx.size() || a.row_idx[b] != j) {
      return "column " + std::to_string(j)
          + " does not start with its diagonal";
    }
    for (Index q = b + 1; q < e; ++q) {
      if (a.row_idx[q] <= a.row_idx[q - 1] || a.row_idx[q] >= a.n) {
        return "rows of column " + std::to_string(j) + " out of order";
      }
    }
  }
  return {};
}

std::string_view check_options(const Options& o)
{
  if (o.reduction < 0) {
    return "reduction must be >= 0";
  }
  if (const double a = o.pivot_threshold; std::isnan(a) || a <= 0.0 || a >= 1.0)
  {
    return "pivot_threshold must be in (0, 1)";
  }
  if (o.max_panel < 1 || o.max_panel > 256) {
    return "max_panel must be in [1, 256]";
  }
  if (!(o.merge >= 0.0) || !std::isfinite(o.merge)) {
    return "merge must be finite and >= 0";
  }
  if (o.max_threads < 1) {
    return "max_threads must be >= 1";
  }
  return {};
}

struct Reduced
{
  Index c {0};
  std::vector<char> elim {};
  Adjacency g {};
  Tree tree {};
};

Expected<SymbolicPtr> analyze_checked(const Pattern& lower,
                                      Index n1,
                                      const Options& opts,
                                      const detail::qd::Kernels* kernels)
{
  auto data = std::make_unique<Symbolic::Data>();
  Symbolic::Data& d = *data;
  d.n = lower.n;
  d.n1 = n1;
  d.opts = opts;
  d.kernels = kernels;
  d.col_ptr.assign(lower.col_ptr.begin(), lower.col_ptr.end());
  d.row_idx.assign(lower.row_idx.begin(), lower.row_idx.end());

  const bool use_amd = opts.amd || opts.orderings.empty();
  Reduced best;
  best.c = n1 == 0 ? 0 : opts.reduction;
  best.elim = eliminated_columns(d.col_ptr, d.row_idx, n1, best.c);
  best.g = reduce_pattern(d.col_ptr, d.row_idx, d.n, n1, best.elim);
  if (best.g.m < 0) {
    return qd_error(Status::invalid, "the reduced system is too large");
  }
  std::vector<Index> given = opts.permutation;
  if (given.empty() && best.g.m > 0) {
    const Pattern full = to_pattern(best.g);
    given =
        use_amd ? chol::amd_order(full, 10.0) : opts.orderings.front()(full);
  }
  if (!is_permutation_of(given, best.g.m)) {
    return qd_error(Status::invalid, "the order is not a permutation");
  }
  best.tree = analyse_order(best.g, given);
  if (opts.permutation.empty() && best.g.m > 0) {
    const Pattern full = to_pattern(best.g);
    for (std::size_t k = use_amd ? 0 : 1; k < opts.orderings.size(); ++k) {
      const std::vector<Index> order = opts.orderings[k](full);
      if (order.empty()) {
        continue;
      }
      if (!is_permutation_of(order, best.g.m)) {
        return qd_error(Status::invalid, "the order is not a permutation");
      }
      if (Tree t = analyse_order(best.g, order); t.cost() < best.tree.cost()) {
        best.tree = std::move(t);
      }
    }
  }
  d.reduction = best.c;
  d.m = best.g.m;
  d.nnz_l = static_cast<std::size_t>(best.tree.nnz);
  d.flops = best.tree.flops;
  const Supernodes sn = find_supernodes(best.tree, opts.merge);
  d.position.assign(at(d.n), -1);
  d.origin.resize(at(d.m));
  for (Index k = 0; k < d.m; ++k) {
    const Index o = best.g.origin[at(sn.perm[at(k)])];
    d.origin[at(k)] = o;
    d.position[at(o)] = k;
    d.kept += o < n1 ? 1 : 0;
  }
  const std::vector<Index> parent = build_panels(d, sn, structures(best.g, sn));
  partition(d, parent);
  build_values(d, best.elim);
  if (std::int64_t {d.m} + static_cast<std::int64_t>(d.ext_rows.size())
      > std::numeric_limits<Index>::max())
  {
    return qd_error(Status::invalid, "too large for the index type");
  }
  return std::make_shared<const Symbolic>(std::move(data));
}

template<class T>
std::size_t bytes_of(const std::vector<T>& v) noexcept
{
  return v.capacity() * sizeof(T);
}

}  // namespace

Expected<ReducedPattern> reduced_pattern(const Pattern& lower,
                                         Index n1,
                                         Index reduction)
{
  if (const std::string bad = check_pattern(lower, n1); !bad.empty()) {
    return qd_error(Status::invalid, bad);
  }
  const std::vector<Index> ptr(lower.col_ptr.begin(), lower.col_ptr.end());
  const std::vector<Index> row(lower.row_idx.begin(), lower.row_idx.end());
  Adjacency g = reduce_pattern(
      ptr, row, lower.n, n1, eliminated_columns(ptr, row, n1, reduction));
  if (g.m < 0) {
    return qd_error(Status::invalid, "the reduced system is too large");
  }
  ReducedPattern out;
  out.full = to_pattern(g);
  out.origin = std::move(g.origin);
  return out;
}

Expected<SymbolicPtr> analyze(const Pattern& lower,
                              Index n1,
                              const Options& opts)
{
  if (const std::string bad {check_options(opts)}; !bad.empty()) {
    return qd_error(Status::invalid, bad);
  }
  if (const std::string bad = check_pattern(lower, n1); !bad.empty()) {
    return qd_error(Status::invalid, bad);
  }
  const detail::qd::Kernels* kernels = pick_kernels(opts.simd);
  if (kernels == nullptr) {
    return qd_error(Status::unavailable, "no such vectors on this host");
  }
  try {
    return analyze_checked(lower, n1, opts, kernels);
  } catch (const std::bad_alloc&) {
    return qd_error(Status::out_of_memory, "out of memory in the analysis");
  }
}

Symbolic::Symbolic(std::unique_ptr<const Data> data) noexcept
    : m_data_(std::move(data))
{
}
Symbolic::~Symbolic() = default;

Index Symbolic::n() const noexcept
{
  return m_data_->n;
}
Index Symbolic::n1() const noexcept
{
  return m_data_->n1;
}
Index Symbolic::reduction() const noexcept
{
  return m_data_->reduction;
}
Index Symbolic::eliminated() const noexcept
{
  return static_cast<Index>(m_data_->elim.size());
}
Index Symbolic::reduced_n() const noexcept
{
  return m_data_->m;
}
std::span<const Index> Symbolic::origin() const noexcept
{
  return m_data_->origin;
}
std::size_t Symbolic::nnz_l() const noexcept
{
  return m_data_->nnz_l;
}
std::size_t Symbolic::stored_l() const noexcept
{
  return m_data_->stored_l;
}
double Symbolic::flops() const noexcept
{
  return m_data_->flops;
}
Index Symbolic::panels() const noexcept
{
  return static_cast<Index>(m_data_->panels.size());
}
std::string_view Symbolic::kernels() const noexcept
{
  return m_data_->kernels->name;
}
std::size_t Symbolic::bytes() const noexcept
{
  const Data& d = *m_data_;
  std::size_t b = sizeof(Data) + bytes_of(d.col_ptr) + bytes_of(d.row_idx)
      + bytes_of(d.kp) + bytes_of(d.ki) + bytes_of(d.position)
      + bytes_of(d.origin) + bytes_of(d.source) + bytes_of(d.pp)
      + bytes_of(d.left) + bytes_of(d.right) + bytes_of(d.elim)
      + bytes_of(d.elim_ptr) + bytes_of(d.elim_rows) + bytes_of(d.elim_slot)
      + bytes_of(d.by_row_ptr) + bytes_of(d.by_row) + bytes_of(d.by_row_col)
      + bytes_of(d.panels) + bytes_of(d.rows) + bytes_of(d.solve_rows)
      + bytes_of(d.update_ptr) + bytes_of(d.updates) + bytes_of(d.top)
      + bytes_of(d.ext_ptr) + bytes_of(d.ext_rows);
  for (const auto& v : d.bundles) {
    b += bytes_of(v);
  }
  return b;
}

}  // namespace gtlu::qd
