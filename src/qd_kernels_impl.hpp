// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      qd_kernels_impl.hpp
 * @brief     Internal: the kernels of qd_kernels.hpp, included by one source
 *            file per instruction set (GTLU_QD_VL doubles per vector)
 * @date      Thu Dec 24 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * No standard C++ header may be included here or by those files: an inline
 * function compiled with wider instructions could be the copy the linker
 * keeps for the whole program.
 *
 * - matrix product: blocks of MR x NR kept in registers (Goto and van de
 *   Geijn, "Anatomy of high-performance matrix multiplication", ACM TOMS
 *   34(3), 2008); k is at most the panel width, so there is no blocking
 *   in k, and a slice of `a` is packed only when it is reused enough.
 * - diagonal block: partial pivoting with 1x1 and 2x2 pivots (Bunch and
 *   Kaufman, Math. Comp. 31, 1977) that looks at the block only, as in
 *   supernode-restricted pivoting (Schenk and Gaertner, ETNA 23, 2006).
 *   The diagonal that lost least to cancellation is tried first, without
 *   its regularisation, which is added to the pivot itself: in the sum it
 *   would be rounded away.  A pivot lost in the roundoff of the terms it
 *   was summed from is replaced by one of that size.
 */

#include "qd_kernels.hpp"

#if GTLU_QD_VL > 2
// its functions are always inlined: none is emitted
#  include <immintrin.h>
#endif

// No std::array (a header), and one internal copy per including source.
// NOLINTBEGIN(modernize-avoid-c-arrays)
// NOLINTBEGIN(cppcoreguidelines-pro-bounds-array-to-pointer-decay)
// NOLINTBEGIN(misc-anonymous-namespace-in-header, bugprone-branch-clone)
namespace gtlu::detail::qd
{
namespace
{

using i64 = std::int64_t;
using i32 = std::int32_t;

inline constexpr i64 vl = GTLU_QD_VL;
inline constexpr i64 mv = GTLU_QD_MV;  ///< vectors per slice
inline constexpr i64 mr = vl * mv;
inline constexpr i64 nr = GTLU_QD_NR;
inline constexpr i64 max_k = 256;  ///< widest panel

using Vec = double __attribute__((vector_size(sizeof(double) * GTLU_QD_VL)));

// a copy, not a cast: nothing here is aligned to a vector
[[gnu::always_inline]] inline Vec load(const double* p)
{
  Vec v;
  __builtin_memcpy(&v, p, sizeof(Vec));
  return v;
}
[[gnu::always_inline]] inline void store(double* p, Vec v)
{
  __builtin_memcpy(p, &v, sizeof(Vec));
}
/// The first rows of a vector, for the end of a column: the others read as
/// 0 and are not written.
#if GTLU_QD_VL == 8
using Mask = __mmask8;
[[gnu::always_inline]] inline Mask first_rows(i64 n)
{
  return static_cast<Mask>((1U << static_cast<unsigned>(n)) - 1U);
}
[[gnu::always_inline]] inline Vec load(const double* p, Mask k)
{
  return _mm512_maskz_loadu_pd(k, p);
}
[[gnu::always_inline]] inline void store(double* p, Vec v, Mask k)
{
  _mm512_mask_storeu_pd(p, k, v);
}
#elif GTLU_QD_VL == 4
using Mask = __m256i;
[[gnu::always_inline]] inline Mask first_rows(i64 n)
{
  return _mm256_cmpgt_epi64(_mm256_set1_epi64x(n),
                            _mm256_set_epi64x(3, 2, 1, 0));
}
[[gnu::always_inline]] inline Vec load(const double* p, Mask k)
{
  return _mm256_maskload_pd(p, k);
}
[[gnu::always_inline]] inline void store(double* p, Vec v, Mask k)
{
  _mm256_maskstore_pd(p, k, v);
}
#else
using Mask = i64;  // always one of two rows
[[gnu::always_inline]] inline Mask first_rows(i64 n)
{
  return n;
}
[[gnu::always_inline]] inline Vec load(const double* p, Mask /*k*/)
{
  return Vec {p[0], 0.0};
}
[[gnu::always_inline]] inline void store(double* p, Vec v, Mask /*k*/)
{
  p[0] = v[0];
}
#endif
[[gnu::always_inline]] inline double absd(double v)
{
  return __builtin_fabs(v);
}
[[gnu::always_inline]] inline i64 min64(i64 a, i64 b)
{
  return a < b ? a : b;
}

/// c (NV vectors x N) -= a (stride lda) b (stride ldb); PART: only the
/// rows of `last` in the last vector
template<int NV, int N, bool PART>
[[gnu::always_inline]] inline void micro(i64 k,
                                         const double* __restrict a,
                                         i64 lda,
                                         const double* __restrict b,
                                         i64 ldb,
                                         double* __restrict c,
                                         i64 ldc,
                                         [[maybe_unused]] Mask last)
{
  Vec acc[N][NV] = {};
  for (i64 p = 0; p < k; ++p) {
    Vec av[NV];
#pragma GCC unroll 8
    for (int v = 0; v < NV; ++v) {
      const double* s = a + (p * lda) + (v * vl);
      if (PART && v == NV - 1) {
        av[v] = load(s, last);
      } else {
        av[v] = load(s);
      }
    }
#pragma GCC unroll 8
    for (int j = 0; j < N; ++j) {
      const double bj = b[p + (j * ldb)];
#pragma GCC unroll 8
      for (int v = 0; v < NV; ++v) {
        acc[j][v] += av[v] * bj;
      }
    }
  }
#pragma GCC unroll 8
  for (int j = 0; j < N; ++j) {
#pragma GCC unroll 8
    for (int v = 0; v < NV; ++v) {
      double* cv = c + (j * ldc) + (v * vl);
      if (PART && v == NV - 1) {
        store(cv, load(cv, last) - acc[j][v], last);
      } else {
        store(cv, load(cv) - acc[j][v]);
      }
    }
  }
}

/// The columns [0, n) of a slice of NV vectors.
template<int NV, bool PART>
[[gnu::noinline]] void slice(i64 n,
                             i64 k,
                             const double* a,
                             i64 lda,
                             const double* b,
                             i64 ldb,
                             double* c,
                             i64 ldc,
                             Mask last)
{
  i64 j = 0;
  for (; j + nr <= n; j += nr) {
    micro<NV, GTLU_QD_NR, PART>(
        k, a, lda, b + (j * ldb), ldb, c + (j * ldc), ldc, last);
  }
  b += j * ldb;
  c += j * ldc;
  switch (n - j) {
    case 1:
      micro<NV, 1, PART>(k, a, lda, b, ldb, c, ldc, last);
      return;
    case 2:
      micro<NV, 2, PART>(k, a, lda, b, ldb, c, ldc, last);
      return;
    case 3:
      micro<NV, 3, PART>(k, a, lda, b, ldb, c, ldc, last);
      return;
#if GTLU_QD_NR > 4
    case 4:
      micro<NV, 4, PART>(k, a, lda, b, ldb, c, ldc, last);
      return;
    case 5:
      micro<NV, 5, PART>(k, a, lda, b, ldb, c, ldc, last);
      return;
    case 6:
      micro<NV, 6, PART>(k, a, lda, b, ldb, c, ldc, last);
      return;
    case 7:
      micro<NV, 7, PART>(k, a, lda, b, ldb, c, ldc, last);
      return;
#endif
    default:
      return;
  }
}

void gemm_sub(i64 m,
              i64 n,
              i64 k,
              const double* a,
              i64 lda,
              const double* b,
              i64 ldb,
              double* c,
              i64 ldc,
              bool lower)
{
  alignas(64) double pack[mr * max_k];
  for (i64 i = 0; i < m; i += mr) {
    const i64 rows = min64(mr, m - i);
    const i64 ncol = lower ? min64(n, i + rows) : n;
    double* ci = c + i;
    const double* ai = a + i;
    if (rows == mr) {
      i64 sa = lda;
      // copied when enough blocks of columns read it
      if (ncol >= 4 * nr && k >= 8) {
        for (i64 p = 0; p < k; ++p) {
          for (i64 q = 0; q < mr; q += vl) {
            store(pack + (p * mr) + q, load(ai + (p * lda) + q));
          }
        }
        ai = pack;
        sa = mr;
      }
      slice<GTLU_QD_MV, false>(ncol, k, ai, sa, b, ldb, ci, ldc, Mask {});
      continue;
    }
    const i64 nv = (rows + vl - 1) / vl;
    const i64 rest = rows % vl;
    if (rest == 0) {
      if (nv == 1) {
        slice<1, false>(ncol, k, ai, lda, b, ldb, ci, ldc, Mask {});
      } else {
        slice<2, false>(ncol, k, ai, lda, b, ldb, ci, ldc, Mask {});
      }
      continue;
    }
    const Mask last = first_rows(rest);
    if (nv == 1) {
      slice<1, true>(ncol, k, ai, lda, b, ldb, ci, ldc, last);
    } else if (nv == 2) {
      slice<2, true>(ncol, k, ai, lda, b, ldb, ci, ldc, last);
    } else {
      slice<GTLU_QD_MV, true>(ncol, k, ai, lda, b, ldb, ci, ldc, last);
    }
  }
}

template<class T>
[[gnu::always_inline]] inline void swap_val(T& a, T& b)
{
  const T t = a;
  a = b;
  b = t;
}

/// Swap rows and columns i < j of the lower triangle, and the columns of
/// the whole panel below it.
void swap_pivots(const Block& b, i64 i, i64 j)
{
  double* a = b.a;
  const i64 ld = b.ld;
  for (i64 c = 0; c < i; ++c) {
    swap_val(a[i + (c * ld)], a[j + (c * ld)]);
  }
  for (i64 r = i + 1; r < j; ++r) {
    swap_val(a[r + (i * ld)], a[j + (r * ld)]);
  }
  for (i64 r = j + 1; r < b.h; ++r) {
    swap_val(a[r + (i * ld)], a[r + (j * ld)]);
  }
  swap_val(a[i + (i * ld)], a[j + (j * ld)]);
  swap_val(b.sign[i], b.sign[j]);
  swap_val(b.mag[i], b.mag[j]);
  swap_val(b.reg[i], b.reg[j]);
  swap_val(b.perm[i], b.perm[j]);
}

inline constexpr double eps = 2.220446049250313e-16;

/// The column whose diagonal lost least to cancellation, |d| against the
/// magnitude it was summed through: the doubtful ones wait until less
/// depends on them, or are taken in a 2x2.
i64 most_reliable(const Block& b, i64 k)
{
  constexpr double tiny = 1e-300;
  double top = -1.0;
  i64 c = k;
  for (i64 i = k; i < b.w; ++i) {
    const double v = absd(b.a[i + (i * b.ld)]) / (b.mag[i] + tiny);
    if (v > top) {
      top = v;
      c = i;
    }
  }
  return c;
}

/// The first pivot at step k: size (1 or 2) and the rows to bring in.
struct Choice
{
  i64 size;
  i64 row;
};

Choice choose(const Block& b, i64 k)
{
  const double* a = b.a;
  const i64 ld = b.ld;
  const i64 w = b.w;
  const double akk = absd(a[k + (k * ld)]);
  double lambda = 0.0;
  i64 r = k;
  for (i64 i = k + 1; i < w; ++i) {
    if (const double v = absd(a[i + (k * ld)]); v > lambda) {
      lambda = v;
      r = i;
    }
  }
  if (r == k || akk >= b.alpha * lambda) {
    return {.size = 1, .row = k};
  }
  double sigma = 0.0;
  for (i64 c = k; c < r; ++c) {
    const double v = absd(a[r + (c * ld)]);
    sigma = v > sigma ? v : sigma;
  }
  for (i64 i = r + 1; i < w; ++i) {
    const double v = absd(a[i + (r * ld)]);
    sigma = v > sigma ? v : sigma;
  }
  if (akk * sigma >= b.alpha * lambda * lambda) {
    return {.size = 1, .row = k};
  }
  if (absd(a[r + (r * ld)]) >= b.alpha * sigma) {
    return {.size = 1, .row = r};
  }
  return {.size = 2, .row = r};
}

/// The 2x2 [a11 a21; a21 a22] as a pivot of the signs s1, s2: false when
/// its inertia is not theirs or its determinant is roundoff.
bool pair_ok(double a11, double a21, double a22, double s1, double s2)
{
  const double x = a11 * a22;
  const double y = a21 * a21;
  const double det = x - y;
  if (!(absd(det) > 1e3 * eps * (absd(x) + y))) {
    return false;
  }
  if (s1 != s2) {
    return det < 0.0;
  }
  return det > 0.0 && a11 * s1 > 0.0;
}

void factor_diagonal(const Block& b, BlockStats& st, double* work)
{
  const i64 w = b.w;
  const i64 ld = b.ld;
  double* a = b.a;
  double* c1 = work;
  double* c2 = work + w;
  for (i64 k = 0; k < w;) {
    Choice ch {.size = 1, .row = k};
    if (b.alpha > 0.0) {
      if (const i64 c = most_reliable(b, k); c != k) {
        swap_pivots(b, k, c);
      }
      ch = choose(b, k);
    }
    if (ch.size == 2) {
      const i64 r = ch.row;
      if (pair_ok(a[k + (k * ld)],
                  a[r + (k * ld)],
                  a[r + (r * ld)],
                  b.sign[k],
                  b.sign[r]))
      {
        if (r != k + 1) {
          swap_pivots(b, k + 1, r);
        }
        double* ak = a + (k * ld);
        double* al = ak + ld;
        const double d11 = ak[k] + (b.sign[k] * b.reg[k]);
        const double d21 = ak[k + 1];
        const double d22 = al[k + 1] + (b.sign[k + 1] * b.reg[k + 1]);
        const double e1 = d22 / d21;
        const double e2 = d11 / d21;
        const double t = 1.0 / (((e1 * e2) - 1.0) * d21);
        const double p1 = e1 * t;
        const double p2 = e2 * t;
        b.d[k] = d11;
        b.d[k + 1] = d22;
        b.d2[k] = d21;
        b.d2[k + 1] = 0.0;
        b.p[k] = p1;
        b.p[k + 1] = p2;
        b.p2[k] = -t;
        b.p2[k + 1] = 0.0;
        b.shift[k] = 0.0;
        b.shift[k + 1] = 0.0;
        ak[k + 1] = 0.0;
        for (i64 i = k + 2; i < w; ++i) {
          c1[i] = ak[i];
          c2[i] = al[i];
          ak[i] = (p1 * c1[i]) - (t * c2[i]);
          al[i] = (p2 * c2[i]) - (t * c1[i]);
          b.mag[i] += absd(ak[i] * c1[i]) + absd(al[i] * c2[i]);
        }
        for (i64 j = k + 2; j < w; ++j) {
          double* __restrict aj = a + (j * ld);
          const double f1 = c1[j];
          const double f2 = c2[j];
          for (i64 i = j; i < w; ++i) {
            aj[i] -= (ak[i] * f1) + (al[i] * f2);
          }
        }
        ++st.two_by_two;
        ++(b.sign[k] > 0.0 ? st.positive : st.negative);
        ++(b.sign[k + 1] > 0.0 ? st.positive : st.negative);
        st.finite = st.finite && __builtin_isfinite(t) != 0;
        k += 2;
        continue;
      }
      ch.row = k;
    }
    if (ch.row != k) {
      swap_pivots(b, k, ch.row);
    }
    double* ak = a + (k * ld);
    const double s = b.sign[k];
    double d = ak[k] + (s * b.reg[k]);
    st.finite = st.finite && __builtin_isfinite(d) != 0;
    const double noise = eps * b.mag[k];
    b.shift[k] = 0.0;
    if (!(absd(d) > noise)) {
      // Nothing but the roundoff of its sum is left.  Above that a pivot is
      // what the matrix has, whatever its sign: another one in its place
      // would be an error as large as itself.
      const double size = b.reg[k] > noise ? b.reg[k] : noise;
      // nothing was ever summed and no size is given: any pivot serves
      const double nd = s * (size > 0.0 ? size : 1.0);
      b.shift[k] = nd - d;
      ++st.replaced;
      const double sh = absd(nd - d);
      st.max_shift = sh > st.max_shift ? sh : st.max_shift;
      d = nd;
    }
    ++(d > 0.0 ? st.positive : st.negative);
    const double inv = 1.0 / d;
    b.d[k] = d;
    b.d2[k] = 0.0;
    b.p[k] = inv;
    b.p2[k] = 0.0;
    for (i64 i = k + 1; i < w; ++i) {
      c1[i] = ak[i];
      ak[i] = c1[i] * inv;
      b.mag[i] += absd(ak[i] * c1[i]);
    }
    for (i64 j = k + 1; j < w; ++j) {
      double* __restrict aj = a + (j * ld);
      const double f = c1[j];
      for (i64 i = j; i < w; ++i) {
        aj[i] -= ak[i] * f;
      }
    }
    ++k;
  }
}

/// Columns [0, n) of y (m rows) := y L^-T, L unit lower n x n.
template<int N>
[[gnu::always_inline]] inline void solve_small(
    i64 m, double* __restrict y, i64 ld, const double* __restrict l, i64 ll)
{
  i64 i = 0;
  for (; i + vl <= m; i += vl) {
    Vec c[N];
#pragma GCC unroll 8
    for (int j = 0; j < N; ++j) {
      Vec v = load(y + i + (j * ld));
#pragma GCC unroll 8
      for (int p = 0; p < j; ++p) {
        v -= c[p] * l[j + (p * ll)];
      }
      c[j] = v;
      store(y + i + (j * ld), v);
    }
  }
  for (; i < m; ++i) {
    for (int j = 0; j < N; ++j) {
      double v = y[i + (j * ld)];
      for (int p = 0; p < j; ++p) {
        v -= y[i + (p * ld)] * l[j + (p * ll)];
      }
      y[i + (j * ld)] = v;
    }
  }
}

void solve_below(const Block& b, double* work)
{
  const i64 w = b.w;
  const i64 ld = b.ld;
  const i64 m = b.h - w;
  double* y = b.a + w;
  for (i64 j = 0; j < w; j += 8) {
    const i64 n = min64(8, w - j);
    const double* l = b.a + j;
    if (j > 0) {
      for (i64 q = 0; q < n; ++q) {
        for (i64 p = 0; p < j; ++p) {
          work[p + (q * j)] = l[q + (p * ld)];
        }
      }
      gemm_sub(m, n, j, y, ld, work, j, y + (j * ld), ld, /*lower=*/false);
    }
    double* yj = y + (j * ld);
    const double* lj = l + (j * ld);
    switch (n) {
      case 1:
        break;
      case 2:
        solve_small<2>(m, yj, ld, lj, ld);
        break;
      case 3:
        solve_small<3>(m, yj, ld, lj, ld);
        break;
      case 4:
        solve_small<4>(m, yj, ld, lj, ld);
        break;
      case 5:
        solve_small<5>(m, yj, ld, lj, ld);
        break;
      case 6:
        solve_small<6>(m, yj, ld, lj, ld);
        break;
      case 7:
        solve_small<7>(m, yj, ld, lj, ld);
        break;
      default:
        solve_small<8>(m, yj, ld, lj, ld);
        break;
    }
  }
  for (i64 k = 0; k < w; ++k) {
    double* __restrict yk = y + (k * ld);
    const double p = b.p[k];
    if (b.p2[k] == 0.0) {
      for (i64 i = 0; i < m; ++i) {
        yk[i] *= p;
      }
      continue;
    }
    double* __restrict yl = yk + ld;
    const double q = b.p[k + 1];
    const double o = b.p2[k];
    for (i64 i = 0; i < m; ++i) {
      const double u = yk[i];
      const double v = yl[i];
      yk[i] = (p * u) + (o * v);
      yl[i] = (o * u) + (q * v);
    }
    ++k;
  }
}

void factor_panel(const Block& b, BlockStats& st, double* work)
{
  factor_diagonal(b, st, work);
  if (b.h > b.w) {
    solve_below(b, work);
  }
}

/// y (m) += a (m x n) t, or its negative into y
template<int N>
[[gnu::always_inline]] inline void axpy_cols(i64 m,
                                             const double* __restrict a,
                                             i64 ld,
                                             const double* t,
                                             double* __restrict y)
{
  i64 i = 0;
  for (; i + vl <= m; i += vl) {
    Vec v = load(y + i);
#pragma GCC unroll 8
    for (int j = 0; j < N; ++j) {
      v += load(a + i + (j * ld)) * t[j];
    }
    store(y + i, v);
  }
  for (; i < m; ++i) {
    double v = y[i];
    for (int j = 0; j < N; ++j) {
      v += a[i + (j * ld)] * t[j];
    }
    y[i] = v;
  }
}

template<int N>
[[gnu::always_inline]] inline void dot_cols(i64 m,
                                            const double* __restrict a,
                                            i64 ld,
                                            const double* __restrict y,
                                            double* t)
{
  Vec acc[N] = {};
  i64 i = 0;
  for (; i + vl <= m; i += vl) {
    const Vec v = load(y + i);
#pragma GCC unroll 8
    for (int j = 0; j < N; ++j) {
      acc[j] += load(a + i + (j * ld)) * v;
    }
  }
  double s[N];
  for (int j = 0; j < N; ++j) {
    double x = 0.0;
    for (i64 q = 0; q < vl; ++q) {
      x += acc[j][q];
    }
    s[j] = x;
  }
  for (; i < m; ++i) {
    for (int j = 0; j < N; ++j) {
      s[j] += a[i + (j * ld)] * y[i];
    }
  }
  for (int j = 0; j < N; ++j) {
    t[j] -= s[j];
  }
}

void lower(i64 w, const double* a, i64 ld, double* t)
{
  for (i64 k = 0; k + 1 < w; ++k) {
    const double f = t[k];
    const double* ak = a + (k * ld);
    for (i64 i = k + 1; i < w; ++i) {
      t[i] -= ak[i] * f;
    }
  }
}

void upper(i64 w, const double* a, i64 ld, double* t)
{
  for (i64 j = w - 1; j-- > 0;) {
    const double* aj = a + (j * ld);
    double v = t[j];
    for (i64 i = j + 1; i < w; ++i) {
      v -= aj[i] * t[i];
    }
    t[j] = v;
  }
}

void mult(i64 m, i64 w, const double* l, i64 ld, const double* t, double* y)
{
  for (i64 i = 0; i < m; ++i) {
    y[i] = 0.0;
  }
  i64 k = 0;
  for (; k + 8 <= w; k += 8) {
    axpy_cols<8>(m, l + (k * ld), ld, t + k, y);
  }
  for (; k + 4 <= w; k += 4) {
    axpy_cols<4>(m, l + (k * ld), ld, t + k, y);
  }
  for (; k + 2 <= w; k += 2) {
    axpy_cols<2>(m, l + (k * ld), ld, t + k, y);
  }
  if (k < w) {
    axpy_cols<1>(m, l + (k * ld), ld, t + k, y);
  }
}

void mult_t(i64 m, i64 w, const double* l, i64 ld, const double* y, double* t)
{
  i64 k = 0;
  for (; k + 8 <= w; k += 8) {
    dot_cols<8>(m, l + (k * ld), ld, y, t + k);
  }
  for (; k + 4 <= w; k += 4) {
    dot_cols<4>(m, l + (k * ld), ld, y, t + k);
  }
  for (; k + 2 <= w; k += 2) {
    dot_cols<2>(m, l + (k * ld), ld, y, t + k);
  }
  if (k < w) {
    dot_cols<1>(m, l + (k * ld), ld, y, t + k);
  }
}

constexpr Kernels table {
    .name = GTLU_QD_NAME,
    .gemm_sub = gemm_sub,
    .factor_panel = factor_panel,
    .lower = lower,
    .upper = upper,
    .mult = mult,
    .mult_t = mult_t,
};

}  // namespace
}  // namespace gtlu::detail::qd
// NOLINTEND(misc-anonymous-namespace-in-header, bugprone-branch-clone)
// NOLINTEND(cppcoreguidelines-pro-bounds-array-to-pointer-decay)
// NOLINTEND(modernize-avoid-c-arrays)
