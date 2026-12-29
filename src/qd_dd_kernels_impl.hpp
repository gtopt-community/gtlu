// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      qd_dd_kernels_impl.hpp
 * @brief     Internal: the kernels of qd_dd_kernels.hpp, included by one
 *            source file per instruction set (GTLU_QD_VL doubles per vector)
 * @date      Fri Dec 25 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * No standard C++ header here, as in qd_kernels_impl.hpp.  These files are
 * compiled WITHOUT contraction of a b + c: the error terms rely on every
 * operation being rounded as written, the fused ones are explicit.
 *
 * - sums and products with their error: Dekker, "A floating-point technique
 *   for extending the available precision", Numer. Math. 18, 1971; Knuth's
 *   branch-free sum;
 * - inner products: the error terms are summed apart and added at the end,
 *   as good as twice the precision (Ogita, Rump and Oishi, "Accurate sum
 *   and dot product", SIAM J. Sci. Comput. 26(6), 2005).
 */

#include "qd_dd_kernels.hpp"

#if GTLU_QD_VL > 2
#  include <immintrin.h>
#endif

// NOLINTBEGIN(modernize-avoid-c-arrays)
// NOLINTBEGIN(cppcoreguidelines-pro-bounds-array-to-pointer-decay)
// NOLINTBEGIN(misc-anonymous-namespace-in-header)
namespace gtlu::detail::qd
{
namespace
{

using i64 = std::int64_t;
using i32 = std::int32_t;

inline constexpr i64 vl = GTLU_QD_VL;
static_assert(dd_pad % vl == 0);

using Vec = double __attribute__((vector_size(sizeof(double) * GTLU_QD_VL)));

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
[[gnu::always_inline]] inline Vec splat(double v)
{
  return v - Vec {};
}
[[gnu::always_inline]] inline double absd(double v)
{
  return __builtin_fabs(v);
}
[[gnu::always_inline]] inline i64 min64(i64 a, i64 b)
{
  return a < b ? a : b;
}

/// a b + c, rounded once
[[gnu::always_inline]] inline double fma(double a, double b, double c)
{
  return __builtin_fma(a, b, c);
}
[[gnu::always_inline]] inline Vec fma(Vec a, Vec b, Vec c)
{
#if GTLU_QD_VL == 8
  return _mm512_fmadd_pd(a, b, c);
#elif GTLU_QD_VL == 4
  return _mm256_fmadd_pd(a, b, c);
#else
  return Vec {__builtin_fma(a[0], b[0], c[0]), __builtin_fma(a[1], b[1], c[1])};
#endif
}

/// Twice the precision, T a double or a vector of them.
template<class T>
struct Two
{
  T h;
  T l;
};
using DD = Two<double>;
using VV = Two<Vec>;

/// |a| >= |b| or a = 0
template<class T>
[[gnu::always_inline]] inline Two<T> quick_sum(T a, T b)
{
  const T s = a + b;
  return {.h = s, .l = b - (s - a)};
}
template<class T>
[[gnu::always_inline]] inline Two<T> two_sum(T a, T b)
{
  const T s = a + b;
  const T z = s - a;
  return {.h = s, .l = (a - (s - z)) + (b - z)};
}
/// The error is small next to |a| + |b|, not to their sum.
template<class T>
[[gnu::always_inline]] inline Two<T> add(Two<T> a, Two<T> b)
{
  const Two<T> s = two_sum(a.h, b.h);
  return quick_sum(s.h, s.l + (a.l + b.l));
}
template<class T>
[[gnu::always_inline]] inline Two<T> sub(Two<T> a, Two<T> b)
{
  return add(a, Two<T> {.h = -b.h, .l = -b.l});
}
template<class T>
[[gnu::always_inline]] inline Two<T> mul(Two<T> a, Two<T> b)
{
  const T p = a.h * b.h;
  const T e = fma(a.l, b.h, fma(a.h, b.l, fma(a.h, b.h, -p)));
  return quick_sum(p, e);
}
[[gnu::always_inline]] inline DD mul(DD a, double b)
{
  const double p = a.h * b;
  return quick_sum(p, fma(a.l, b, fma(a.h, b, -p)));
}
[[gnu::always_inline]] inline DD inverse(DD a)
{
  const double q = 1.0 / a.h;
  const double r = fma(-q, a.l, fma(-q, a.h, 1.0));
  return quick_sum(q, r * q);
}

[[gnu::always_inline]] inline DD get(DDConst p, i64 i)
{
  return {.h = p.h[i], .l = p.l[i]};
}
[[gnu::always_inline]] inline void put(DDPtr p, i64 i, DD v)
{
  p.h[i] = v.h;
  p.l[i] = v.l;
}
[[gnu::always_inline]] inline VV load(DDConst p, i64 i)
{
  return {.h = load(p.h + i), .l = load(p.l + i)};
}
[[gnu::always_inline]] inline void store(DDPtr p, i64 i, VV v)
{
  store(p.h + i, v.h);
  store(p.l + i, v.l);
}

/// s + e += a b, e the errors so far
template<class T>
[[gnu::always_inline]] inline void accumulate(T& s, T& e, Two<T> a, Two<T> b)
{
  const T p = a.h * b.h;
  const T r = fma(a.l, b.h, fma(a.h, b.l, fma(a.h, b.h, -p)));
  const Two<T> t = two_sum(s, p);
  s = t.h;
  e += t.l + r;
}

/// c (one vector x N) -= a b
template<int N>
[[gnu::always_inline]] inline void micro(
    i64 k, DDConst a, i64 lda, DDConst b, i64 ldb, DDPtr c, i64 ldc)
{
  Vec s[N] = {};
  Vec e[N] = {};
  for (i64 p = 0; p < k; ++p) {
    const VV av = load(a, p * lda);
#pragma GCC unroll 8
    for (int j = 0; j < N; ++j) {
      const i64 q = p + (j * ldb);
      accumulate(s[j], e[j], av, VV {.h = splat(b.h[q]), .l = splat(b.l[q])});
    }
  }
#pragma GCC unroll 8
  for (int j = 0; j < N; ++j) {
    const i64 q = j * ldc;
    store(c, q, sub(load(c, q), VV {.h = s[j], .l = e[j]}));
  }
}

void gemm_sub(i64 m,
              i64 n,
              i64 k,
              DDConst a,
              i64 lda,
              DDConst b,
              i64 ldb,
              DDPtr c,
              i64 ldc,
              i64 off)
{
  for (i64 i = 0; i < m; i += vl) {
    const i64 ncol = off < 0 ? n : min64(n, i + vl - off);
    i64 j = 0;
    for (; j + 4 <= ncol; j += 4) {
      micro<4>(k, a + i, lda, b + (j * ldb), ldb, c + (i + (j * ldc)), ldc);
    }
    for (; j < ncol; ++j) {
      micro<1>(k, a + i, lda, b + (j * ldb), ldb, c + (i + (j * ldc)), ldc);
    }
  }
}

bool eliminate(
    double v, double g, i64 n, const double* val, DDPtr h, DDPtr p, DDPtr div)
{
  const DD d = two_sum(v, -g);
  if (!(d.h < 0.0) || __builtin_isfinite(d.h) == 0) {
    return false;
  }
  const DD inv = inverse(d);
  put(h, 0, d);
  put(p, 0, inv);
  for (i64 i = 0; i < n; ++i) {
    put(div, i, mul(inv, val[i]));
  }
  return true;
}

void products(i64 n,
              const i32* left,
              const i32* right,
              DDConst div,
              const double* val,
              DDPtr v)
{
  double s = 0.0;
  double e = 0.0;
  for (i64 t = 0; t < n; ++t) {
    accumulate(s, e, get(div, left[t]), DD {.h = val[right[t]], .l = 0.0});
  }
  put(v, 0, sub(get(v, 0), DD {.h = s, .l = e}));
}

void scale(i64 n, i64 k, DDConst l, i64 ld, DDConst d, DDPtr w)
{
  for (i64 q = 0; q < k; ++q) {
    const DD dq = get(d, q);
    for (i64 j = 0; j < n; ++j) {
      put(w, q + (j * k), mul(dq, get(l, j + (q * ld))));
    }
  }
}

void scatter(i64 m, const i32* rel, DDConst from, DDPtr to)
{
  for (i64 i = 0; i < m; ++i) {
    put(to, rel[i], add(get(to, rel[i]), get(from, i)));
  }
}

void axpy_scatter(
    i64 m, const i32* rows, const i32* map, DDConst l, DDConst t, DDPtr to)
{
  const DD v = get(t, 0);
  for (i64 i = 0; i < m; ++i) {
    const i64 r = map[rows[i]];
    put(to, r, sub(get(to, r), mul(get(l, i), v)));
  }
}

/// The pivot of column k, with its regularisation, or what replaces it.
DD pivot(const DDBlock& b, i64 k, BlockStats& st)
{
  // 2^-104
  constexpr double eps = 4.930380657631324e-32;
  const DD own = get(b.a, k + (k * b.ld));
  double mag = b.mag[k];
  for (i64 p = 0; p < k; ++p) {
    const double v = b.a.h[k + (p * b.ld)];
    mag += absd(v * v * b.d.h[p]);
  }
  b.mag[k] = mag;
  const double s = b.sign[k];
  const DD d = add(own, DD {.h = s * b.reg[k], .l = 0.0});
  b.shift[k] = 0.0;
  st.finite = st.finite && __builtin_isfinite(d.h) != 0;
  const double noise = eps * mag;
  if (absd(d.h) > noise) {
    return d;
  }
  // nothing but the roundoff of its sum is left
  double size = b.reg[k] > noise ? b.reg[k] : noise;
  size = size > 0.0 ? size : 1.0;
  b.shift[k] = (s * size) - d.h;
  ++st.replaced;
  const double shift = absd(b.shift[k]);
  st.max_shift = shift > st.max_shift ? shift : st.max_shift;
  return {.h = s * size, .l = 0.0};
}

void factor_panel(const DDBlock& b, BlockStats& st, double* work)
{
  const i64 w = b.w;
  const i64 ld = b.ld;
  const i64 rows = dd_round(b.h);
  const DDPtr c1 {.h = work, .l = work + rows};
  const DDPtr dl {.h = work + (2 * rows),
                  .l = work + (2 * rows) + (w * dd_block)};
  for (i64 j0 = 0; j0 < w; j0 += dd_block) {
    const i64 j1 = min64(j0 + dd_block, w);
    if (j0 > 0) {
      scale(j1 - j0, j0, b.a + j0, ld, b.d, dl);
      gemm_sub(rows - j0,
               j1 - j0,
               j0,
               b.a + j0,
               ld,
               dl,
               j0,
               b.a + (j0 + (j0 * ld)),
               ld,
               0);
    }
    for (i64 k = j0; k < j1; ++k) {
      const DDPtr ak = b.a + (k * ld);
      const DD d = pivot(b, k, st);
      const DD inv = inverse(d);
      st.finite = st.finite && __builtin_isfinite(inv.h) != 0;
      ++(d.h > 0.0 ? st.positive : st.negative);
      put(b.d, k, d);
      put(b.p, k, inv);
      // whole vectors: what is above the diagonal is never read
      const VV vi {.h = splat(inv.h), .l = splat(inv.l)};
      for (i64 i = (k + 1) / vl * vl; i < rows; i += vl) {
        const VV v = load(ak, i);
        store(c1, i, v);
        store(ak, i, mul(v, vi));
      }
      for (i64 j = k + 1; j < j1; ++j) {
        const DDPtr aj = b.a + (j * ld);
        const VV f {.h = splat(c1.h[j]), .l = splat(c1.l[j])};
        for (i64 i = j / vl * vl; i < rows; i += vl) {
          store(aj, i, sub(load(aj, i), mul(load(ak, i), f)));
        }
      }
    }
  }
}

void lower(i64 w, DDConst a, i64 ld, DDPtr t)
{
  for (i64 j = 0; j + 1 < w; ++j) {
    const DD v = get(t, j);
    const DDConst aj = a + (j * ld);
    for (i64 i = j + 1; i < w; ++i) {
      put(t, i, sub(get(t, i), mul(get(aj, i), v)));
    }
  }
}

void upper(i64 w, DDConst a, i64 ld, DDPtr t)
{
  for (i64 j = w - 1; j-- > 0;) {
    const DDConst aj = a + (j * ld);
    double s = 0.0;
    double e = 0.0;
    for (i64 i = j + 1; i < w; ++i) {
      accumulate(s, e, get(aj, i), get(t, i));
    }
    put(t, j, sub(get(t, j), DD {.h = s, .l = e}));
  }
}

template<int N>
[[gnu::always_inline]] inline void dots(
    i64 m, DDConst l, i64 ld, DDConst y, DDPtr t)
{
  Vec s[N] = {};
  Vec e[N] = {};
  for (i64 i = 0; i < m; i += vl) {
    const VV yv = load(y, i);
#pragma GCC unroll 8
    for (int j = 0; j < N; ++j) {
      accumulate(s[j], e[j], load(l, i + (j * ld)), yv);
    }
  }
  for (int j = 0; j < N; ++j) {
    DD v = get(t, j);
    for (i64 q = 0; q < vl; ++q) {
      v = sub(v, DD {.h = s[j][q], .l = e[j][q]});
    }
    put(t, j, v);
  }
}

void mult_t_sub(i64 m, i64 w, DDConst l, i64 ld, DDConst y, DDPtr t)
{
  i64 k = 0;
  for (; k + 4 <= w; k += 4) {
    dots<4>(m, l + (k * ld), ld, y, t + k);
  }
  for (; k < w; ++k) {
    dots<1>(m, l + (k * ld), ld, y, t + k);
  }
}

void sum(i64 n, DDConst from, DDPtr t)
{
  for (i64 i = 0; i < n; ++i) {
    put(t, i, add(get(t, i), get(from, i)));
  }
}

void multiply(i64 n, DDConst p, DDPtr t)
{
  for (i64 i = 0; i < n; ++i) {
    put(t, i, mul(get(t, i), get(p, i)));
  }
}

double column(
    double b, DDConst p, i64 n, DDConst div, const i32* rows, DDConst x)
{
  double s = 0.0;
  double e = 0.0;
  for (i64 i = 0; i < n; ++i) {
    accumulate(s, e, get(div, i), get(x, rows[i]));
  }
  return sub(mul(get(p, 0), b), DD {.h = s, .l = e}).h;
}

constexpr DDKernels dd_table {
    .eliminate = eliminate,
    .products = products,
    .gemm_sub = gemm_sub,
    .scale = scale,
    .scatter = scatter,
    .axpy_scatter = axpy_scatter,
    .factor_panel = factor_panel,
    .lower = lower,
    .upper = upper,
    .mult_t_sub = mult_t_sub,
    .sum = sum,
    .multiply = multiply,
    .column = column,
};

}  // namespace
}  // namespace gtlu::detail::qd
// NOLINTEND(misc-anonymous-namespace-in-header)
// NOLINTEND(cppcoreguidelines-pro-bounds-array-to-pointer-decay)
// NOLINTEND(modernize-avoid-c-arrays)
