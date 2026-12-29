// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      qd_dd_kernels.hpp
 * @brief     Internal: the kernels of the quasi-definite L D L^T in
 *            double-double arithmetic, one table per instruction set
 * @date      Fri Dec 25 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * A number is the unevaluated sum of two doubles; the arrays keep the two
 * parts apart, `h` and `l`.  Every column starts at a multiple of `pad`
 * and is `pad` rounded long, so the kernels work on whole vectors: they
 * read, and where it says so write, up to the padded end.
 */

#pragma once

#include <cstdint>

#include "qd_kernels.hpp"

namespace gtlu::detail::qd
{

/// Rows of the padding: the widest vector used here.
inline constexpr std::int64_t dd_pad = 8;

[[nodiscard]] constexpr std::int64_t dd_round(std::int64_t rows) noexcept
{
  return (rows + dd_pad - 1) / dd_pad * dd_pad;
}

struct DDPtr
{
  double* h;
  double* l;
  [[nodiscard]] constexpr DDPtr operator+(std::int64_t i) const noexcept
  {
    return {.h = h + i, .l = l + i};
  }
};

struct DDConst
{
  const double* h;
  const double* l;
  constexpr DDConst(const double* hi, const double* lo) noexcept
      : h(hi)
      , l(lo)
  {
  }
  // NOLINTNEXTLINE(misc-explicit-constructor, google-explicit-constructor)
  constexpr DDConst(DDPtr p) noexcept
      : h(p.h)
      , l(p.l)
  {
  }
  [[nodiscard]] constexpr DDConst operator+(std::int64_t i) const noexcept
  {
    return {h + i, l + i};
  }
};

/// One panel, h x w; the arrays have w entries.
struct DDBlock
{
  std::int64_t w;
  std::int64_t h;
  DDPtr a;
  std::int64_t ld;  ///< a multiple of `dd_pad`, >= h
  const double* sign;  ///< +1 / -1, the sign the pivot should have
  const double* reg;  ///< added to the pivot, times its sign
  double* mag;  ///< magnitude the diagonal was accumulated through
  double* shift;  ///< out: what replaced it - the pivot (0: accepted)
  DDPtr d;
  DDPtr p;  ///< D and D^-1
};

struct DDKernels
{
  /// h := v - g, p := 1 / h, div := val p for the entries [0, n) of a
  /// column; false: h is not negative and finite (nothing was done)
  bool (*eliminate)(double v,
                    double g,
                    std::int64_t n,
                    const double* val,
                    DDPtr h,
                    DDPtr p,
                    DDPtr div);
  /// v -= sum of div[left[t]] val[right[t]]
  void (*products)(std::int64_t n,
                   const std::int32_t* left,
                   const std::int32_t* right,
                   DDConst div,
                   const double* val,
                   DDPtr v);
  /// c (m x n) -= a (m x k) b (k x n), m a multiple of the padding; the
  /// first row of c below its diagonal in column j is `off` + j, the ones
  /// above may be written or not (`off` < 0: all are wanted)
  void (*gemm_sub)(std::int64_t m,
                   std::int64_t n,
                   std::int64_t k,
                   DDConst a,
                   std::int64_t lda,
                   DDConst b,
                   std::int64_t ldb,
                   DDPtr c,
                   std::int64_t ldc,
                   std::int64_t off);
  /// w (k x n, column j from row j of l) := D l^T, l n x k
  void (*scale)(std::int64_t n,
                std::int64_t k,
                DDConst l,
                std::int64_t ld,
                DDConst d,
                DDPtr w);
  /// to[rel[i]] += from[i]
  void (*scatter)(std::int64_t m,
                  const std::int32_t* rel,
                  DDConst from,
                  DDPtr to);
  /// to[map[rows[i]]] -= l[i] t
  void (*axpy_scatter)(std::int64_t m,
                       const std::int32_t* rows,
                       const std::int32_t* map,
                       DDConst l,
                       DDConst t,
                       DDPtr to);
  /// The panel := L, no interchanges; `work` holds 2 h + 2 w * 8 doubles,
  /// padded
  void (*factor_panel)(const DDBlock& b, BlockStats& st, double* work);
  /// t := L^-1 t and t := L^-T t, L unit lower w x w
  void (*lower)(std::int64_t w, DDConst a, std::int64_t ld, DDPtr t);
  void (*upper)(std::int64_t w, DDConst a, std::int64_t ld, DDPtr t);
  /// t -= L^T y, L m x w, m a multiple of the padding
  void (*mult_t_sub)(std::int64_t m,
                     std::int64_t w,
                     DDConst l,
                     std::int64_t ld,
                     DDConst y,
                     DDPtr t);
  /// t[i] += from[i]
  void (*sum)(std::int64_t n, DDConst from, DDPtr t);
  /// t[i] := t[i] p[i]
  void (*multiply)(std::int64_t n, DDConst p, DDPtr t);
  /// (b p - sum of div[i] x[rows[i]]) as a double
  double (*column)(double b,
                   DDConst p,
                   std::int64_t n,
                   DDConst div,
                   const std::int32_t* rows,
                   DDConst x);
};

/// Columns factored at a time inside a panel.
inline constexpr std::int64_t dd_block = 8;

[[nodiscard]] constexpr std::int64_t dd_panel_work(std::int64_t h,
                                                   std::int64_t w) noexcept
{
  return (2 * dd_round(h)) + (2 * dd_block * w);
}

[[nodiscard]] const DDKernels& portable_dd_kernels() noexcept;
/// nullptr: not compiled in
[[nodiscard]] const DDKernels* avx2_dd_kernels() noexcept;
[[nodiscard]] const DDKernels* avx512_dd_kernels() noexcept;

}  // namespace gtlu::detail::qd
