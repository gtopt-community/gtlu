// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      qd_kernels.hpp
 * @brief     Internal: dense column-major kernels of the supernodal
 *            quasi-definite L D L^T, one table per instruction set
 * @date      Thu Dec 24 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 *
 * The same source (qd_kernels_impl.hpp) is compiled once per instruction
 * set and picked at run time, so a portable build of the library uses the
 * vectors of the host.  A table gives the same bits for the same call,
 * whatever the thread; two tables differ in the last bits.
 */

#pragma once

#include <cstdint>

namespace gtlu::detail::qd
{

/// What the factor of one diagonal block replaced or found.
struct BlockStats
{
  std::int32_t replaced {0};  ///< pivots replaced by a signed one
  std::int32_t two_by_two {0};
  std::int32_t positive {0};
  std::int32_t negative {0};
  double max_shift {0.0};  ///< largest |new pivot - pivot|
  bool finite {true};
};

/// One panel: h x w, column-major, the lower triangle of its first w rows
/// is the diagonal block.  The arrays have w entries, in pivot order after
/// the factor (d2 and p2 the off-diagonal of a 2x2 at its first column).
struct Block
{
  std::int32_t w;
  std::int32_t h;
  double* a;
  std::int64_t ld;
  double* sign;  ///< +1 / -1, the sign the pivot must have
  double* mag;  ///< magnitude the diagonal was accumulated through
  double* reg;  ///< added to the pivot, times its sign
  double* shift;  ///< out: new pivot - pivot (0: accepted)
  std::int32_t* perm;  ///< in: identity; out: position -> column
  double* d;
  double* d2;
  double* p;
  double* p2;  ///< D and D^-1
  double alpha;  ///< Bunch-Kaufman threshold, 0 = static 1x1 pivots
};

struct Kernels
{
  const char* name;
  /// c (m x n) -= a (m x k) b (k x n); `lower`: entries of c above its
  /// diagonal are not needed (they may be written)
  void (*gemm_sub)(std::int64_t m,
                   std::int64_t n,
                   std::int64_t k,
                   const double* a,
                   std::int64_t lda,
                   const double* b,
                   std::int64_t ldb,
                   double* c,
                   std::int64_t ldc,
                   bool lower);
  /// P A P^T = L D L^T of the diagonal block (the whole panel's columns
  /// are swapped), then the rows below become those of L
  void (*factor_panel)(const Block& b, BlockStats& st, double* work);
  /// t := L^-1 t, L unit lower w x w
  void (*lower)(std::int64_t w, const double* a, std::int64_t ld, double* t);
  /// t := L^-T t
  void (*upper)(std::int64_t w, const double* a, std::int64_t ld, double* t);
  /// y := L t, L m x w
  void (*mult)(std::int64_t m,
               std::int64_t w,
               const double* l,
               std::int64_t ld,
               const double* t,
               double* y);
  /// t -= L^T y
  void (*mult_t)(std::int64_t m,
                 std::int64_t w,
                 const double* l,
                 std::int64_t ld,
                 const double* y,
                 double* t);
};

/// Doubles `factor_panel` needs in `work` for a panel of width w.
[[nodiscard]] constexpr std::int64_t panel_work(std::int64_t w) noexcept
{
  return (10 * w) + 64;
}

[[nodiscard]] const Kernels& portable_kernels() noexcept;
/// nullptr: not compiled in (another architecture or compiler)
[[nodiscard]] const Kernels* avx2_kernels() noexcept;
[[nodiscard]] const Kernels* avx512_kernels() noexcept;

}  // namespace gtlu::detail::qd
