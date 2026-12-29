// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      qd_kernels_avx2.cpp
 * @brief     The quasi-definite kernels for AVX2 + FMA (compiled with its
 * flags)
 * @date      Thu Dec 24 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include "qd_kernels.hpp"

#if defined(__AVX2__) && defined(__FMA__)
#  define GTLU_QD_VL 4
#  define GTLU_QD_MV 3
#  define GTLU_QD_NR 4
#  define GTLU_QD_NAME "avx2"
#  include "qd_kernels_impl.hpp"
#endif

namespace gtlu::detail::qd
{

const Kernels* avx2_kernels() noexcept
{
#if defined(__AVX2__) && defined(__FMA__)
  return &table;
#else
  return nullptr;
#endif
}

}  // namespace gtlu::detail::qd
