// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      qd_dd_kernels_avx2.cpp
 * @brief     The double-double kernels for AVX2 + FMA (compiled with its flags)
 * @date      Fri Dec 25 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include "qd_dd_kernels.hpp"

#if defined(__AVX2__) && defined(__FMA__)
#  define GTLU_QD_VL 4
#  include "qd_dd_kernels_impl.hpp"
#endif

namespace gtlu::detail::qd
{

const DDKernels* avx2_dd_kernels() noexcept
{
#if defined(__AVX2__) && defined(__FMA__)
  return &dd_table;
#else
  return nullptr;
#endif
}

}  // namespace gtlu::detail::qd
