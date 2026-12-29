// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      qd_dd_kernels_avx512.cpp
 * @brief     The double-double kernels for AVX-512F (compiled with its flags)
 * @date      Fri Dec 25 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include "qd_dd_kernels.hpp"

#ifdef __AVX512F__
#  define GTLU_QD_VL 8
#  include "qd_dd_kernels_impl.hpp"
#endif

namespace gtlu::detail::qd
{

const DDKernels* avx512_dd_kernels() noexcept
{
#ifdef __AVX512F__
  return &dd_table;
#else
  return nullptr;
#endif
}

}  // namespace gtlu::detail::qd
