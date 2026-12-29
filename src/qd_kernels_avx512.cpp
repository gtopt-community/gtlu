// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      qd_kernels_avx512.cpp
 * @brief     The quasi-definite kernels for AVX-512F (compiled with its flags)
 * @date      Thu Dec 24 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#include "qd_kernels.hpp"

#ifdef __AVX512F__
#  define GTLU_QD_VL 8
#  define GTLU_QD_MV 3
#  define GTLU_QD_NR 8
#  define GTLU_QD_NAME "avx512"
#  include "qd_kernels_impl.hpp"
#endif

namespace gtlu::detail::qd
{

const Kernels* avx512_kernels() noexcept
{
#ifdef __AVX512F__
  return &table;
#else
  return nullptr;
#endif
}

}  // namespace gtlu::detail::qd
