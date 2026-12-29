// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      qd_kernels_portable.cpp
 * @brief     The quasi-definite kernels for any target (two doubles per vector)
 * @date      Thu Dec 24 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#define GTLU_QD_VL 2
#define GTLU_QD_MV 2
#define GTLU_QD_NR 4
#define GTLU_QD_NAME "portable"
#include "qd_kernels_impl.hpp"

namespace gtlu::detail::qd
{

const Kernels& portable_kernels() noexcept
{
  return table;
}

}  // namespace gtlu::detail::qd
