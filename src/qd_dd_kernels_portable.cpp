// SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * @file      qd_dd_kernels_portable.cpp
 * @brief     The double-double kernels for any target
 * @date      Fri Dec 25 2026
 * @author    marcelo
 * @copyright Copyright (c) 2024-2026 Marcelo Matus. Licensed under
 *            MIT OR Apache-2.0, see LICENSE-MIT and LICENSE-APACHE
 */

#define GTLU_QD_VL 2
#include "qd_dd_kernels_impl.hpp"

namespace gtlu::detail::qd
{

const DDKernels& portable_dd_kernels() noexcept
{
  return dd_table;
}

}  // namespace gtlu::detail::qd
