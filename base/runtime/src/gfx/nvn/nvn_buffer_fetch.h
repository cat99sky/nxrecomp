// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstdint>
#include <vector>

namespace nxrt::nvn::be {
bool specialize_buffer_fetches(const std::vector<uint32_t>& spirv, uint32_t set, const std::vector<uint32_t>& bindings,
                               std::vector<uint32_t>& out);
}
