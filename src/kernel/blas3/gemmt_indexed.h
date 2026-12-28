#pragma once

#include "math/packed_lower.h"
#include "math/panel.h"

#include <span>
#include <vector>

namespace mf::kernel {

// The update of gemmt.h. The active rows of L and R are first copied into tiles,
// so that holes in active cost little. Large updates run in parallel. Portable
// builds use gemmt_tiled instead.
void gemmt_indexed(Panel<const double> l, Panel<const double> r, std::span<const int> active, PackedLower<> c,
                   std::vector<double>& scratch);

} // namespace mf::kernel
