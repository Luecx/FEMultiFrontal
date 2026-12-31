#pragma once

#include "math/packed_lower.h"
#include "math/panel_column.h"

#include <vector>

namespace mf::kernel {

// The two updates of syrk.h. X is first copied into tiles of six rows and
// tiles of eight rows, so that the kernel reads both operands contiguously.
// Large updates run in parallel. Portable builds use syrk_direct instead.
void syrk_tiled(PanelColumn<const double> x, PackedLower<> c, std::vector<double>& scratch);
void syrk_tiled(PanelColumn<const double> x, const double* signs, PackedLower<> c, std::vector<double>& scratch);

} // namespace mf::kernel
