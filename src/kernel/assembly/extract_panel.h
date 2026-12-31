#pragma once

#include "math/packed_lower.h"
#include "math/panel_lower.h"

namespace mf::kernel {

// Copy the first to.cols columns of a triangle that is stored row by row.
void extract_panel(PackedLower<const double> from, PanelLower<double> to);

} // namespace mf::kernel
