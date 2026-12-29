#pragma once

#include "math/packed_lower.h"
#include "math/panel.h"

namespace mf::kernel {

// Copy the first to.cols columns of a triangle that is stored row by row.
//
// Column j of the panel starts at its diagonal, so that entry (r, j) is
// to.col(j)[r - j].
void extract_panel(PackedLower<const double> from, ColumnPanel<double> to);

} // namespace mf::kernel
