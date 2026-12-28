#pragma once

#include "math/packed_lower.h"
#include "math/panel.h"

namespace mf::kernel {

// Add the contributions of the children to the columns 1 .. to.cols-1 of a front.
// Column 0 has been assembled before, so entry (0, 0) of the triangle is entry
// (1, 1) of the front.
//
// Column j of the panel starts at its diagonal, so that entry (r, j) is
// to.col(j)[r - j].
void add_panel(PackedLower<const double> from, ColumnPanel<double> to);

} // namespace mf::kernel
