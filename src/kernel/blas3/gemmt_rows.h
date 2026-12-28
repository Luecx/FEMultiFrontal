#pragma once

#include "math/packed_lower.h"
#include "math/panel.h"

#include <span>

namespace mf::kernel {

// The update of gemmt.h, one row at a time. Best for small updates.
void gemmt_rows(Panel<const double> l, Panel<const double> r, std::span<const int> active, PackedLower<> c);

} // namespace mf::kernel
