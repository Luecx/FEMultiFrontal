#pragma once

#include "math/packed_lower.h"
#include "math/panel.h"

#include <span>

namespace mf::kernel {

// The update of gemmt.h without AVX2, six rows at a time. Large updates run in
// parallel. With AVX2, gemmt_rows and gemmt_indexed are faster for every size.
void gemmt_tiled(Panel<const double> l, Panel<const double> r, std::span<const int> active, PackedLower<> c);

} // namespace mf::kernel
