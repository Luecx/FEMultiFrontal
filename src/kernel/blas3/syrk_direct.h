#pragma once

#include "math/packed_lower.h"
#include "math/panel_column.h"

namespace mf::kernel {

// The two updates of syrk.h, reading X where it is
void syrk_direct(PanelColumn<const double> x, PackedLower<> c);
void syrk_direct(PanelColumn<const double> x, const double* signs, PackedLower<> c);

} // namespace mf::kernel
