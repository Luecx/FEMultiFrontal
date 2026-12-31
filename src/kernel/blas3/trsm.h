#pragma once

#include "math/panel_lower.h"

namespace mf::kernel {

// Solve X * L11^T = F21 in place for the rows below the leading triangle L11
// of a factor panel. inverse holds the reciprocal diagonal of L11.
void trsm(PanelLower<double> l, const double* inverse);

} // namespace mf::kernel
