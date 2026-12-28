#pragma once

#include "math/panel.h"

namespace mf::kernel {

// Solve X * L11^T = F21 in place for the rows below the leading triangle L11
// of a factor panel. Column j starts at its diagonal, so that entry (r, j) is
// l.col(j)[r - j]. inverse holds the reciprocal diagonal of L11.
void trsm(ColumnPanel<double> l, const double* inverse);

} // namespace mf::kernel
