#pragma once

#include "math/panel.h"

namespace mf::kernel {

// LDLT factorization of a panel with 1x1 pivots in the given order, in place.
// Afterwards the panel holds W with A = W * J * W^T, where J contains the signs
// of the pivots. Column j starts at its diagonal, so that entry (r, j) is
// a.col(j)[r - j].
//
// inverse receives sign / sqrt(|d|), d the pivots and signs their signs. Returns
// false if a pivot is not finite or not larger than tolerance in magnitude. The
// panel is then only partly factored. Rows below the leading block can still
// contain nonfinite entries, the caller has to check them.
bool ldlt_panel(ColumnPanel<double> a, double* inverse, double* d, double* signs, double tolerance);

} // namespace mf::kernel
