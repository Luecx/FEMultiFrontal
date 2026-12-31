#pragma once

#include "math/packed_lower.h"
#include "math/panel_column.h"

#include <vector>

namespace mf::kernel {

// C -= X * X^T for the lower triangle of C, which has as many rows as X.
// scratch is working memory that the caller keeps between calls.
void syrk(PanelColumn<const double> x, PackedLower<> c, std::vector<double>& scratch);

// C -= X * S * X^T with the signs S = diag(+-1). Throws if a result is not finite.
void syrk(PanelColumn<const double> x, const double* signs, PackedLower<> c, std::vector<double>& scratch);

} // namespace mf::kernel
