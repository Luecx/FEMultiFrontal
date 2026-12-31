#pragma once

#include "math/panel_lower.h"

namespace mf::kernel {

// Cholesky factorization of the leading a.cols x a.cols block of a, in place.
// The rows below the block are not used: trsm solves them afterwards.
//
// inverse receives the reciprocal diagonal, minimum the smallest pivot. Returns
// -1, or the index of the first pivot that is not positive or not finite.
int potrf(PanelLower<double> a, double* inverse, double& minimum);

} // namespace mf::kernel
