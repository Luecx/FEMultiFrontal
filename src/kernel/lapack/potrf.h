#pragma once

#include "math/panel.h"

namespace mf::kernel {

// Cholesky factorization of the leading a.cols x a.cols block of a, in place.
// Column j starts at its diagonal, so that entry (r, j) is a.col(j)[r - j]. The
// rows below the block are not used: trsm solves them afterwards.
//
// inverse receives the reciprocal diagonal, minimum the smallest pivot. Returns
// -1, or the index of the first pivot that is not positive or not finite.
int potrf(ColumnPanel<double> a, double* inverse, double& minimum);

} // namespace mf::kernel
