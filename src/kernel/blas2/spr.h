#pragma once

#include "kernel/blas1/axpy.h"
#include "math/packed_lower.h"

namespace mf::kernel {

// C -= x * x^T for the lower triangle of C with n rows
inline void spr(int n, const double* x, PackedLower<> c) {
    for (int r = 0; r < n; ++r) { axpy(r + 1, -x[r], x, c.row(r)); }
}

} // namespace mf::kernel
