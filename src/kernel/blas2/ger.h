#pragma once

#include "kernel/blas1/axpy_active.h"

#include <cstddef>
#include <span>

namespace mf::kernel {

// A -= x * y^T for the listed rows and columns of A, which is stored row by row
// with stride entries per row. x belongs to rows, so that row rows[i] uses
// x[i]. y is indexed like the columns of A. Returns false if a result is not
// finite.
inline bool ger(std::span<const int> rows, const double* x, std::span<const int> columns, const double* y, double* a,
                int stride) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (!axpy_active(columns, -x[i], y, a + static_cast<std::size_t>(rows[i]) * stride)) { return false; }
    }
    return true;
}

} // namespace mf::kernel
