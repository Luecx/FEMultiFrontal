#pragma once

#include "kernel/blas1/axpy_active.h"

#include <cstddef>
#include <span>

namespace mf::kernel {

// A -= x * y^T for the listed rows and columns of A, which is stored row by row
// with stride entries per row. x belongs to rows, so that row rows[i] uses
// x[i]. y is indexed like the columns of A. The row IDs are unique and the
// column IDs are sorted and unique. Returns false if a result is not finite.
inline bool ger(std::span<const int> rows, const double* x, std::span<const int> columns, const double* y, double* a,
                int stride) {
    std::size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    // Reuse each loaded vector of y across four output rows. Short column
    // lists and the remaining rows use the ordinary active AXPY.
    if (columns.size() >= 4) {
        for (; i + 4 <= rows.size(); i += 4) {
            double* out[4];
            for (int r = 0; r < 4; ++r) { out[r] = a + static_cast<std::size_t>(rows[i + r]) * stride; }
            std::size_t j = 0;
            for (; j + 4 <= columns.size();) {
                const int c = columns[j];
                if (columns[j + 3] == c + 3) {
                    const __m256d source = _mm256_loadu_pd(y + c);
                    for (int r = 0; r < 4; ++r) {
                        const __m256d value = _mm256_fnmadd_pd(_mm256_set1_pd(x[i + r]), source,
                                                               _mm256_loadu_pd(out[r] + c));
                        if (!all_finite(value)) { return false; }
                        _mm256_storeu_pd(out[r] + c, value);
                    }
                    j += 4;
                } else {
                    for (int r = 0; r < 4; ++r) {
                        out[r][c] -= x[i + r] * y[c];
                        if (!all_finite(out[r][c])) { return false; }
                    }
                    ++j;
                }
            }
            for (; j < columns.size(); ++j) {
                const int c = columns[j];
                for (int r = 0; r < 4; ++r) {
                    out[r][c] -= x[i + r] * y[c];
                    if (!all_finite(out[r][c])) { return false; }
                }
            }
        }
    }
#endif
    for (; i < rows.size(); ++i) {
        if (!axpy_active(columns, -x[i], y, a + static_cast<std::size_t>(rows[i]) * stride)) { return false; }
    }
    return true;
}

} // namespace mf::kernel
