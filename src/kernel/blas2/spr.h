#pragma once

#include "kernel/blas1/axpy.h"
#include "math/packed_lower.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace mf::kernel {

// C -= x * x^T for the lower triangle of C with n rows. x and C do not overlap.
inline void spr(int n, const double* x, PackedLower<> c) {
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    // On large packed triangles, reuse each x vector across eight rows.
    // Small/medium triangles are faster with the simple vectorized row loop.
    if (n >= 1024) {
        constexpr int Rows = 8;
        for (; i + Rows <= n; i += Rows) {
            double* out[Rows];
            for (int r = 0; r < Rows; ++r) { out[r] = c.row(i + r); }
            int j = 0;
            for (; j + 4 <= i + 1; j += 4) {
                const __m256d source = _mm256_loadu_pd(x + j);
                for (int r = 0; r < Rows; ++r) {
                    _mm256_storeu_pd(out[r] + j, _mm256_fnmadd_pd(_mm256_set1_pd(x[i + r]), source,
                                                                _mm256_loadu_pd(out[r] + j)));
                }
            }
            // Diagonal band and partial vectors.
            for (int r = 0; r < Rows; ++r) { axpy(i + r + 1 - j, -x[i + r], x + j, out[r] + j); }
        }
    }
#endif
    for (; i < n; ++i) { axpy(i + 1, -x[i], x, c.row(i)); }
}

} // namespace mf::kernel
