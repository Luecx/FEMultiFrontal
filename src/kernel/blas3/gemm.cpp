#include "kernel/blas3/gemm.h"

#include <algorithm>
#include <cstddef>

namespace mf::kernel {

void gemm(int m, int n, int k, const double* a, int lda, const double* b, int ldb, double* c, int ldc) {
    constexpr int tile = 256;
    const std::size_t sa = lda;
    for (int first = 0; first < m; first += tile) {
        const int rows = std::min(tile, m - first);
        for (int j = 0; j < n; ++j) {
            const double* s = b + static_cast<std::size_t>(j) * ldb;
            double* __restrict y = c + static_cast<std::size_t>(j) * ldc + first;
            std::fill_n(y, rows, 0.0);
            int p = 0;
            for (; p + 4 <= k; p += 4) {
                const double* x0 = a + p * sa + first;
                const double* x1 = x0 + sa;
                const double* x2 = x1 + sa;
                const double* x3 = x2 + sa;
                const double s0 = s[p], s1 = s[p + 1], s2 = s[p + 2], s3 = s[p + 3];
                for (int i = 0; i < rows; ++i) { y[i] += x0[i] * s0 + x1[i] * s1 + x2[i] * s2 + x3[i] * s3; }
            }
            for (; p < k; ++p) {
                const double* x0 = a + p * sa + first;
                for (int i = 0; i < rows; ++i) { y[i] += x0[i] * s[p]; }
            }
        }
    }
}

} // namespace mf::kernel
