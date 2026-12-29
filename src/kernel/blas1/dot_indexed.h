#pragma once

#include "kernel/indexed_simd.h"

namespace mf::kernel {

// Sum of x[i] * y[index[i]], for a sparse column x with the row numbers index.
// Independent sums hide latency; the accumulation order need not match a
// sequential dot product.
inline double dot_indexed(int n, const double* x, const int* index, const double* y) {
    int i = 0;
    double sum = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
    if (n >= 16) {
        __m256d s0 = _mm256_setzero_pd();
        __m256d s1 = _mm256_setzero_pd();
        for (; i + 8 <= n; i += 8) {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), load_indexed4(y, index + i), s0);
            s1 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 4), load_indexed4(y, index + i + 4), s1);
        }
        sum = horizontal_sum4(s0) + horizontal_sum4(s1);
    } else if (n >= 8) {
        double other = 0.0;
        for (; i + 2 <= n; i += 2) {
            sum += x[i] * y[index[i]];
            other += x[i + 1] * y[index[i + 1]];
        }
        sum += other;
    }
#endif
    for (; i < n; ++i) { sum += x[i] * y[index[i]]; }
    return sum;
}

} // namespace mf::kernel
