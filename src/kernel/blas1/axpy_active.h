#pragma once

#include "math/finite.h"

#include <cstddef>
#include <span>

namespace mf::kernel {

// y[i] += a * x[i] for every i in active, which is sorted, unique and may
// have holes. Returns false if a result is not finite.
inline bool axpy_active(std::span<const int> active, double a, const double* x, double* y) {
    const std::size_t n = active.size();
    std::size_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256d factor = _mm256_set1_pd(a);
    // Inspect only the endpoints, not the whole index array. Below 75%
    // occupancy the cost of testing each potential SIMD run dominated on
    // warp9; the scalar loop below avoids it. Dense runs stay vectorized.
    if (n >= 8) {
        const auto span = static_cast<std::size_t>(active.back() - active.front()) + 1;
        if (span == n) {
            // Completely consecutive indices: four vectors per iteration.
            for (; j + 16 <= n; j += 16) {
                const int i = active.front() + static_cast<int>(j);
                for (int v = 0; v < 16; v += 4) {
                    const __m256d value = _mm256_fmadd_pd(factor, _mm256_loadu_pd(x + i + v),
                                                         _mm256_loadu_pd(y + i + v));
                    if (!all_finite(value)) { return false; }
                    _mm256_storeu_pd(y + i + v, value);
                }
            }
        }
        if (n < span - span / 4) {
            for (int i : active) {
                y[i] += a * x[i];
                if (!all_finite(y[i])) { return false; }
            }
            return true;
        }
    }
    while (j + 4 <= n) {
        const int i = active[j];
        if (active[j + 3] == i + 3) {
            const __m256d value = _mm256_fmadd_pd(factor, _mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i));
            if (!all_finite(value)) { return false; }
            _mm256_storeu_pd(y + i, value);
            j += 4;
        } else {
            y[i] += a * x[i];
            if (!all_finite(y[i])) { return false; }
            ++j;
        }
    }
#endif
    for (; j < n; ++j) {
        const int i = active[j];
        y[i] += a * x[i];
        if (!all_finite(y[i])) { return false; }
    }
    return true;
}

} // namespace mf::kernel
