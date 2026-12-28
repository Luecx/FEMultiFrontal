#pragma once

#include "math/finite.h"

#include <cstddef>
#include <span>

namespace mf::kernel {

// y[i] += a * x[i] for every i in active, which is sorted and may have holes.
// Returns false if a result is not finite.
inline bool axpy_active(std::span<const int> active, double a, const double* x, double* y) {
    const std::size_t n = active.size();
    std::size_t       j = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256d factor = _mm256_set1_pd(a);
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
