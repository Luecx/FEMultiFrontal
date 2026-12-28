#pragma once

#include "kernel/indexed_simd.h"

#include <algorithm>
#include <cmath>
#include <span>

namespace mf::kernel {

// Largest |x[i]| of all i in active, zero if there is none. Preserve the
// scalar std::max behavior: ignore NaN, accept infinity.
inline double amax(std::span<const int> active, const double* x) {
    double result = 0.0;
    std::size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    if (active.size() >= 8) {
        __m256d largest = _mm256_setzero_pd();
        const __m256d sign = _mm256_set1_pd(-0.0);
        for (; i + 4 <= active.size(); i += 4) {
            const __m256d value = _mm256_andnot_pd(sign, load_indexed4(x, active.data() + i));
            // MAXPD returns its second operand on NaN: keep the prior maximum.
            largest = _mm256_max_pd(value, largest);
        }
        alignas(32) double entries[4];
        _mm256_store_pd(entries, largest);
        for (double entry : entries) { result = std::max(result, entry); }
    } else
#endif
    {
        double other = 0.0;
        for (; i + 2 <= active.size(); i += 2) {
            result = std::max(result, std::abs(x[active[i]]));
            other = std::max(other, std::abs(x[active[i + 1]]));
        }
        result = std::max(result, other);
    }
    for (; i < active.size(); ++i) { result = std::max(result, std::abs(x[active[i]])); }
    return result;
}

} // namespace mf::kernel
