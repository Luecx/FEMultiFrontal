#pragma once

#include <algorithm>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace mf::kernel {

inline bool contains_zero(const double* begin, const double* end) {
#if defined(__AVX2__) && defined(__FMA__)
    const __m256d zero = _mm256_setzero_pd();
    for (; end - begin >= 4; begin += 4) {
        if (_mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(begin), zero, _CMP_EQ_OQ))) { return true; }
    }
#endif
    return std::find(begin, end, 0.0) != end;
}

} // namespace mf::kernel
