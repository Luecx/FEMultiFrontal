#pragma once

#include <cmath>
#include <limits>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace mf {

// Check that all values are neither infinite nor NaN. NaN fails every
// comparison, so it is rejected as well.
inline bool all_finite(double a) { return std::isfinite(a); }

#if defined(__AVX2__) && defined(__FMA__)
/**
 * Four values at once
 *
 *    a           │  1.5 │ -2.0 │  NaN │ -inf │
 *    abs         │  1.5 │  2.0 │  NaN │  inf │
 *    abs <= max  │  yes │  yes │   no │   no │   → not all finite
 */
inline bool all_finite(__m256d a) {
    const __m256d max    = _mm256_set1_pd(std::numeric_limits<double>::max());
    const __m256d abs    = _mm256_andnot_pd(_mm256_set1_pd(-0.0), a); // clear the sign bits
    const __m256d finite = _mm256_cmp_pd(abs, max, _CMP_LE_OQ);       // NaN fails too
    return _mm256_movemask_pd(finite) == 0b1111;
}
#endif

// Several values or vectors, checked from left to right
template<class T, class... Rest>
inline bool all_finite(T a, Rest... rest) { return all_finite(a) && (all_finite(rest) && ...); }

} // namespace mf
