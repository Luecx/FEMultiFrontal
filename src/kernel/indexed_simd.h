#pragma once

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

namespace mf::kernel {

// On Zen 3, independent scalar loads into a short SIMD vector outperform
// hardware gather for the indexed BLAS-1/2 kernels.
inline __m256d load_indexed4(const double* x, const int* ids) {
    return _mm256_setr_pd(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]]);
}

inline void store_indexed4(double* x, const int* ids, __m256d value) {
    alignas(32) double entries[4];
    _mm256_store_pd(entries, value);
    for (int i = 0; i < 4; ++i) { x[ids[i]] = entries[i]; }
}

inline double horizontal_sum4(__m256d value) {
    const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(value), _mm256_extractf128_pd(value, 1));
    return _mm_cvtsd_f64(_mm_hadd_pd(pair, pair));
}

} // namespace mf::kernel
#endif
