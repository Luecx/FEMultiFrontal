#pragma once

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace mf::kernel {

// Sum of x[i] * y[index[i]], for a sparse column x with the row numbers index.
// With AVX2, four independent sums avoid waiting for the previous addition.
inline double dot_indexed(int n, const double* x, const int* index, const double* y) {
    int    i   = 0;
    double sum = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    for (; i + 16 <= n; i += 16) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(index + i));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(index + i + 4));
        const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(index + i + 8));
        const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(index + i + 12));
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_i32gather_pd(y, r0, 8), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 4), _mm256_i32gather_pd(y, r1, 8), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 8), _mm256_i32gather_pd(y, r2, 8), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 12), _mm256_i32gather_pd(y, r3, 8), s3);
    }

    const __m256d combined = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(combined), _mm256_extractf128_pd(combined, 1));
    sum = _mm_cvtsd_f64(_mm_hadd_pd(pair, pair));
#endif
    for (; i < n; ++i) {
        sum += x[i] * y[index[i]];
    }
    return sum;
}

} // namespace mf::kernel
