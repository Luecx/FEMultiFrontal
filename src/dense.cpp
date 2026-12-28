/**
 * @file dense.cpp
 * @brief Implements contiguous row-packed symmetric Schur-complement updates.
 *
 * A single scalar Cholesky pivot contributes minus the outer product of its
 * normalized off-diagonal column. Each packed row is contiguous and can be
 * vectorized by the compiler without an external numerical library.
 */
#include "dense.h"
#include "math/packed_lower.h"

#include <cstddef>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace mf::dense {

/**
 * Subtract the symmetric outer product from a packed lower triangle.
 *
 * Each logical row has i+1 entries, keeping the inner loop contiguous. origin
 * skips already eliminated rows/columns in an inherited contribution buffer.
 * The x and packed arrays must not overlap; n counts remaining update variables.
 */
void rank_one_subtract(int n, const double* x, double* packed, int origin) {
    // Apply the scalar pivot's Schur update to each lower-triangular row
    const PackedLower lower{packed, origin};
    for (int i = 0; i < n; ++i) {
        const double scale = x[i];
        double*      target = lower.row(i);
        for (int j = 0; j <= i; ++j) {
            target[j] -= scale * x[j];
        }
    }
}

/**
 * Compute a sparse-column dot product against indirectly addressed x entries.
 *
 * Four AVX accumulators break the scalar reduction dependency while gather
 * loads the ordered sparse row indices. The final scalar tail covers short
 * columns. Reassociation changes rounding but does not alter the solve formula.
 */
double indexed_dot(int n, const int* indices, const double* values, const double* x) {
    // Accumulate sixteen sparse products per iteration with independent FMA chains
    int i = 0;
    double sum = 0.0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    for (; i + 16 <= n; i += 16) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(indices + i));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(indices + i + 4));
        const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(indices + i + 8));
        const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(indices + i + 12));
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(values + i), _mm256_i32gather_pd(x, r0, 8), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(values + i + 4), _mm256_i32gather_pd(x, r1, 8), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(values + i + 8), _mm256_i32gather_pd(x, r2, 8), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(values + i + 12), _mm256_i32gather_pd(x, r3, 8), s3);
    }

    // Reduce the independent lanes once after all vector products
    const __m256d combined = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(combined), _mm256_extractf128_pd(combined, 1));
    sum = _mm_cvtsd_f64(_mm_hadd_pd(pair, pair));
#endif
    for (; i < n; ++i) {
        sum += values[i] * x[indices[i]];
    }
    return sum;
}

} // namespace mf::dense
