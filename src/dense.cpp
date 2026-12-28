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

} // namespace mf::dense
