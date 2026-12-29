#pragma once

#include "kernel/tile.h"
#include "kernel/indexed_simd.h"
#include "math/finite.h"
#include "math/panel.h"

#include <cstddef>
#include <span>

namespace mf::kernel {

#if defined(__AVX2__) && defined(__FMA__)
// Update four nonconsecutive rows in pivot order, using scalar indexed loads
// rather than hardware gather. Scatter only after validating the result.
inline bool gemv_indexed4(Panel<const double> a, const double* x, std::ptrdiff_t x_stride,
                          const int* ids, double* y) {
    __m256d value = load_indexed4(y, ids);
    for (int p = 0; p < a.cols; ++p) {
        value = _mm256_fnmadd_pd(_mm256_set1_pd(x[p * x_stride]), load_indexed4(a.col(p), ids), value);
    }
    if (!all_finite(value)) { return false; }
    store_indexed4(y, ids, value);
    return true;
}

// The update of gemv for 4*Vectors neighbouring rows. a points to the first
// row in the first column.
template<int Vectors>
inline bool gemv_tile(int k, const double* a, std::ptrdiff_t a_stride, const double* x, std::ptrdiff_t x_stride,
                      double* y) {
    Tile<1, Vectors> tile;
    tile.load(&y, 0);
    tile.subtract(
        k, [=](int p, int) { return x[p * x_stride]; }, [=](int p) { return a + p * a_stride; });
    if (!tile.finite()) { return false; }
    tile.store(&y, 0);
    return true;
}
#endif

// y -= A * x for the rows of A and y that are listed in active, which is sorted
// and unique and may have holes. The entries of x are x_stride apart, so that x can be a
// row of another panel. Returns false if a result is not finite.
inline bool gemv(Panel<const double> a, const double* x, std::ptrdiff_t x_stride, std::span<const int> active,
                 double* y) {
    const int k = a.cols;
    if (k == 0) {
        for (int row : active) { if (!all_finite(y[row])) { return false; } }
        return true;
    }
#if defined(__AVX2__) && defined(__FMA__)
    const std::ptrdiff_t a_stride = a.stride;
    const std::size_t    n        = active.size();
    // A cheap density heuristic; do not scan active just to choose a kernel.
    const std::size_t span = n ? static_cast<std::size_t>(active.back() - active.front()) + 1 : 0;
    const bool sparse = n >= 8 && n < span - span / 4;
    for (std::size_t j = 0; j < n;) {
        const int           row    = active[j];
        const double* const source = a.data + row;

        // Take as many neighbouring rows at once as possible
        auto free_run = [&](int count) { return j + count <= n && active[j + count - 1] == row + count - 1; };
        bool valid    = true;
        if (!free_run(4)) {
            if (sparse && j + 4 <= n) {
                if (!gemv_indexed4(a, x, x_stride, active.data() + j, y)) { return false; }
                j += 4;
                continue;
            }
            double value = y[row];
            for (int p = 0; p < k; ++p) { value -= x[p * x_stride] * source[p * a_stride]; }
            valid  = all_finite(value);
            y[row] = value;
            ++j;
        } else if (free_run(32)) {
            valid = gemv_tile<8>(k, source, a_stride, x, x_stride, y + row);
            j += 32;
        } else if (free_run(16)) {
            valid = gemv_tile<4>(k, source, a_stride, x, x_stride, y + row);
            j += 16;
        } else if (free_run(8)) {
            valid = gemv_tile<2>(k, source, a_stride, x, x_stride, y + row);
            j += 8;
        } else {
            valid = gemv_tile<1>(k, source, a_stride, x, x_stride, y + row);
            j += 4;
        }
        if (!valid) { return false; }
    }
#else
    // Column by column, which reads A contiguously
    for (int p = 0; p < k; ++p) {
        const double        factor = x[p * x_stride];
        const double* const source = a.col(p);
        for (int row : active) { y[row] -= factor * source[row]; }
    }
    for (int row : active) {
        if (!all_finite(y[row])) { return false; }
    }
#endif
    return true;
}

} // namespace mf::kernel
