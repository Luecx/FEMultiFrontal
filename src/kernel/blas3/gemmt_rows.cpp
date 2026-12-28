#include "kernel/blas3/gemmt_rows.h"

#include "kernel/blas3/tile.h"
#include "math/finite.h"

#include <cstddef>
#include <stdexcept>

namespace mf::kernel {

#if defined(__AVX2__) && defined(__FMA__)
// Update 4*Vectors neighbouring entries of one row. left and right point to
// the coefficients of the first pivot.
template<int Vectors>
static void update(double* target, int k, const double* left, std::ptrdiff_t l_stride, const double* right,
                   std::ptrdiff_t r_stride) {
    Tile<1, Vectors> tile;
    tile.load(&target, 0);
    tile.subtract(
        k, [=](int p, int) { return left[p * l_stride]; }, [=](int p) { return right + p * r_stride; });
    if (!tile.finite()) { throw std::runtime_error("Nonfinite gemmt update"); }
    tile.store(&target, 0);
}
#endif

void gemmt_rows(Panel<const double> l, Panel<const double> r, std::span<const int> active, PackedLower<> c) {
    const int            k        = l.cols;
    const std::ptrdiff_t l_stride = l.stride;
    const std::ptrdiff_t r_stride = r.stride;
    const int* const     columns  = active.data();

    for (std::size_t i = 0; i < active.size(); ++i) {
        double* const       target = c.row(columns[i]);
        const double* const left   = l.data + columns[i];
        for (std::size_t j = 0; j <= i;) {
            const int           col   = columns[j];
            const double* const right = r.data + col;
#if defined(__AVX2__) && defined(__FMA__)
            // Take as many neighbouring columns at once as possible
            auto free_run = [&](int count) { return j + count <= i + 1 && columns[j + count - 1] == col + count - 1; };
            if (free_run(4)) {
                int count = 4;
                if (free_run(32)) {
                    update<8>(target + col, k, left, l_stride, right, r_stride);
                    count = 32;
                } else if (free_run(16)) {
                    update<4>(target + col, k, left, l_stride, right, r_stride);
                    count = 16;
                } else if (free_run(8)) {
                    update<2>(target + col, k, left, l_stride, right, r_stride);
                    count = 8;
                } else {
                    update<1>(target + col, k, left, l_stride, right, r_stride);
                }
                j += count;
                continue;
            }
#endif
            double value = target[col];
            for (int p = 0; p < k; ++p) { value -= left[p * l_stride] * right[p * r_stride]; }
            if (!all_finite(value)) { throw std::runtime_error("Nonfinite gemmt update"); }
            target[col] = value;
            ++j;
        }
    }
}

} // namespace mf::kernel
