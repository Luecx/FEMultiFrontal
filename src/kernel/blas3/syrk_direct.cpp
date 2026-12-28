#include "kernel/blas3/syrk_direct.h"

#include "dense.h"
#include "kernel/blas3/tile.h"
#include "math/finite.h"

#include <stdexcept>

namespace mf::kernel {

void syrk_direct(ColumnPanel<const double> x, PackedLower<> c) {
    const int                  n       = x.rows;
    const int                  k       = x.cols;
    const double* const* const columns = x.data;
    if (k == 1) {
        dense::rank_one_subtract(n, columns[0], c.data, c.origin);
        return;
    }

    for (int i = 0; i < n; i += 4) {
        int j = 0;
#if defined(__AVX2__) && defined(__FMA__)
        // Tiles that lie completely below the diagonal
        if (i + 4 <= n) {
            double* target[4];
            for (int r = 0; r < 4; ++r) { target[r] = c.row(i + r); }
            for (; j + 8 <= i; j += 8) {
                Tile<4, 2> tile;
                tile.load(target, j);
                tile.subtract(
                    k, [=](int p, int r) { return (columns[p] + i)[r]; }, [=](int p) { return columns[p] + j; });
                tile.store(target, j);
            }
        }
#endif

        // Entries next to the diagonal, incomplete last rows and portable builds
        for (int r = i; r < i + 4 && r < n; ++r) {
            double* const target = c.row(r);
            for (int q = j; q <= r; ++q) {
                double value = target[q];
                for (int p = 0; p < k; ++p) { value -= columns[p][r] * columns[p][q]; }
                target[q] = value;
            }
        }
    }
}

void syrk_direct(ColumnPanel<const double> x, const double* signs, PackedLower<> c) {
    const double* const* const columns = x.data;
    for (int r = 0; r < x.rows; ++r) {
        double* const target = c.row(r);
        for (int q = 0; q <= r; ++q) {
            double value = target[q];
            for (int p = 0; p < x.cols; ++p) { value -= signs[p] * columns[p][r] * columns[p][q]; }
            if (!all_finite(value)) { throw std::runtime_error("Nonfinite signed syrk update"); }
            target[q] = value;
        }
    }
}

} // namespace mf::kernel
