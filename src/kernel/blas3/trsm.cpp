#include "kernel/blas3/trsm.h"

#include "kernel/blas3/tile.h"

namespace mf::kernel {

void trsm(ColumnPanel<double> l, const double* inverse) {
    const int            size    = l.rows;
    const int            width   = l.cols;
    double* const* const columns = l.data;

    auto solve_scalar = [&](int first_row, int first_column, int last_column) {
        for (int j = first_column; j < last_column; ++j) {
            for (int r = first_row; r < size; ++r) {
                double value = columns[j][r - j];
                for (int p = 0; p < j; ++p) { value -= columns[p][r - p] * columns[p][j - p]; }
                columns[j][r - j] = value * inverse[j];
            }
        }
    };

    int j = 0;
#if defined(__AVX2__) && defined(__FMA__)
    // Solve four columns at a time, eight rows per tile. Row c of a tile holds
    // eight entries of column j + c.
    for (; j + 4 <= width; j += 4) {
        int r = width;
        for (; r + 8 <= size; r += 8) {
            double* target[4];
            for (int c = 0; c < 4; ++c) { target[c] = columns[j + c] + r - j - c; }
            Tile<4, 2> tile;
            tile.load(target, 0);
            tile.subtract(
                j, [=](int p, int c) { return (columns[p] + j - p)[c]; }, [=](int p) { return columns[p] + r - p; });

            // The four columns still depend on each other. The steps are written
            // out because GCC keeps the tile in memory when they are loops.
            auto divide = [&](int c) {
                const __m256d scale = _mm256_set1_pd(inverse[j + c]);
                for (int v = 0; v < 2; ++v) { tile.value[c][v] = _mm256_mul_pd(tile.value[c][v], scale); }
            };
            auto subtract = [&](int c, int from) {
                const __m256d factor = _mm256_set1_pd(columns[j + from][c - from]);
                for (int v = 0; v < 2; ++v) {
                    tile.value[c][v] = _mm256_fnmadd_pd(tile.value[from][v], factor, tile.value[c][v]);
                }
            };
            divide(0);
            subtract(1, 0);
            divide(1);
            subtract(2, 0);
            subtract(2, 1);
            divide(2);
            subtract(3, 0);
            subtract(3, 1);
            subtract(3, 2);
            divide(3);
            tile.store(target, 0);
        }
        solve_scalar(r, j, j + 4);
    }
#endif
    solve_scalar(width, j, width);
}

} // namespace mf::kernel
