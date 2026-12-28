#include "kernel/blas2/trsv_panel.h"

#include "kernel/tile.h"

namespace mf::kernel {

// Separate selects the variant with a separate diagonal and first pivot
template<bool Separate>
static void solve(ColumnPanel<const double> l, const double* diagonal, int first_pivot, const int* rows, double* work,
                  const double* rhs) {
    constexpr int              shift   = Separate ? 1 : 0;
    const int                  size    = l.rows;
    const int                  width   = l.cols;
    const double* const* const columns = l.data;

    auto row_id = [&](int r) { return Separate && r == 0 ? first_pivot : rows[r - shift]; };

    double pivots[8];
    for (int j = 0; j < width; ++j) {
        const int row = row_id(j);
        if (rhs) { work[row] += rhs[row]; }
        work[row] /= Separate ? diagonal[j] : columns[j][0];
        pivots[j] = work[row];
        for (int r = j + 1; r < width; ++r) { work[row_id(r)] -= columns[j][r - j - shift] * pivots[j]; }
    }

    int r = width;
#if defined(__AVX2__) && defined(__FMA__)
    // Load and store every entry of work once for all columns
    for (; r + 8 <= size; r += 8) {
        const int* const ids        = rows + r - shift;
        const bool       contiguous = ids[7] - ids[0] == 7;
        Tile<1, 2>       tile;
        if (contiguous) {
            tile.load(&work, ids[0]);
        } else {
            tile.gather(&work, ids);
        }
        tile.subtract(
            width, [&](int j, int) { return pivots[j]; }, [&](int j) { return columns[j] + r - j - shift; });
        if (contiguous) {
            tile.store(&work, ids[0]);
        } else {
            tile.scatter(&work, ids);
        }
    }
#endif
    for (; r < size; ++r) {
        double value = work[row_id(r)];
        for (int j = 0; j < width; ++j) { value -= columns[j][r - j - shift] * pivots[j]; }
        work[row_id(r)] = value;
    }
}

void trsv_panel(ColumnPanel<const double> l, const int* rows, double* work, const double* rhs) {
    solve<false>(l, nullptr, -1, rows, work, rhs);
}

void trsv_panel(ColumnPanel<const double> l, const double* diagonal, int first_pivot, const int* rows, double* work) {
    solve<true>(l, diagonal, first_pivot, rows, work, nullptr);
}

} // namespace mf::kernel
