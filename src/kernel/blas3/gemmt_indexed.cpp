#include "kernel/blas3/gemmt_indexed.h"

#include "kernel/blas3/gemmt_tiled.h"
#include "kernel/blas3/tile.h"
#include "kernel/parallel_rows.h"
#include "math/finite.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace mf::kernel {

#if defined(__AVX2__) && defined(__FMA__)
// Copy the active rows of a panel into tiles of Rows rows, pivot by pivot
template<int Rows>
static void copy_tiles(Panel<const double> panel, std::span<const int> active, double* target) {
    const int n = static_cast<int>(active.size());
    for (int first = 0; first < n; first += Rows) {
        const int count = std::min(Rows, n - first);
        for (int p = 0; p < panel.cols; ++p, target += Rows) {
            const double* const source = panel.col(p);
            for (int i = 0; i < count; ++i) { target[i] = source[active[first + i]]; }
        }
    }
}
#endif

void gemmt_indexed(Panel<const double> l, Panel<const double> r, std::span<const int> active, PackedLower<> c,
                   std::vector<double>& scratch) {
#if !defined(__AVX2__) || !defined(__FMA__)
    (void)scratch;
    gemmt_tiled(l, r, active, c);
#else
    constexpr int MR = 4;
    constexpr int NR = 8;

    const int n         = static_cast<int>(active.size());
    const int k         = l.cols;
    const int row_tiles = (n + MR - 1) / MR;
    const int col_tiles = (n + NR - 1) / NR;

    // Both copies share one workspace that starts at a 64 byte boundary
    const std::size_t a_stride = static_cast<std::size_t>(k) * MR;
    const std::size_t b_stride = static_cast<std::size_t>(k) * NR;
    scratch.resize(row_tiles * a_stride + col_tiles * b_stride + 8);
    const auto    address = reinterpret_cast<std::uintptr_t>(scratch.data());
    double* const b_data  = scratch.data() + ((64 - (address & 63)) & 63) / sizeof(double);
    double* const a_data  = b_data + col_tiles * b_stride;
    copy_tiles<NR>(r, active, b_data);
    copy_tiles<MR>(l, active, a_data);

    // Tasks must not throw, therefore they only report nonfinite results
    std::atomic<bool> valid{true};
    auto              fail = [&] { valid.store(false, std::memory_order_relaxed); };

    parallel_rows(row_tiles, n, k, [&](int row_tile) {
        const int           first = row_tile * MR;
        const int           count = std::min(MR, n - first);
        const double* const a     = a_data + row_tile * a_stride;
        double*             target[MR];
        for (int i = 0; i < count; ++i) { target[i] = c.row(active[first + i]); }

        // Tiles that lie completely below the diagonal
        int j = 0;
        if (count == MR) {
            for (; j + NR <= first; j += NR) {
                const int           col        = active[j];
                const bool          contiguous = active[j + NR - 1] == col + NR - 1;
                const double* const b          = b_data + j / NR * b_stride;
                Tile<MR, NR / 4>    tile;
                if (contiguous) {
                    tile.load(target, col);
                } else {
                    tile.gather(target, &active[j]);
                }
                tile.subtract(
                    k, [=](int p, int i) { return a[p * MR + i]; }, [=](int p) { return b + p * NR; });
                if (!tile.finite()) { return fail(); }
                if (contiguous) {
                    tile.store(target, col);
                } else {
                    tile.scatter(target, &active[j]);
                }
            }
        }

        // Entries next to the diagonal and incomplete last rows
        for (int i = 0; i < count; ++i) {
            for (int q = j; q <= first + i; ++q) {
                const int           col   = active[q];
                const double* const b     = b_data + q / NR * b_stride + q % NR;
                double              value = target[i][col];
                for (int p = 0; p < k; ++p) { value -= a[p * MR + i] * b[p * NR]; }
                if (!all_finite(value)) { return fail(); }
                target[i][col] = value;
            }
        }
    });
    if (!valid) { throw std::runtime_error("Nonfinite gemmt update"); }
#endif
}

} // namespace mf::kernel
