#include "kernel/blas3/syrk_tiled.h"

#include "kernel/blas3/syrk_direct.h"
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
// Signed applies the signs and checks the results. Returns false if one of
// them is not finite.
template<bool Signed>
static bool update(ColumnPanel<const double> x, const double* signs, PackedLower<> c, std::vector<double>& scratch) {
    constexpr int MR = 6;
    constexpr int NR = 8;

    const int                  n         = x.rows;
    const int                  k         = x.cols;
    const double* const* const columns   = x.data;
    const int                  row_tiles = (n + MR - 1) / MR;
    const int                  col_tiles = (n + NR - 1) / NR;

    // Both copies share one workspace and start at a 64 byte boundary
    const std::size_t a_stride = static_cast<std::size_t>(k) * MR;
    const std::size_t b_stride = static_cast<std::size_t>(k) * NR;
    const std::size_t a_size   = (row_tiles * a_stride + 7) / 8 * 8;
    scratch.resize(a_size + col_tiles * b_stride + 8);
    const auto    address = reinterpret_cast<std::uintptr_t>(scratch.data());
    double* const a_data  = scratch.data() + ((64 - (address & 63)) & 63) / sizeof(double);
    double* const b_data  = a_data + a_size;

    for (int tile = 0; tile < row_tiles; ++tile) {
        const int first = tile * MR;
        const int count = std::min(MR, n - first);
        for (int p = 0; p < k; ++p) {
            const double* const source = columns[p] + first;
            double* const       target = a_data + tile * a_stride + p * MR;
            if (Signed && signs[p] < 0.0) {
                for (int r = 0; r < count; ++r) { target[r] = -source[r]; }
            } else {
                std::copy_n(source, count, target);
            }
        }
    }
    for (int tile = 0; tile < col_tiles; ++tile) {
        const int first = tile * NR;
        const int count = std::min(NR, n - first);
        for (int p = 0; p < k; ++p) {
            const double* const source = columns[p] + first;
            double* const       target = b_data + tile * b_stride + p * NR;
            if (count == NR) {
                std::copy_n(source, NR, target);
            } else {
                std::copy_n(source, count, target);
            }
        }
    }

    // Tasks must not throw, therefore they only report nonfinite results
    std::atomic<bool> valid{true};
    auto              fail = [&] { valid.store(false, std::memory_order_relaxed); };

    parallel_rows(row_tiles, n, k, [&](int row_tile) {
        const int           i = row_tile * MR;
        const double* const a = a_data + row_tile * a_stride;
        int                 j = 0;

        // Tiles that lie completely below the diagonal
        if (i + MR <= n) {
            double* target[MR];
            for (int r = 0; r < MR; ++r) { target[r] = c.row(i + r); }
            for (; j + NR <= i; j += NR) {
                const double* const b = b_data + j / NR * b_stride;
                Tile<MR, NR / 4>    tile;
                tile.load(target, j);
                tile.subtract(
                    k, [=](int p, int r) { return a[p * MR + r]; }, [=](int p) { return b + p * NR; });
                if (Signed && !tile.finite()) { return fail(); }
                tile.store(target, j);
            }
        }

        // Entries next to the diagonal and incomplete last rows
        for (int r = i; r < i + MR && r < n; ++r) {
            double* const       target = c.row(r);
            const double* const left   = a + (r - i);
            int                 q      = j;
            for (; q + 4 <= r + 1; q += 4) {
                const double* const b = b_data + q / NR * b_stride + q % NR;
                Tile<1, 1>          tile;
                tile.load(&target, q);
                tile.subtract(
                    k, [=](int p, int) { return left[p * MR]; }, [=](int p) { return b + p * NR; });
                if (Signed && !tile.finite()) { return fail(); }
                tile.store(&target, q);
            }
            for (; q <= r; ++q) {
                const double* const b     = b_data + q / NR * b_stride + q % NR;
                double              value = target[q];
                for (int p = 0; p < k; ++p) { value -= left[p * MR] * b[p * NR]; }
                if (Signed && !all_finite(value)) { return fail(); }
                target[q] = value;
            }
        }
    });
    return valid;
}
#endif

void syrk_tiled(ColumnPanel<const double> x, PackedLower<> c, std::vector<double>& scratch) {
#if defined(__AVX2__) && defined(__FMA__)
    update<false>(x, nullptr, c, scratch);
#else
    (void)scratch;
    syrk_direct(x, c);
#endif
}

void syrk_tiled(ColumnPanel<const double> x, const double* signs, PackedLower<> c, std::vector<double>& scratch) {
#if defined(__AVX2__) && defined(__FMA__)
    if (!update<true>(x, signs, c, scratch)) { throw std::runtime_error("Nonfinite signed syrk update"); }
#else
    (void)scratch;
    syrk_direct(x, signs, c);
#endif
}

} // namespace mf::kernel
