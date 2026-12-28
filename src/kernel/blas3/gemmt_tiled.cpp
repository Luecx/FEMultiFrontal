#include "kernel/blas3/gemmt_tiled.h"

#include "kernel/parallel_rows.h"
#include "math/finite.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>

namespace mf::kernel {

void gemmt_tiled(Panel<const double> l, Panel<const double> r, std::span<const int> active, PackedLower<> c) {
    constexpr int MR = 6;

    const int n = static_cast<int>(active.size());
    const int k = l.cols;

    // Tasks must not throw, therefore they only report nonfinite results
    std::atomic<bool> valid{true};
    auto              fail = [&] { valid.store(false, std::memory_order_relaxed); };

    parallel_rows((n + MR - 1) / MR, n, k, [&](int row_tile) {
        const int first = row_tile * MR;
        const int count = std::min(MR, n - first);
        double*   target[MR];
        int       row[MR];
        for (int i = 0; i < count; ++i) {
            row[i]    = active[first + i];
            target[i] = c.row(row[i]);
        }

        // Columns left of the diagonal tile, with one rank loop for all rows
        for (int j = 0; j < first; ++j) {
            const int col = active[j];
            double value[MR];
            for (int i = 0; i < count; ++i) { value[i] = target[i][col]; }
            for (int p = 0; p < k; ++p) {
                const double right = r(col, p);
                for (int i = 0; i < count; ++i) { value[i] -= l(row[i], p) * right; }
            }
            for (int i = 0; i < count; ++i) {
                if (!all_finite(value[i])) { return fail(); }
                target[i][col] = value[i];
            }
        }

        // Lower triangle of the diagonal tile
        for (int i = 0; i < count; ++i) {
            for (int q = first; q <= first + i; ++q) {
                const int col   = active[q];
                double    value = target[i][col];
                for (int p = 0; p < k; ++p) { value -= l(row[i], p) * r(col, p); }
                if (!all_finite(value)) { return fail(); }
                target[i][col] = value;
            }
        }
    });
    if (!valid) { throw std::runtime_error("Nonfinite gemmt update"); }
}

} // namespace mf::kernel
