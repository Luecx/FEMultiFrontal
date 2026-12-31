#include "kernel/lapack/geqr.h"

#include "kernel/lapack/blocked_qr.h"
#include "kernel/lapack/row_chunks.h"
#include "kernel/parallel_for.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace mf::kernel {

void geqr(int n, int k, const double* x, double* r, int threads) {
    const RowChunks chunks(n, k);
    if (chunks.count == 1) {
        std::vector<double> copy(x, x + static_cast<std::size_t>(n) * k);
        BlockedQR(n, k, copy.data(), threads).copy_r(r, k);
        return;
    }
    const int stacked = chunks.count * k;
    std::vector<double> triangles(static_cast<std::size_t>(stacked) * k);
    parallel_for(chunks.count, threads, [&](int i) {
        const int height = chunks.height(i);
        std::vector<double> local(static_cast<std::size_t>(height) * k);
        for (int c = 0; c < k; ++c) {
            std::copy_n(x + static_cast<std::size_t>(c) * n + chunks.begin(i), height,
                        local.data() + static_cast<std::size_t>(c) * height);
        }
        BlockedQR(height, k, local.data(), 1).copy_r(triangles.data() + static_cast<std::size_t>(i) * k, stacked);
    });
    geqr(stacked, k, triangles.data(), r, threads);
}

} // namespace mf::kernel
