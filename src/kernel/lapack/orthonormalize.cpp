#include "kernel/lapack/orthonormalize.h"

#include "kernel/blas3/gemm.h"
#include "kernel/lapack/blocked_qr.h"
#include "kernel/lapack/row_chunks.h"
#include "kernel/parallel_for.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace mf::kernel {

void orthonormalize(int n, int k, double* x, int threads) {
    const RowChunks chunks(n, k);
    if (chunks.count == 1) {
        BlockedQR(n, k, x, threads).form_q();
        return;
    }

    // Factor all chunks on their own, X_i = Q_i R_i
    const int stacked = chunks.count * k;
    std::vector<double> r(static_cast<std::size_t>(stacked) * k);
    parallel_for(chunks.count, threads, [&](int i) {
        const int height = chunks.height(i);
        std::vector<double> local(static_cast<std::size_t>(height) * k);
        for (int c = 0; c < k; ++c) {
            std::copy_n(x + static_cast<std::size_t>(c) * n + chunks.begin(i), height,
                        local.data() + static_cast<std::size_t>(c) * height);
        }
        BlockedQR qr(height, k, local.data(), 1);
        qr.copy_r(r.data() + static_cast<std::size_t>(i) * k, stacked);
        qr.form_q();
        for (int c = 0; c < k; ++c) {
            std::copy_n(local.data() + static_cast<std::size_t>(c) * height, height,
                        x + static_cast<std::size_t>(c) * n + chunks.begin(i));
        }
    });

    // The stacked R_i = S R, so X = Q R with Q_i S_i as the chunks of Q
    orthonormalize(stacked, k, r.data(), threads);
    parallel_for(chunks.count, threads, [&](int i) {
        const int height = chunks.height(i);
        std::vector<double> local(static_cast<std::size_t>(height) * k);
        gemm(height, k, k, x + chunks.begin(i), n, r.data() + static_cast<std::size_t>(i) * k, stacked,
             local.data(), height);
        for (int c = 0; c < k; ++c) {
            std::copy_n(local.data() + static_cast<std::size_t>(c) * height, height,
                        x + static_cast<std::size_t>(c) * n + chunks.begin(i));
        }
    });
}

} // namespace mf::kernel
