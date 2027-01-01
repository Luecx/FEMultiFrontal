#include "analysis/ordering/adjacency.h"

#include <numeric>

#include "support/openmp.h"

namespace mf::ordering {

Adjacency full_adjacency(const Matrix& matrix, int threads) {
    // Partition original columns among workers. Per-worker row cursors keep
    // scatter segments disjoint and preserve the serial ascending row order.
    // Both traversals use the same static partition within one team, including
    // when the runtime supplies fewer workers than requested.
    const int n = matrix.n;
    Adjacency result;
    auto& ptr = result.ptr;
    auto& adj = result.adj;
    ptr.assign(static_cast<std::size_t>(n) + 1, 0);
    if (threads > 1 && n >= 32768) {
        std::vector<std::size_t> cursor(static_cast<std::size_t>(threads) * n, 0);
#pragma omp parallel num_threads(threads)
        {
            const int worker = omp_get_thread_num();
            auto* next = cursor.data() + static_cast<std::size_t>(worker) * n;
#pragma omp for schedule(static)
            for (int c = 0; c < n; ++c) {
                for (std::size_t p = matrix.ptr[c]; p < matrix.ptr[c + 1]; ++p) {
                    const int r = matrix.row[p];
                    if (r != c) { ++next[c]; ++next[r]; }
                }
            }
#pragma omp single
            {
                // Prefix each row by worker number, matching source-column order
                for (int v = 0; v < n; ++v) {
                    std::size_t count = 0;
                    for (int t = 0; t < threads; ++t) { count += cursor[static_cast<std::size_t>(t) * n + v]; }
                    ptr[v + 1] = ptr[v] + count;
                    std::size_t offset = ptr[v];
                    for (int t = 0; t < threads; ++t) {
                        auto& entry = cursor[static_cast<std::size_t>(t) * n + v];
                        const auto size = entry;
                        entry = offset;
                        offset += size;
                    }
                }
                adj.resize(ptr[n]);
            }
#pragma omp for schedule(static)
            for (int c = 0; c < n; ++c) {
                for (std::size_t p = matrix.ptr[c]; p < matrix.ptr[c + 1]; ++p) {
                    const int r = matrix.row[p];
                    if (r != c) { adj[next[c]++] = r; adj[next[r]++] = c; }
                }
            }
        }
    } else {
        for (int c = 0; c < n; ++c) {
            for (std::size_t p = matrix.ptr[c]; p < matrix.ptr[c + 1]; ++p) {
                const int r = matrix.row[p];
                if (r != c) {
                    ++ptr[c + 1];
                    ++ptr[r + 1];
                }
            }
        }
        std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());
        adj.resize(ptr[n]);
        {
            auto next = ptr;
            for (int c = 0; c < n; ++c) {
                for (std::size_t p = matrix.ptr[c]; p < matrix.ptr[c + 1]; ++p) {
                    const int r = matrix.row[p];
                    if (r != c) {
                        adj[next[c]++] = r;
                        adj[next[r]++] = c;
                    }
                }
            }
        }
    }
    return result;
}

} // namespace mf::ordering
