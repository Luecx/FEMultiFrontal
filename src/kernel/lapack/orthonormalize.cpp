#include "kernel/lapack/orthonormalize.h"

#include "kernel/lapack/householder.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace mf::kernel {
namespace {
constexpr int block = 32;
constexpr int tile  = 32;

// Reflectors first .. first+width-1 as V (explicit ones and zeros) and T
struct BlockReflector {
    int first;
    int width;
    int height;
    std::vector<double> v;
    std::vector<double> t;

    // Apply I - V T V^T, or its transpose, to columns begin .. end-1 of x
    void apply(int n, double* x, int begin, int end, bool transpose, int threads) const {
        const int tiles = (end - begin + tile - 1) / tile;
        if (tiles <= 0) { return; }
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if (threads > 1 && tiles > 1)
#endif
        {
            std::vector<double> work(static_cast<std::size_t>(width) * tile);
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
            for (int i = 0; i < tiles; ++i) {
                const int c = begin + i * tile;
                larfb(height, width, std::min(tile, end - c), v.data(), t.data(),
                      x + static_cast<std::size_t>(c) * n + first, n, transpose, work.data());
            }
        }
        static_cast<void>(threads);
    }
};
} // namespace

void orthonormalize(int n, int k, double* x, int threads) {
    std::vector<BlockReflector> reflectors;
    for (int first = 0; first < k; first += block) {
        // Factor the panel, and keep its reflectors outside of x
        const int width  = std::min(block, k - first);
        const int height = n - first;
        BlockReflector h{first, width, height, std::vector<double>(static_cast<std::size_t>(height) * width, 0.0),
                         std::vector<double>(static_cast<std::size_t>(width) * width)};
        double tau[block];
        for (int j = 0; j < width; ++j) {
            double* column = x + static_cast<std::size_t>(first + j) * n + first + j;
            double* v      = h.v.data() + static_cast<std::size_t>(j) * height + j;
            tau[j] = larfg(height - j, column).tau;
            v[0] = 1.0;
            std::copy(column + 1, column + height - j, v + 1);
            larf_columns(height - j, v, tau[j], column + n, n, width - j - 1);
        }
        larft(height, width, h.v.data(), tau, h.t.data());
        h.apply(n, x, first + width, k, true, threads);
        reflectors.push_back(std::move(h));
    }

    // Q = H_0 H_1 ... applied to the first k columns of the identity
    std::fill_n(x, static_cast<std::size_t>(n) * k, 0.0);
    for (int j = 0; j < k; ++j) { x[static_cast<std::size_t>(j) * n + j] = 1.0; }
    for (auto h = reflectors.rbegin(); h != reflectors.rend(); ++h) {
        h->apply(n, x, h->first, k, false, threads);
    }
}

} // namespace mf::kernel
