#include "kernel/lapack/blocked_qr.h"

#include "kernel/lapack/householder.h"
#include "kernel/parallel_for.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace mf::kernel {
namespace {
constexpr int block = 32;
constexpr int tile  = 32;
} // namespace

BlockedQR::BlockedQR(int n, int k, double* x, int threads) : n_(n), k_(k), x_(x), threads_(threads) {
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
            if (j + 1 < width) { larf_columns(height - j, v, tau[j], column + n, n, width - j - 1); }
        }
        larft(height, width, h.v.data(), tau, h.t.data());
        apply(h, first + width, true);
        reflectors_.push_back(std::move(h));
    }
}

void BlockedQR::copy_r(double* r, int ldr) const {
    for (int c = 0; c < k_; ++c) {
        const double* column = x_ + static_cast<std::size_t>(c) * n_;
        double* out = r + static_cast<std::size_t>(c) * ldr;
        std::copy_n(column, c + 1, out);
        std::fill(out + c + 1, out + k_, 0.0);
    }
}

void BlockedQR::form_q() {
    // Q = H_0 H_1 ... applied to the first k columns of the identity
    std::fill_n(x_, static_cast<std::size_t>(n_) * k_, 0.0);
    for (int j = 0; j < k_; ++j) { x_[static_cast<std::size_t>(j) * n_ + j] = 1.0; }
    for (auto h = reflectors_.rbegin(); h != reflectors_.rend(); ++h) { apply(*h, h->first, false); }
}

void BlockedQR::apply(const BlockReflector& h, int begin, bool transpose) {
    parallel_for((k_ - begin + tile - 1) / tile, threads_, [&](int i) {
        std::vector<double> work(static_cast<std::size_t>(h.width) * tile);
        const int c = begin + i * tile;
        larfb(h.height, h.width, std::min(tile, k_ - c), h.v.data(), h.t.data(),
              x_ + static_cast<std::size_t>(c) * n_ + h.first, n_, transpose, work.data());
    });
}

} // namespace mf::kernel
