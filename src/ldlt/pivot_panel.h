#pragma once

#include "math/panel.h"

#include <cstddef>
#include <vector>

namespace mf {

// Each accepted scalar column of a 1x1/2x2 pivot is stored independently.
// left and right are rank-major arrays with physical stride dim. Their product
// reconstructs the Schur correction in the accepted pivot order.
struct PivotPanel {
    int dim = 0;
    int rank = 0;
    std::vector<double> left;
    std::vector<double> right;

    explicit PivotPanel(int width, int capacity) : dim(width) {
        left.reserve(static_cast<std::size_t>(width) * capacity);
        right.reserve(static_cast<std::size_t>(width) * capacity);
    }
    Panel<const double> l() const { return {left.data(), dim, rank, dim}; }
    Panel<const double> r() const { return {right.data(), dim, rank, dim}; }
    void append(int count) {
        const std::size_t size = static_cast<std::size_t>(rank + count) * dim;
        left.resize(size, 0.0);
        right.resize(size, 0.0);
    }
    void clear() {
        rank = 0;
        left.clear();
        right.clear();
    }
};

} // namespace mf
