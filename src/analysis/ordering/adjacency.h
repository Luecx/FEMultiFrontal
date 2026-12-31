#pragma once

#include "femf/matrix.h"

#include <cstddef>
#include <vector>

namespace mf::ordering {

// Neighbors of every unknown without itself, sorted
struct Adjacency {
    std::vector<std::size_t> ptr;
    std::vector<int>         adj;
};

// Build both triangles of the pattern from the stored lower one
Adjacency full_adjacency(const Matrix& matrix, int threads);

} // namespace mf::ordering
