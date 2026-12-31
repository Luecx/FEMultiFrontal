#pragma once

#include <algorithm>

namespace mf::kernel {

// Chunks of rows for the QR of tall matrices: each chunk is small enough for the
// cache. They do not depend on the number of threads, so neither does the
// result. A matrix that is not tall enough has a single chunk.
struct RowChunks {
    int rows;
    int size;
    int count;

    RowChunks(int n, int k) : rows(n), size(std::max(2048, 4 * k)), count(n / size) {
        if (count < 4) { count = 1; }
    }
    int begin(int i) const { return i * size; }
    int height(int i) const { return i + 1 == count ? rows - begin(i) : size; }
};

} // namespace mf::kernel
