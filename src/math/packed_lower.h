#pragma once

#include <cstddef>

namespace mf {

// Number of entries in a lower triangle with n rows, stored row by row
constexpr std::size_t packed_size(std::size_t n) { return n * (n + 1) / 2; }

// View of a lower triangle that is stored row by row. origin skips rows and
// columns that are already eliminated: (0, 0) is the first live entry, which
// lies at position (origin, origin) of the stored triangle.
template<class T = double>
struct PackedLower {
    T*  data;
    int origin = 0;

    // Access by row, and by row and column with c <= r
    T* row(int r) const { return data + packed_size(static_cast<std::size_t>(origin + r)) + origin; }
    T& operator()(int r, int c) const { return row(r)[c]; }
};

// PackedLower{values, origin} takes the entry type from the pointer
template<class T>
PackedLower(T*, int) -> PackedLower<T>;

} // namespace mf
