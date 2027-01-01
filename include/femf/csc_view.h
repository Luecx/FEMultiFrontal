/**
 * @file csc_view.h
 * @brief A sparse matrix that belongs to somebody else.
 */
#pragma once

#include <cstddef>

namespace mf {

/**
 * @brief Compressed columns of another library, without a copy.
 *
 * Column c has the entries ptr[c] to ptr[c + 1] of row and values. The indices
 * start at zero, ptr[0] is 0, and the rows of a column are sorted without
 * duplicates. Entries that are zero are allowed and stay in the pattern.
 *
 * The solver reads a view only during the call that gets it. It calculates with
 * double, other scalars are converted.
 */
template<typename Scalar, typename StorageIndex>
struct CSCView {
    std::size_t         rows = 0;
    std::size_t         cols = 0;
    const StorageIndex* ptr = nullptr;
    const StorageIndex* row = nullptr;
    const Scalar*       values = nullptr; // not read by analyze
};

} // namespace mf
