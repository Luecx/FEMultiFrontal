#pragma once

#include <cstddef>
#include <numeric>
#include <vector>

namespace mf {

/**
 * Build a compressed column pattern from entries in any order.
 *
 * for_each calls its argument with (row, column, source) for every entry, and
 * must give the same entries each time. source is the position of the value in
 * the input. Filling the rows first leaves every column sorted, in linear time.
 */
template<class ForEach>
void build_pattern(int rows, int columns, std::vector<std::size_t>& ptr, std::vector<int>& row,
                   std::vector<std::size_t>& source, const ForEach& for_each) {
    std::vector<std::size_t> row_ptr(static_cast<std::size_t>(rows) + 1, 0);
    ptr.assign(static_cast<std::size_t>(columns) + 1, 0);
    for_each([&](int r, int c, std::size_t) { ++row_ptr[r + 1]; ++ptr[c + 1]; });
    std::partial_sum(row_ptr.begin(), row_ptr.end(), row_ptr.begin());
    std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());

    std::vector<int>         row_column(ptr.back());
    std::vector<std::size_t> row_source(ptr.back());
    auto next = row_ptr;
    for_each([&](int r, int c, std::size_t p) {
        const auto q = next[r]++;
        row_column[q] = c;
        row_source[q] = p;
    });

    row.resize(ptr.back());
    source.resize(ptr.back());
    next = ptr;
    for (int r = 0; r < rows; ++r) {
        for (auto p = row_ptr[r]; p < row_ptr[r + 1]; ++p) {
            const auto q = next[row_column[p]]++;
            row[q]    = r;
            source[q] = row_source[p];
        }
    }
}

} // namespace mf
