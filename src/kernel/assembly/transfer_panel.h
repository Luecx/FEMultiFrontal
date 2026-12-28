#pragma once

#include "math/packed_lower.h"
#include "math/panel.h"

#include <algorithm>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace mf::kernel {

// Common code of add_panel (Add = true) and extract_panel (Add = false): move
// the columns First .. to.cols-1 of a front from a triangle that is stored row
// by row into columns that start at their diagonal. Entry (0, 0) of the triangle
// is entry (First, First) of the front.
//
// Blocks of 4x4 are transposed, the rest is moved entry by entry.
template<bool Add, int First>
void transfer_panel(PackedLower<const double> from, ColumnPanel<double> to) {
    const int            size    = to.rows;
    const int            width   = to.cols;
    double* const* const columns = to.data;
    if (width <= First) { return; }

    auto move_rows = [&](int begin, int end, int first_column) {
        for (int r = begin; r < end; ++r) {
            const double* const source = from.row(r - First);
            for (int j = first_column; j < width && j <= r; ++j) {
                if constexpr (Add) {
                    columns[j][r - j] += source[j - First];
                } else {
                    columns[j][r - j] = source[j - First];
                }
            }
        }
    };
    int r = First;
#if defined(__AVX2__) && defined(__FMA__)
    // Rows r .. r+3 of the columns c .. c+3, of which the first `count` are stored
    auto move_tile = [&](int r, int c, int count) {
        const __m256d x0       = _mm256_loadu_pd(from.row(r - First) + c - First);
        const __m256d x1       = _mm256_loadu_pd(from.row(r - First + 1) + c - First);
        const __m256d x2       = _mm256_loadu_pd(from.row(r - First + 2) + c - First);
        const __m256d x3       = _mm256_loadu_pd(from.row(r - First + 3) + c - First);
        const __m256d t0       = _mm256_unpacklo_pd(x0, x1);
        const __m256d t1       = _mm256_unpackhi_pd(x0, x1);
        const __m256d t2       = _mm256_unpacklo_pd(x2, x3);
        const __m256d t3       = _mm256_unpackhi_pd(x2, x3);
        const __m256d values[] = {_mm256_permute2f128_pd(t0, t2, 0x20), _mm256_permute2f128_pd(t1, t3, 0x20),
                                  _mm256_permute2f128_pd(t0, t2, 0x31), _mm256_permute2f128_pd(t1, t3, 0x31)};
        for (int j = 0; j < count; ++j) {
            double* const target = columns[c + j] + r - c - j;
            if constexpr (Add) {
                _mm256_storeu_pd(target, _mm256_add_pd(_mm256_loadu_pd(target), values[j]));
            } else {
                _mm256_storeu_pd(target, values[j]);
            }
        }
    };

    // The first rows cross the diagonal
    move_rows(First, std::min(size, 4), First);
    for (r = 4; r + 4 <= size; r += 4) {
        int j = First;
        if constexpr (First == 1) {
            // Columns 1 to 3, so that the following tiles start at multiples of 4
            if (width >= 4) {
                move_tile(r, 1, 3);
                j = 4;
            }
        }
        if (First == 0 || j == 4) {
            for (; j + 4 <= width && j + 3 <= r; j += 4) { move_tile(r, j, 4); }
        }
        move_rows(r, r + 4, j);
    }
#endif
    move_rows(r, size, First);
}

} // namespace mf::kernel
