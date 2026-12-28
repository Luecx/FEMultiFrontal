#pragma once

#include "kernel/blas3/trsm.h"
#include "math/panel.h"

#include <algorithm>
#include <cmath>
#include <limits>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace mf::kernel {

// Common code of potrf and ldlt_panel. Both write the leading block of a panel
// as W * J * W^T. J is the identity for potrf (Signed = false), and holds the
// signs of the pivots for ldlt_panel (Signed = true).
//
// d and signs are only used if Signed is true. A pivot has to be positive if
// Signed is false, and larger than tolerance in magnitude if it is true.
struct PivotOutput {
    double* inverse;
    double* d         = nullptr;
    double* signs     = nullptr;
    double  tolerance = 0.0;

    PivotOutput from(int first) const {
        return {inverse + first, d ? d + first : nullptr, signs ? signs + first : nullptr, tolerance};
    }
};

template<bool Signed>
inline double apply_sign(double x, const double* signs, int p) {
    if constexpr (Signed) {
        return signs[p] * x;
    } else {
        return x;
    }
}

// trsm for the rows below the leading block. inverse already contains the sign
// of the pivot, so the leading block needs J as well while the rows are solved.
template<bool Signed>
void solve_below_leading_block(ColumnPanel<double> a, const PivotOutput& out) {
    auto apply_signs = [&] {
        if constexpr (Signed) {
            for (int j = 0; j < a.cols; ++j) {
                if (out.signs[j] < 0.0) {
                    for (int r = j + 1; r < a.cols; ++r) { a.col(j)[r - j] = -a.col(j)[r - j]; }
                }
            }
        }
    };
    apply_signs();
    trsm(a, out.inverse);
    apply_signs();
}

// Column by column, for small blocks
template<bool Signed>
int factor_small_block(ColumnPanel<double> a, const PivotOutput& out, double& minimum) {
    const int             width   = a.cols;
    double* const* const  columns = a.data;
    const double* const   signs   = out.signs;
    minimum                       = std::numeric_limits<double>::infinity();
    for (int j = 0; j < width; ++j) {
        double pivot = columns[j][0];
        for (int p = 0; p < j; ++p) {
            const double x = columns[p][j - p];
            pivot -= apply_sign<Signed>(x, signs, p) * x;
        }
        if constexpr (Signed) {
            if (!std::isfinite(pivot) || !(std::abs(pivot) > out.tolerance)) { return j; }
            out.d[j]       = pivot;
            out.signs[j]   = pivot > 0.0 ? 1.0 : -1.0;
            minimum        = std::min(minimum, std::abs(pivot));
            columns[j][0]  = std::sqrt(std::abs(pivot));
            out.inverse[j] = out.signs[j] / columns[j][0];
        } else {
            if (!(pivot > 0.0) || !std::isfinite(pivot)) { return j; }
            minimum        = std::min(minimum, pivot);
            columns[j][0]  = std::sqrt(pivot);
            out.inverse[j] = 1.0 / columns[j][0];
        }
        for (int r = j + 1; r < width; ++r) {
            double value = columns[j][r - j];
            for (int p = 0; p < j; ++p) { value -= columns[p][r - p] * apply_sign<Signed>(columns[p][j - p], signs, p); }
            columns[j][r - j] = value * out.inverse[j];
            if constexpr (Signed) {
                if (!std::isfinite(columns[j][r - j])) { return j; }
            }
        }
    }
    return -1;
}

// Factor the leading a.cols x a.cols block of a. Column j starts at its
// diagonal. Returns -1, or the index of the first pivot that is not accepted.
// minimum becomes the smallest pivot magnitude.
template<bool Signed>
int factor_leading_block(ColumnPanel<double> a, const PivotOutput& out, double& minimum) {
    constexpr int block_size = 32;
    const int     width      = a.cols;
    if (width <= block_size) { return factor_small_block<Signed>(a, out, minimum); }

    double* const* const columns = a.data;
    const double* const  signs   = out.signs;
    minimum                      = std::numeric_limits<double>::infinity();
    for (int first = 0; first < width; first += block_size) {
        const int count = std::min(block_size, width - first);
        const int end   = first + count;

        // All earlier blocks are already subtracted from this one
        const ColumnPanel<double> block{columns + first, width - first, count};
        const PivotOutput         block_out = out.from(first);
        double                    block_minimum;
        const int                 bad = factor_small_block<Signed>(block, block_out, block_minimum);
        minimum                       = std::min(minimum, block_minimum);
        if (bad != -1) { return first + bad; }
        solve_below_leading_block<Signed>(block, block_out);

        // Subtract the block from column c. Every column can run in its own task.
        auto update_column = [&](int c) {
            int r = c;
#if defined(__AVX2__) && defined(__FMA__)
            for (; r + 4 <= width; r += 4) {
                __m256d values = _mm256_loadu_pd(columns[c] + r - c);
                for (int p = first; p < end; ++p) {
                    values = _mm256_fnmadd_pd(_mm256_loadu_pd(columns[p] + r - p),
                                              _mm256_set1_pd(apply_sign<Signed>(columns[p][c - p], signs, p)), values);
                }
                _mm256_storeu_pd(columns[c] + r - c, values);
            }
#endif
            for (; r < width; ++r) {
                double value = columns[c][r - c];
                for (int p = first; p < end; ++p) {
                    value -= columns[p][r - p] * apply_sign<Signed>(columns[p][c - p], signs, p);
                }
                columns[c][r - c] = value;
            }
        };
#ifdef _OPENMP
        // Fewer than eight tasks do not pay for their creation
        if (width - end >= 64 && omp_in_parallel() && omp_get_num_threads() > 1) {
#pragma omp taskloop grainsize(8) shared(update_column)
            for (int c = end; c < width; ++c) { update_column(c); }
            continue;
        }
#endif
        for (int c = end; c < width; ++c) { update_column(c); }
    }
    return -1;
}

} // namespace mf::kernel
