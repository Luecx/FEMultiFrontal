/**
 * @file ldlt_schur.cpp
 * @brief Six-row, eight-column rank-k Schur updates with independent tiles.
 *
 * Unlike the SPD kernel, the two operands need not match: an indefinite
 * 2x2 D block is represented by L and L*D. Process entire output tiles
 * with shared right-hand panels, including holes from delayed pivots.
 */
#include "ldlt_schur.h"
#include "math/finite.h"
#include "math/packed_lower.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace mf::dense {

void rank_k_ldlt_tiled(int origin, int dim, const std::vector<int>& active,
                       int rank, const double* left, const double* right,
                       double* packed) {
    if (rank == 0 || active.empty()) { return; }
    constexpr int MR = 6;
    constexpr int NR = 8;
    const int count = static_cast<int>(active.size());
    const int tile_count = (count + MR - 1) / MR;
    // OpenMP tasks must not throw across a task boundary. Workers record
    // nonfinite output; the caller throws after the implicit taskgroup joins.
    std::atomic<bool> nonfinite{false};

    const PackedLower lower{packed,origin};

#if defined(__AVX2__) && defined(__FMA__)
    // Update Rows rows and NR contiguous columns. The fixed row count lets the
    // compiler unroll the loops and keep all accumulators in registers. All
    // checks come before the first store, for the same reason.
    auto update_rows = [&]<int Rows>(double* const* target, const int* row, int col) {
        __m256d acc0[Rows], acc1[Rows];
        for (int r = 0; r < Rows; ++r) {
            acc0[r] = _mm256_loadu_pd(target[r]+col);
            acc1[r] = _mm256_loadu_pd(target[r]+col+4);
        }
        for (int p = 0; p < rank; ++p) {
            const std::size_t offset = static_cast<std::size_t>(p) * dim;
            const __m256d u0 = _mm256_loadu_pd(right+offset+col);
            const __m256d u1 = _mm256_loadu_pd(right+offset+col+4);
            for (int r = 0; r < Rows; ++r) {
                const __m256d multiplier = _mm256_set1_pd(left[offset+row[r]]);
                acc0[r] = _mm256_fnmadd_pd(multiplier,u0,acc0[r]);
                acc1[r] = _mm256_fnmadd_pd(multiplier,u1,acc1[r]);
            }
        }
        bool valid = true;
        for (int r = 0; r < Rows; ++r) { valid &= all_finite(acc0[r],acc1[r]); }
        if (!valid) { return false; }
        for (int r = 0; r < Rows; ++r) {
            _mm256_storeu_pd(target[r]+col,acc0[r]);
            _mm256_storeu_pd(target[r]+col+4,acc1[r]);
        }
        return true;
    };
#endif

    auto update_tile = [&](int tile) {
        const int first = tile * MR;
        const int row_count = std::min(MR, count - first);
        double* target[MR] = {};
        int row[MR] = {};
        for (int r = 0; r < row_count; ++r) {
            row[r] = active[first+r];
            target[r] = lower.row(row[r]);
        }

        int j = 0;
#if defined(__AVX2__) && defined(__FMA__)
        // Rectangular tiles are strictly below the diagonal: all MR rows
        // contain all NR columns. Rows may be scattered, but each contiguous
        // column run can be loaded without gathers.
        for (; j + NR <= first; ) {
            const int col = active[j];
            if (active[j+NR-1] != col+NR-1) {
                // A gap makes this one column ineligible for the vector path.
                for (int r = 0; r < row_count; ++r) {
                    double v = target[r][col];
                    for (int p = 0; p < rank; ++p) {
                        const std::size_t offset = static_cast<std::size_t>(p) * dim;
                        v -= left[offset + row[r]] * right[offset + col];
                    }
                    if (!all_finite(v)) { nonfinite.store(true,std::memory_order_relaxed); return; }
                    target[r][col] = v;
                }
                ++j;
                continue;
            }
            bool valid = true;
            switch (row_count) {
                case 1: valid = update_rows.template operator()<1>(target,row,col); break;
                case 2: valid = update_rows.template operator()<2>(target,row,col); break;
                case 3: valid = update_rows.template operator()<3>(target,row,col); break;
                case 4: valid = update_rows.template operator()<4>(target,row,col); break;
                case 5: valid = update_rows.template operator()<5>(target,row,col); break;
                case 6: valid = update_rows.template operator()<6>(target,row,col); break;
            }
            if (!valid) { nonfinite.store(true,std::memory_order_relaxed); return; }
            j += NR;
        }
#endif
        // Remaining off-diagonal columns (including irregular index holes).
        // A single right coefficient is reused across the current output rows.
        for (; j < first; ++j) {
            const int col = active[j];
            double values[MR];
            for (int r = 0; r < row_count; ++r) { values[r] = target[r][col]; }
            for (int p = 0; p < rank; ++p) {
                const std::size_t offset = static_cast<std::size_t>(p)*dim;
                const double u = right[offset+col];
                for (int r = 0; r < row_count; ++r) {
                    values[r] -= left[offset+row[r]] * u;
                }
            }
            for (int r = 0; r < row_count; ++r) {
                if (!all_finite(values[r])) { nonfinite.store(true,std::memory_order_relaxed); return; }
                target[r][col] = values[r];
            }
        }

        // Triangular diagonal tile; never touch the upper triangle or inactive
        // entries, even if a pending pivot was removed from the active set.
        for (int r = 0; r < row_count; ++r) {
            for (int colpos = first; colpos <= first+r; ++colpos) {
                const int col = active[colpos];
                double v = target[r][col];
                for (int p = 0; p < rank; ++p) {
                    const std::size_t offset = static_cast<std::size_t>(p)*dim;
                    v -= left[offset+row[r]] * right[offset+col];
                }
                if (!all_finite(v)) { nonfinite.store(true,std::memory_order_relaxed); return; }
                target[r][col] = v;
            }
        }
    };

#ifdef _OPENMP
    // Update tiles own disjoint packed rows. Only use intra-front tasks when
    // enough work is available to amortize scheduling; small fronts stay serial.
    if (omp_in_parallel() && omp_get_num_threads() > 1 &&
        static_cast<double>(count)*count*rank >= 5e7 && tile_count >= 8) {
        const int jobs = std::min(tile_count,4*omp_get_num_threads());
#pragma omp taskloop grainsize(1) shared(update_tile)
        for (int job = 0; job < jobs; ++job) {
            const int first = static_cast<int>(tile_count*std::sqrt(static_cast<double>(job)/jobs));
            const int last = static_cast<int>(tile_count*std::sqrt(static_cast<double>(job+1)/jobs));
            for (int tile = first; tile < last; ++tile) { update_tile(tile); }
        }
        if (nonfinite.load(std::memory_order_relaxed)) {
            throw std::runtime_error("Nonfinite LDLT Schur update");
        }
        return;
    }
#endif
    for (int tile = 0; tile < tile_count; ++tile) { update_tile(tile); }
    if (nonfinite.load(std::memory_order_relaxed)) {
        throw std::runtime_error("Nonfinite LDLT Schur update");
    }
}

} // namespace mf::dense
