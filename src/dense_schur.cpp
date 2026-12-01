/**
 * @file dense_schur.cpp
 * @brief Implements alternative raw AVX2 Schur kernels for scalar multifrontal updates.
 *
 * All kernels subtract the same sum of outer products in row-packed lower
 * storage. The wide kernel increases independent FMA chains; the packed kernels
 * reorganize factor suffixes into aligned panels before updating the front.
 * Packing is performed on every call using caller-owned reusable scratch.
 * Neither variant changes pivots, fronts or the numerical factor representation.
 */
#include "dense.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace mf::dense {

template<bool Checked>
static void rank_k_subtract_packed6_impl(
    int                  n,
    int                  k,
    const double* const* columns,
    double*              packed,
    int                  origin,
    std::vector<double>& scratch,
    const double* signs
) {
    auto fallback = [&] {
        if constexpr (!Checked) {
            rank_k_subtract(n,k,columns,packed,origin);
        } else {
            for (int r=0;r<n;++r) {
                const auto row=static_cast<std::size_t>(origin+r);
                double* target=packed+row*(row+1)/2+origin;
                for (int c=0;c<=r;++c) {
                    double value=target[c];
                    for (int p=0;p<k;++p) {
                        value-=(signs ? signs[p]*columns[p][r] : columns[p][r])*columns[p][c];
                    }
                    if (!std::isfinite(value)) { throw std::runtime_error("Nonfinite normalized Schur update"); }
                    target[c]=value;
                }
            }
        }
    };
    // Preserve short calls and the portable implementation without panel construction
#if !defined(__AVX2__) || !defined(__FMA__)
    (void)scratch;
    fallback();
#else
    if (n < 64 || k <= 1) {
        fallback();
        return;
    }

    // Reserve one aligned workspace for both panel layouts, rounding the B start to 64 bytes
    const std::size_t a_count  = (static_cast<std::size_t>(n) + 5) / 6;
    const std::size_t b_count  = (static_cast<std::size_t>(n) + 7) / 8;
    const std::size_t a_stride = static_cast<std::size_t>(k) * 6;
    const std::size_t b_stride = static_cast<std::size_t>(k) * 8;
    const std::size_t a_size   = (a_count * a_stride + 7) / 8 * 8;
    scratch.resize(a_size + b_count * b_stride + 8);
    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(scratch.data());
    double* a_data = scratch.data() + ((64 - (address & 63)) & 63) / sizeof(double);
    double* b_data = a_data + a_size;

    // Pack A and B in the exact rank-major layout consumed by the microkernel
    for (std::size_t panel = 0; panel < a_count; ++panel) {
        const int base  = static_cast<int>(panel * 6);
        const int count = std::min(6, n - base);
        for (int p = 0; p < k; ++p) {
            double* target=a_data+panel*a_stride+p*6;
            if constexpr (Checked) {
                if (signs && signs[p]<0.0) {
                    for (int r=0;r<count;++r) { target[r]=-columns[p][base+r]; }
                } else { std::copy_n(columns[p]+base,count,target); }
            } else { std::copy_n(columns[p]+base,count,target); }
        }
    }
    for (std::size_t panel = 0; panel < b_count; ++panel) {
        const int base  = static_cast<int>(panel * 8);
        const int count = std::min(8, n - base);
        for (int p = 0; p < k; ++p) {
            double* target = b_data + panel * b_stride + p * 8;
            if (count == 8) {
                _mm256_store_pd(target, _mm256_loadu_pd(columns[p] + base));
                _mm256_store_pd(target + 4, _mm256_loadu_pd(columns[p] + base + 4));
            } else {
                std::copy_n(columns[p] + base, count, target);
            }
        }
    }

    // Accumulate six packed output rows with twelve independent vector FMA chains
    std::atomic<bool> invalid{false};
    auto update_range = [&](int tile,int first_col,int end_col,bool finish_tail) {
        const int i = tile * 6;
        int j = first_col;
        if (i + 6 <= n) {
            double* target[6];
            for (int r = 0; r < 6; ++r) {
                const std::size_t row = static_cast<std::size_t>(origin + i + r);
                target[r] = packed + row * (row + 1) / 2 + origin;
            }
            const double* a_panel = a_data + static_cast<std::size_t>(i / 6) * a_stride;
            for (; j + 8 <= i && j < end_col; j += 8) {
                __m256d c00 = _mm256_loadu_pd(target[0] + j + 0);
                __m256d c01 = _mm256_loadu_pd(target[0] + j + 4);
                __m256d c10 = _mm256_loadu_pd(target[1] + j + 0);
                __m256d c11 = _mm256_loadu_pd(target[1] + j + 4);
                __m256d c20 = _mm256_loadu_pd(target[2] + j + 0);
                __m256d c21 = _mm256_loadu_pd(target[2] + j + 4);
                __m256d c30 = _mm256_loadu_pd(target[3] + j + 0);
                __m256d c31 = _mm256_loadu_pd(target[3] + j + 4);
                __m256d c40 = _mm256_loadu_pd(target[4] + j + 0);
                __m256d c41 = _mm256_loadu_pd(target[4] + j + 4);
                __m256d c50 = _mm256_loadu_pd(target[5] + j + 0);
                __m256d c51 = _mm256_loadu_pd(target[5] + j + 4);
                const double* a = a_panel;
                const double* b = b_data + static_cast<std::size_t>(j / 8) * b_stride;
                for (int p = 0; p < k; ++p) {
                    const __m256d b0 = _mm256_load_pd(b);
                    const __m256d b1 = _mm256_load_pd(b + 4);
                    __m256d scale;
                    scale = _mm256_set1_pd(a[0]);
                    c00 = _mm256_fnmadd_pd(scale, b0, c00);
                    c01 = _mm256_fnmadd_pd(scale, b1, c01);
                    scale = _mm256_set1_pd(a[1]);
                    c10 = _mm256_fnmadd_pd(scale, b0, c10);
                    c11 = _mm256_fnmadd_pd(scale, b1, c11);
                    scale = _mm256_set1_pd(a[2]);
                    c20 = _mm256_fnmadd_pd(scale, b0, c20);
                    c21 = _mm256_fnmadd_pd(scale, b1, c21);
                    scale = _mm256_set1_pd(a[3]);
                    c30 = _mm256_fnmadd_pd(scale, b0, c30);
                    c31 = _mm256_fnmadd_pd(scale, b1, c31);
                    scale = _mm256_set1_pd(a[4]);
                    c40 = _mm256_fnmadd_pd(scale, b0, c40);
                    c41 = _mm256_fnmadd_pd(scale, b1, c41);
                    scale = _mm256_set1_pd(a[5]);
                    c50 = _mm256_fnmadd_pd(scale, b0, c50);
                    c51 = _mm256_fnmadd_pd(scale, b1, c51);
                    a += 6;
                    b += 8;
                }
                if constexpr (Checked) {
                    const auto signbit=_mm256_set1_pd(-0.0);
                    const auto limit=_mm256_set1_pd(std::numeric_limits<double>::max());
                    auto finite=[&](__m256d x) {
                        return _mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(signbit,x),limit,_CMP_LE_OQ))==15;
                    };
                    if (!(finite(c00)&&finite(c01)&&finite(c10)&&finite(c11)&&
                          finite(c20)&&finite(c21)&&finite(c30)&&finite(c31)&&
                          finite(c40)&&finite(c41)&&finite(c50)&&finite(c51))) {
                        invalid.store(true,std::memory_order_relaxed);
                        return;
                    }
                }
                _mm256_storeu_pd(target[0] + j + 0, c00);
                _mm256_storeu_pd(target[0] + j + 4, c01);
                _mm256_storeu_pd(target[1] + j + 0, c10);
                _mm256_storeu_pd(target[1] + j + 4, c11);
                _mm256_storeu_pd(target[2] + j + 0, c20);
                _mm256_storeu_pd(target[2] + j + 4, c21);
                _mm256_storeu_pd(target[3] + j + 0, c30);
                _mm256_storeu_pd(target[3] + j + 4, c31);
                _mm256_storeu_pd(target[4] + j + 0, c40);
                _mm256_storeu_pd(target[4] + j + 4, c41);
                _mm256_storeu_pd(target[5] + j + 0, c50);
                _mm256_storeu_pd(target[5] + j + 4, c51);
            }
        }

        if (!finish_tail) { return; }
        // Complete diagonal bands and incomplete row panels using the original suffixes
        for (int r = i; r < i + 6 && r < n; ++r) {
            const std::size_t row = static_cast<std::size_t>(origin + r);
            double* target = packed + row * (row + 1) / 2 + origin;
            for (int c = j; c <= r; ++c) {
                double value = target[c];
                for (int p=0;p<k;++p) {
                    double x=columns[p][r];
                    if constexpr (Checked) { if (signs) { x*=signs[p]; } }
                    value-=x*columns[p][c];
                }
                if constexpr (Checked) {
                    if (!std::isfinite(value)) { invalid.store(true,std::memory_order_relaxed); return; }
                }
                target[c]=value;
            }
        }
    };

    auto update_rows = [&](int tile) { update_range(tile,0,n,true); };

    // Use the factorization's existing team. The implicit taskgroup retains the
    // panel workspace until every disjoint row tile has completed.
    const int tiles = (n + 5) / 6;
#ifdef _OPENMP
    if (omp_in_parallel() && omp_get_num_threads() > 1 && static_cast<double>(n) * n * k >= 5e7) {
        // Row work grows linearly down the triangle. Square-root boundaries
        // assign approximately equal areas instead of equal row counts, while
        // keeping each task large enough to amortize scheduling overhead.
        const int jobs = std::min(tiles, 4 * omp_get_num_threads());
#pragma omp taskloop grainsize(1) shared(update_rows)
        for (int job = 0; job < jobs; ++job) {
            const int first = static_cast<int>(tiles * std::sqrt(static_cast<double>(job) / jobs));
            const int last  = static_cast<int>(tiles * std::sqrt(static_cast<double>(job + 1) / jobs));
            for (int tile = first; tile < last; ++tile) { update_rows(tile); }
        }
    } else
#endif
    {
        if (n >= 1024 && k >= 16) {
            // Reuse a B stripe over 96 output rows before moving across the
            // triangle. Keep complete rank accumulation in the original 6x8
            // microkernel. Limit the B stripe to about 128 KiB; the A stripe
            // and output tile also need room in the private L2.
            constexpr int row_tiles = 16;
            const int col_block = std::clamp((16384/k)/8*8,64,256);
            const int full_tiles = n/6;
            for (int first=0; first<full_tiles; first+=row_tiles) {
                const int last=std::min(first+row_tiles,full_tiles);
                const int max_col=((last-1)*6/8)*8;
                for (int c=0; c<max_col; c+=col_block) {
                    const int end=std::min(c+col_block,max_col);
                    for (int tile=first; tile<last; ++tile) {
                        if (c+8<=tile*6) {
                            update_range(tile,c,end,false);
                        }
                    }
                }
                // The diagonal band remains in original column order and
                // is handled exactly once, including tiles with no full block.
                for (int tile=first; tile<last; ++tile) {
                    const int tail=(tile*6/8)*8;
                    update_range(tile,tail,tail,true);
                }
            }
            if (full_tiles<tiles) { update_rows(full_tiles); }
        } else {
            for (int tile = 0; tile < tiles; ++tile) { update_rows(tile); }
        }
    }

    if constexpr (Checked) {
        if (invalid.load(std::memory_order_relaxed)) { throw std::runtime_error("Nonfinite normalized Schur update"); }
    }
#endif
}

void rank_k_subtract_packed6(int n,int k,const double* const* columns,double* packed,int origin,std::vector<double>& scratch) {
    rank_k_subtract_packed6_impl<false>(n,k,columns,packed,origin,scratch,nullptr);
}
void rank_k_subtract_normalized(int n,int k,const double* const* columns,double* packed,int origin,std::vector<double>& scratch,const double* signs) {
    rank_k_subtract_packed6_impl<true>(n,k,columns,packed,origin,scratch,signs);
}

} // namespace mf::dense
