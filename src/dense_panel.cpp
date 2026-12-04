/**
 * @file dense_panel.cpp
 * @brief Assembles and factorizes exact multifrontal pivot panels.
 *
 * A 4-by-4 transpose reads contribution rows contiguously and writes contiguous
 * CSC segments. Blocked POTRF handles the leading SPD block with task-parallel
 * rank updates above the small scalar base case. AVX2 TRSM holds
 * eight rows and four pivot columns in registers, reusing each previous factor
 * vector across four updates. The trailing Schur operation is implemented by
 * the existing dense kernels in the neighboring module. Grouped forward
 * substitution reuses CSC row lists without changing persistent factor storage.
 */
#include "dense_panel.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace mf::dense {

/**
 * Assemble all remaining pivot columns from one packed contribution traversal.
 *
 * The first pivot column was separated by extend-add. Thus packed origin maps
 * to local front index one. Full tiles transpose four packed rows into factor
 * columns; diagonal and boundary strips use the same scalar additions.
 */
template<bool Add>
static void transfer_packed_panel(int size, int width, double* const* columns, const double* packed, int origin) {
    // The first column is complete, and width-one fronts have no panel to add
    const int first=Add ? 1 : 0;
    if (width <= first) { return; }
    auto scalar_rows = [&](int begin, int last, int first_column) {
        for (int r = begin; r < last; ++r) {
            const std::size_t row = static_cast<std::size_t>(origin+r-first);
            const std::size_t base = row*(row+1)/2+origin;
            for (int j = first_column; j < width && j <= r; ++j) {
                if constexpr (Add) { columns[j][r-j] += packed[base+j-first]; }
                else { columns[j][r-j] = packed[base+j-first]; }
            }
        }
    };
    int r = first;
#if defined(__AVX2__) && defined(__FMA__)
    // The first three rows intersect the small leading triangular block
    scalar_rows(first,std::min(size,4),first);
    r = 4;
    auto tile = [&](int row, int column, int stored_columns) {
        const std::size_t a = static_cast<std::size_t>(origin+row-first);
        const __m256d x0 = _mm256_loadu_pd(packed+a*(a+1)/2+origin+column-first);
        const __m256d x1 = _mm256_loadu_pd(packed+(a+1)*(a+2)/2+origin+column-first);
        const __m256d x2 = _mm256_loadu_pd(packed+(a+2)*(a+3)/2+origin+column-first);
        const __m256d x3 = _mm256_loadu_pd(packed+(a+3)*(a+4)/2+origin+column-first);
        const __m256d t0 = _mm256_unpacklo_pd(x0,x1);
        const __m256d t1 = _mm256_unpackhi_pd(x0,x1);
        const __m256d t2 = _mm256_unpacklo_pd(x2,x3);
        const __m256d t3 = _mm256_unpackhi_pd(x2,x3);
        const __m256d values[] = {
            _mm256_permute2f128_pd(t0,t2,0x20),
            _mm256_permute2f128_pd(t1,t3,0x20),
            _mm256_permute2f128_pd(t0,t2,0x31),
            _mm256_permute2f128_pd(t1,t3,0x31)
        };
        for (int j = 0; j < stored_columns; ++j) {
            double* target = columns[column+j]+row-column-j;
            if constexpr (Add) { _mm256_storeu_pd(target,_mm256_add_pd(_mm256_loadu_pd(target),values[j])); }
            else { _mm256_storeu_pd(target,values[j]); }
        }
    };
    for (; r+4 <= size; r += 4) {
        int j = first;
        if constexpr (Add) {
        if (width >= 4) {
            // Store columns 1..3; column four is read but handled by the next
            // block/diagonal strip. All four source entries exist for row>=4.
            tile(r,1,3);
            j = 4;
            for (; j+4 <= width && j+3 <= r; j += 4) { tile(r,j,4); }
        }
        } else {
            for (; j+4<=width && j+3<=r; j+=4) { tile(r,j,4); }
        }
        scalar_rows(r,r+4,j);
    }
#endif
    // Portable path and incomplete output-row tiles retain scalar addressing
    scalar_rows(r,size,first);
}

void add_packed_panel(int size,int width,double* const* columns,const double* packed,int origin) {
    transfer_packed_panel<true>(size,width,columns,packed,origin);
}
void extract_packed_panel(int size,int width,double* const* columns,const double* packed,int origin) {
    transfer_packed_panel<false>(size,width,columns,packed,origin);
}

/**
 * Compute L11=chol(F11) in the leading block of the scalar CSC columns.
 *
 * The small POTRF base case preserves ascending correction order, normalizes
 * only leading-block entries, and publishes reciprocal diagonals for TRSM.
 * No pivot replacement or diagonal shift is introduced on an SPD failure.
 */
// Signed rectangular solve: J multiplies the leading coefficients,
// while inverse holds sign(D)/sqrt(abs(D)). Restore W after the solve.
template<bool Signed>
static void solve_normalized_suffix(int size,int width,double* const* columns,
                                    const double* inverse,const double* signs) {
    if constexpr (Signed) {
        for (int j=0;j<width;++j) {
            if (signs[j]<0.0) {
                for (int r=j+1;r<width;++r) { columns[j][r-j]=-columns[j][r-j]; }
            }
        }
    }
    solve_panel(size,width,columns,inverse);
    if constexpr (Signed) {
        for (int j=0;j<width;++j) {
            if (signs[j]<0.0) {
                for (int r=j+1;r<width;++r) { columns[j][r-j]=-columns[j][r-j]; }
            }
        }
    }
}

template<bool Signed>
static inline double signed_coefficient(double x,const double* signs,int p) {
    if constexpr (Signed) { return signs[p]*x; }
    else { return x; }
}

template<bool Signed>
static int factor_pivot_block_base(int width,double* const* columns,double* inverse,double& minimum,
                                   double* diagonal_values,double* signs,double rank_tolerance) {
    minimum=std::numeric_limits<double>::infinity();
    for (int j=0;j<width;++j) {
        double diagonal=columns[j][0];
        for (int p=0;p<j;++p) {
            const double x=columns[p][j-p];
            diagonal-=signed_coefficient<Signed>(x,signs,p)*x;
        }
        if constexpr (Signed) {
            if (!std::isfinite(diagonal) || !(std::abs(diagonal)>rank_tolerance)) { return j; }
            diagonal_values[j]=diagonal;
            signs[j]=diagonal>0.0 ? 1.0 : -1.0;
            minimum=std::min(minimum,std::abs(diagonal));
            columns[j][0]=std::sqrt(std::abs(diagonal));
            inverse[j]=signs[j]/columns[j][0];
        } else {
            if (!(diagonal>0.0) || !std::isfinite(diagonal)) { return j; }
            minimum=std::min(minimum,diagonal);
            columns[j][0]=std::sqrt(diagonal);
            inverse[j]=1.0/columns[j][0];
        }
        for (int r=j+1;r<width;++r) {
            double value=columns[j][r-j];
            for (int p=0;p<j;++p) {
                value-=columns[p][r-p]*signed_coefficient<Signed>(columns[p][j-p],signs,p);
            }
            columns[j][r-j]=value*inverse[j];
            if constexpr (Signed) {
                if (!std::isfinite(columns[j][r-j])) { return j; }
            }
        }
    }
    return -1;
}

// Finish only the not-yet-normalized rows of a successful pivot prefix.
// Rows below the failure within its diagonal block are already normalized.
static void finish_signed_prefix(int size,int prefix,int first_row,double* const* columns,
                                 const double* inverse,const double* signs) {
    for (int j=0;j<prefix;++j) {
        for (int r=first_row;r<size;++r) {
            double value=columns[j][r-j];
            for (int p=0;p<j;++p) {
                value-=columns[p][r-p]*signed_coefficient<true>(columns[p][j-p],signs,p);
            }
            columns[j][r-j]=value*inverse[j];
        }
    }
}

template<bool Signed>
static int factor_pivot_block_impl(int width,double* const* columns,double* inverse,double& minimum,
                                   double* diagonal_values,double* signs,double rank_tolerance,
                                   bool recover_prefix=false) {
    // Small pivots need neither additional panels nor task scheduling
    constexpr int block_size = 32;
    if (width <= block_size) { return factor_pivot_block_base<Signed>(width,columns,inverse,minimum,diagonal_values,signs,rank_tolerance); }
    minimum = std::numeric_limits<double>::infinity();
    for (int first = 0; first < width; first += block_size) {
        const int count = std::min(block_size, width-first);
        const int end   = first + count;

        // Factor the already updated diagonal panel, then solve its leading
        // rectangular rows. Previous panels have applied all their corrections.
        double panel_minimum;
        const int bad = factor_pivot_block_base<Signed>(count,columns+first,inverse+first,panel_minimum,
            Signed ? diagonal_values+first : nullptr,Signed ? signs+first : nullptr,rank_tolerance);
        minimum = std::min(minimum, panel_minimum);
        if (bad != -1) {
            if constexpr (Signed) {
                if (recover_prefix && bad>0) {
                    // Earlier full blocks were solved through width. In the
                    // failed block only columns [0,bad) are valid, through count.
                    finish_signed_prefix(width-first,bad,count,columns+first,
                                         inverse+first,signs+first);
                }
            }
            return first+bad;
        }
        solve_normalized_suffix<Signed>(width-first,count,columns+first,inverse+first,Signed ? signs+first : nullptr);

        // Each output column owns a disjoint lower-triangle range. Pivot
        // columns and coefficients are immutable throughout this rank update.
        auto update_column = [&](int c) {
            int r = c;
#if defined(__AVX2__) && defined(__FMA__)
            for (; r+4 <= width; r += 4) {
                __m256d values = _mm256_loadu_pd(columns[c]+r-c);
                for (int p = first; p < end; ++p) {
                    values = _mm256_fnmadd_pd(
                        _mm256_loadu_pd(columns[p]+r-p),
                        _mm256_set1_pd(signed_coefficient<Signed>(columns[p][c-p],signs,p)),
                        values
                    );
                }
                _mm256_storeu_pd(columns[c]+r-c, values);
            }
#endif
            for (; r < width; ++r) {
                double value = columns[c][r-c];
                for (int p = first; p < end; ++p) { value -= columns[p][r-p]*signed_coefficient<Signed>(columns[p][c-p],signs,p); }
                columns[c][r-c] = value;
            }
        };
#ifdef _OPENMP
        // At least eight column tasks amortize creation and completion costs.
        // Taskloop retains this panel's stack state until every task finishes.
        if (width-end >= 64 && omp_in_parallel() && omp_get_num_threads() > 1) {
#pragma omp taskloop grainsize(8) shared(update_column)
            for (int c = end; c < width; ++c) { update_column(c); }
            continue;
        }
#endif
        for (int c = end; c < width; ++c) { update_column(c); }
    }
    return -1;
}

int factor_pivot_block(int width,double* const* columns,double* inverse,double& minimum) {
    return factor_pivot_block_impl<false>(width,columns,inverse,minimum,nullptr,nullptr,0.0);
}

/**
 * Compute L21=F21*inv(L11^T) after the leading block has been factorized.
 *
 * Four target columns and eight right-hand sides stay in AVX2 registers while
 * each previous factor vector is reused four times. Local triangular coupling
 * follows the same ascending column order as the scalar reference. A scalar
 * path covers portable builds and incomplete row/column tiles.
 */
void solve_panel(int size, int width, double* const* columns, const double* inverse) {
    auto scalar_rows = [&](int first_row, int last_row, int first_column, int last_column) {
        for (int j = first_column; j < last_column; ++j) {
            for (int r = first_row; r < last_row; ++r) {
                double value = columns[j][r-j];
                for (int p = 0; p < j; ++p) { value -= columns[p][r-p]*columns[p][j-p]; }
                columns[j][r-j] = value*inverse[j];
            }
        }
    };
    int j = 0;
#if defined(__AVX2__) && defined(__FMA__)
    // Four output columns share each previous eight-row factor vector
    for (; j+4 <= width; j += 4) {
        const __m256d inv0 = _mm256_set1_pd(inverse[j]);
        const __m256d inv1 = _mm256_set1_pd(inverse[j+1]);
        const __m256d inv2 = _mm256_set1_pd(inverse[j+2]);
        const __m256d inv3 = _mm256_set1_pd(inverse[j+3]);
        int r = width;
        for (; r+8 <= size; r += 8) {
            __m256d x00 = _mm256_loadu_pd(columns[j]+r-j);
            __m256d x01 = _mm256_loadu_pd(columns[j]+r-j+4);
            __m256d x10 = _mm256_loadu_pd(columns[j+1]+r-j-1);
            __m256d x11 = _mm256_loadu_pd(columns[j+1]+r-j+3);
            __m256d x20 = _mm256_loadu_pd(columns[j+2]+r-j-2);
            __m256d x21 = _mm256_loadu_pd(columns[j+2]+r-j+2);
            __m256d x30 = _mm256_loadu_pd(columns[j+3]+r-j-3);
            __m256d x31 = _mm256_loadu_pd(columns[j+3]+r-j+1);
            for (int p = 0; p < j; ++p) {
                const __m256d b0 = _mm256_loadu_pd(columns[p]+r-p);
                const __m256d b1 = _mm256_loadu_pd(columns[p]+r-p+4);
                __m256d a = _mm256_set1_pd(columns[p][j-p]);
                x00 = _mm256_fnmadd_pd(b0,a,x00); x01 = _mm256_fnmadd_pd(b1,a,x01);
                a = _mm256_set1_pd(columns[p][j+1-p]);
                x10 = _mm256_fnmadd_pd(b0,a,x10); x11 = _mm256_fnmadd_pd(b1,a,x11);
                a = _mm256_set1_pd(columns[p][j+2-p]);
                x20 = _mm256_fnmadd_pd(b0,a,x20); x21 = _mm256_fnmadd_pd(b1,a,x21);
                a = _mm256_set1_pd(columns[p][j+3-p]);
                x30 = _mm256_fnmadd_pd(b0,a,x30); x31 = _mm256_fnmadd_pd(b1,a,x31);
            }
            // Load local coefficients only after the previous-panel loop. This
            // keeps its eight accumulators and source vectors within AVX2's
            // register budget instead of keeping six extra broadcasts alive.
            // Solve the local triangular 4-by-4 coupling in the same p order
            x00 = _mm256_mul_pd(x00,inv0); x01 = _mm256_mul_pd(x01,inv0);
            __m256d coupling = _mm256_set1_pd(columns[j][1]);
            x10 = _mm256_mul_pd(_mm256_fnmadd_pd(x00,coupling,x10),inv1);
            x11 = _mm256_mul_pd(_mm256_fnmadd_pd(x01,coupling,x11),inv1);
            coupling = _mm256_set1_pd(columns[j][2]);
            x20 = _mm256_fnmadd_pd(x00,coupling,x20); x21 = _mm256_fnmadd_pd(x01,coupling,x21);
            coupling = _mm256_set1_pd(columns[j+1][1]);
            x20 = _mm256_mul_pd(_mm256_fnmadd_pd(x10,coupling,x20),inv2);
            x21 = _mm256_mul_pd(_mm256_fnmadd_pd(x11,coupling,x21),inv2);
            coupling = _mm256_set1_pd(columns[j][3]);
            x30 = _mm256_fnmadd_pd(x00,coupling,x30); x31 = _mm256_fnmadd_pd(x01,coupling,x31);
            coupling = _mm256_set1_pd(columns[j+1][2]);
            x30 = _mm256_fnmadd_pd(x10,coupling,x30); x31 = _mm256_fnmadd_pd(x11,coupling,x31);
            coupling = _mm256_set1_pd(columns[j+2][1]);
            x30 = _mm256_mul_pd(_mm256_fnmadd_pd(x20,coupling,x30),inv3);
            x31 = _mm256_mul_pd(_mm256_fnmadd_pd(x21,coupling,x31),inv3);
            _mm256_storeu_pd(columns[j]+r-j,x00);     _mm256_storeu_pd(columns[j]+r-j+4,x01);
            _mm256_storeu_pd(columns[j+1]+r-j-1,x10); _mm256_storeu_pd(columns[j+1]+r-j+3,x11);
            _mm256_storeu_pd(columns[j+2]+r-j-2,x20); _mm256_storeu_pd(columns[j+2]+r-j+2,x21);
            _mm256_storeu_pd(columns[j+3]+r-j-3,x30); _mm256_storeu_pd(columns[j+3]+r-j+1,x31);
        }
        scalar_rows(r,size,j,j+4);
    }
#endif
    // Scalar remainder also implements the complete portable triangular solve
    scalar_rows(width,size,j,width);
}

// Signed square-root LDLT: factor the leading block in normalized form,
// then reuse the existing rectangular solve with signed coefficients.
bool factor_normalized_panel(int size,int width,double* const* columns,double* inverse,
                             double* diagonal,double* signs,double rank_tolerance) {
    double minimum;
    if (factor_pivot_block_impl<true>(width,columns,inverse,minimum,diagonal,signs,rank_tolerance)!=-1) {
        return false;
    }
    solve_normalized_suffix<true>(size,width,columns,inverse,signs);
    // Catch nonfinite rectangular entries before speculative commit.
    return true;
}

// A failed speculative diagonal block need not discard its complete prefix.
// The original width separates rows already solved from the raw outer suffix.
// Caller must still validate each full column against its pivot threshold.
int factor_normalized_panel_prefix(int size,int width,double* const* columns,double* inverse,
                                   double* diagonal,double* signs,double rank_tolerance) {
    double minimum;
    const int bad=factor_pivot_block_impl<true>(width,columns,inverse,minimum,diagonal,signs,
                                               rank_tolerance,true);
    if (bad==-1) {
        solve_normalized_suffix<true>(size,width,columns,inverse,signs);
        return width;
    }
    if (bad>0) {
        finish_signed_prefix(size,bad,width,columns,inverse,signs);
    }
    return bad;
}

/**
 * Solve a consecutive CSC pivot group and update its shared ancestor rows.
 *
 * Column j contains size-j entries matching rows[j..size). The first width
 * rows form the leading triangular system. Each remaining RHS entry is held
 * in registers across all columns, preserving ascending pivot order while
 * reducing repeated index loads and RHS traffic. At most eight columns are
 * read concurrently so ordinary hardware prefetching can follow their streams.
 *
 * A non-null rhs supplies late pivot additions for task-private work buffers;
 * otherwise work already includes the original RHS. Rows are sorted and unique,
 * and width lies in [1,8]. No factor or index storage is modified.
 */
template<bool Separate>
static void forward_panel_impl(int size,int width,const int* rows,const double* const* columns,
                               double* work,const double* rhs,int first_pivot,const double* diagonal) {
    constexpr int shift=Separate ? 1 : 0;
    auto row_id=[&](int r) {
        if constexpr (Separate) { return r==0 ? first_pivot : rows[r-1]; }
        else { return rows[r]; }
    };
    double pivots[8];
    // Private buffers add b_j only after preceding descendants have accumulated
    for (int j = 0; j < width; ++j) {
        const int node=row_id(j);
        if (rhs) { work[node] += rhs[node]; }
        work[node] /= Separate ? diagonal[j] : columns[j][0];
        pivots[j] = work[node];
        for (int r = j + 1; r < width; ++r) { work[row_id(r)] -= columns[j][r-j-shift] * pivots[j]; }
    }
    int r = width;
#if defined(__AVX2__) && defined(__FMA__)
    // Every row is distinct. Gather/scatter once per eight rows, rather than
    // once per column, retaining ascending subtraction order for every entry.
    for (; r + 8 <= size; r += 8) {
        const bool contiguous = row_id(r+7) - row_id(r) == 7;
        __m256d y0, y1;
        if (contiguous) {
            y0 = _mm256_loadu_pd(work + row_id(r));
            y1 = _mm256_loadu_pd(work + row_id(r) + 4);
        } else {
            const __m128i i0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows + r - shift));
            const __m128i i1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows + r + 4 - shift));
            y0 = _mm256_i32gather_pd(work, i0, 8);
            y1 = _mm256_i32gather_pd(work, i1, 8);
        }
        for (int j = 0; j < width; ++j) {
            const __m256d x = _mm256_set1_pd(pivots[j]);
            y0 = _mm256_fnmadd_pd(_mm256_loadu_pd(columns[j] + r - j - shift), x, y0);
            y1 = _mm256_fnmadd_pd(_mm256_loadu_pd(columns[j] + r - j + 4 - shift), x, y1);
        }
        if (contiguous) {
            _mm256_storeu_pd(work + row_id(r), y0);
            _mm256_storeu_pd(work + row_id(r) + 4, y1);
        } else {
            alignas(32) double result[8];
            _mm256_store_pd(result, y0);
            _mm256_store_pd(result + 4, y1);
            for (int i = 0; i < 8; ++i) { work[row_id(r+i)] = result[i]; }
        }
    }
#endif
    // Portable implementation and incomplete row tiles use the same p order
    for (; r < size; ++r) {
        double value = work[row_id(r)];
        for (int j = 0; j < width; ++j) { value -= columns[j][r-j-shift] * pivots[j]; }
        work[row_id(r)] = value;
    }
}

void forward_panel(int size,int width,const int* rows,const double* const* columns,
                   double* work,const double* rhs) {
    forward_panel_impl<false>(size,width,rows,columns,work,rhs,-1,nullptr);
}
void forward_normalized_panel(int size,int width,int first_pivot,const int* rows,
                              const double* const* columns,const double* diagonal,double* work) {
    forward_panel_impl<true>(size,width,rows,columns,work,nullptr,first_pivot,diagonal);
}

} // namespace mf::dense
