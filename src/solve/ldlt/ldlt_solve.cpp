#include "femf/ldlt_factor.h"
#include "kernel/blas1/axpy_indexed.h"
#include "kernel/blas1/dot_indexed.h"
#include "kernel/blas2/trsv_panel.h"
#include "math/pivot_root.h"
#include "solve/engine/pivoted_solve.h"
#include "solve/engine/solve_engine.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mf {

/**
 * Solve with the factors and check the original equations.
 *
 * Variables without a pivot are set to zero, so a consistent singular system
 * gives one basic solution. An incompatible right-hand side is an error.
 */
std::vector<double> LDLTFactor::solve(const std::vector<double>& rhs) const {
    if (!ready || !matrix) { throw std::runtime_error("Pivot factors are not ready"); }
    std::vector<double> result(matrix->n);
    SolveWorkspace workspace;
    solve(rhs, result, workspace);
    return result;
}

void LDLTFactor::solve(std::span<const double> rhs, std::span<double> x, SolveWorkspace& workspace) const {
    const auto size = matrix ? static_cast<std::size_t>(matrix->n) : 0;
    if (!ready || !matrix || rhs.size() != size || x.size() != size) {
        throw std::runtime_error("Pivot factors are not ready or RHS dimension is invalid");
    }
    auto& y = workspace.y;
    engine::scale_rhs(rhs, scale, y);
    std::fill(x.begin(), x.end(), 0.0);
    const auto forward_range=[&](std::size_t begin,std::size_t end,double* work) {
        for (std::size_t bi=begin;bi<end;++bi) {
            const auto& block=pivots[bi];
            if (block.normalized) {
                if (block.d.size==1) {
                    // Dense panels share overlapping row-ID suffixes. Use
                    // exactly the same grouped SIMD substitution as LLT,
                    // without building a new row map or copying W columns.
                    constexpr int limit=8;
                    int width=1;
                    while (width<limit && bi+width<end) {
                        const auto& prev=pivots[bi+width-1];
                        const auto& next=pivots[bi+width];
                        if (!next.normalized || next.d.size!=1 || prev.lower_count==0 ||
                            next.lower_count+1!=prev.lower_count ||
                            next.lower_begin!=prev.lower_begin+1 ||
                            next.rows[0]!=lower_rows[prev.lower_begin]) { break; }
                        ++width;
                    }
                    if (width>1) {
                        const double* columns[limit];
                        double diagonal[limit];
                        for (int j=0;j<width;++j) {
                            const auto& item=pivots[bi+j];
                            columns[j]=lower_values.data()+item.value_begin;
                            diagonal[j]=std::sqrt(std::abs(item.d(0,0)));
                        }
                        kernel::trsv_panel({columns,static_cast<int>(block.lower_count),width},
                            diagonal,block.rows[0],lower_rows.data()+block.lower_begin,work);
                        bi+=width-1;
                        continue;
                    }
                    const double root=std::sqrt(std::abs(block.d(0,0)));
                    work[block.rows[0]]/=root;
                    kernel::axpy_indexed(static_cast<int>(block.lower_count),-work[block.rows[0]],
                        lower_values.data()+block.value_begin,
                        lower_rows.data()+block.lower_begin,work);
                } else {
                    const auto root=pivot_root(block.d);
                    if (!root) { throw std::runtime_error("Invalid normalized pivot block"); }
                    const auto [a,b]=root->solve(work[block.rows[0]],work[block.rows[1]]);
                    work[block.rows[0]]=a;
                    work[block.rows[1]]=b;
                    for (std::size_t p=0;p<block.lower_count;++p) {
                        const auto i=block.value_begin+2*p;
                        work[lower_rows[block.lower_begin+p]]-=
                            lower_values[i]*a+lower_values[i+1]*b;
                    }
                }
                continue;
            }
            const double a = work[block.rows[0]];
            if (block.d.size == 1) {
                kernel::axpy_indexed(static_cast<int>(block.lower_count),-a,
                    lower_values.data()+block.value_begin,
                    lower_rows.data()+block.lower_begin,work);
            } else {
                const double b = work[block.rows[1]];
                for (std::size_t p = 0; p < block.lower_count; ++p) {
                    const auto v = block.value_begin + 2 * p;
                    work[lower_rows[block.lower_begin + p]] -=
                        lower_values[v] * a + lower_values[v + 1] * b;
                }
            }
        }
    };
    const auto backward_range=[&](std::size_t begin,std::size_t end) {
        for (std::size_t bi=end;bi>begin;) {
            const auto& block=pivots[--bi];
            double a = y[block.rows[0]];
            double b = block.d.size == 2 ? y[block.rows[1]] : 0.0;
            if (block.normalized) {
                if (block.d.size==1) {
                    const double root=std::sqrt(std::abs(block.d(0,0)));
                    const double signed_rhs=block.d(0,0)>0.0 ? a : -a;
                    x[block.rows[0]]=(signed_rhs-kernel::dot_indexed(static_cast<int>(block.lower_count),
                        lower_values.data()+block.value_begin,
                        lower_rows.data()+block.lower_begin,x.data()))/root;
                } else {
                    const auto root=pivot_root(block.d);
                    if (!root) { throw std::runtime_error("Invalid normalized pivot block"); }
                    a*=root->signs[0];
                    b*=root->signs[1];
                    for (std::size_t p=0;p<block.lower_count;++p) {
                        const auto i=block.value_begin+2*p;
                        const double tail=x[lower_rows[block.lower_begin+p]];
                        a-=lower_values[i]*tail;
                        b-=lower_values[i+1]*tail;
                    }
                    const auto [x0,x1]=root->solve_transposed(a,b);
                    x[block.rows[0]]=x0;
                    x[block.rows[1]]=x1;
                }
                continue;
            }
            if (block.d.size == 1) {
                a /= block.d(0,0);
                for (std::size_t p = 0; p < block.lower_count; ++p) {
                    a -= lower_values[block.value_begin + p] *
                         x[lower_rows[block.lower_begin + p]];
                }
            } else {
                const auto [first,second] = block.d.inverse().solve(a,b);
                a = first;
                b = second;
                for (std::size_t p = 0; p < block.lower_count; ++p) {
                    const auto v = block.value_begin + 2 * p;
                    const double tail = x[lower_rows[block.lower_begin + p]];
                    a -= lower_values[v] * tail;
                    b -= lower_values[v + 1] * tail;
                }
            }
            x[block.rows[0]] = a;
            if (block.d.size == 2) { x[block.rows[1]] = b; }
        }
    };
    const auto rows=[&](std::size_t i,auto visit) {
        const auto& block=pivots[i];
        for (int j=0;j<block.d.size;++j) { visit(block.rows[j]); }
    };
    if (!engine::execute_solve(solve_plan,threads,y,workspace,rows,forward_range,backward_range)) {
        forward_range(0,pivots.size(),y.data());
        backward_range(0,pivots.size());
    }
    for (int i = 0; i < matrix->n; ++i) { x[i] *= scale[i]; }
    engine::check_solution(*matrix, x, rhs, rank, rank_tolerance, workspace);
}

} // namespace mf
