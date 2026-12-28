/**
 * @file pivot_factor.cpp
 * @brief Implements dynamic multifrontal threshold-pivoted LDLT and LU.
 *
 * Original entries belong to the front at min(row,column). Child Schur blocks
 * carry both update variables and delayed fully summed rows/columns. A pivot
 * may use only IDs whose original front has arrived; unresolved candidates move
 * upward. This preserves multifrontal ownership under independent LU row/column
 * choices and symmetric two-variable pivots.
 */
#include "pivot_factor.h"
#include "solve_engine.h"
#include "blocked_ldlt.h"
#include "dense.h"
#include "dense_panel.h"
#include "normalized_diagonal.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace mf {

/**
 * @brief Owned dynamic Schur block passed from a numerical front to its parent.
 *
 * Row/column sets may differ after LU pivoting, even though this square system
 * retains equal counts. Symmetric fronts store the packed lower triangle.
 * LU fronts store independent rows and columns in a full row-major buffer.
 * An exact symmetric suffix may keep its original stride and diagonal origin
 * across a chain of fronts. The logical index sets describe only live entries.
 * A panel of accepted scalar pivots may accompany that same buffer. Its
 * coefficient columns use the physical stride, and travel only on exact links.
 * Every buffer has one consuming parent; unrelated subtrees own disjoint blocks.
 */
struct NumericFront {
    std::vector<int> rows;
    std::vector<int> columns;
    memory::Values values;
    int stride = 0;
};

/**
 * Assemble dynamic fronts and accept stable fully summed numerical pivots.
 *
 * Two-sided square-root maximum scaling bounds initial entries by one without
 * forming normal equations. Symmetric mode requires exactly symmetric stored
 * values, as supplied by GeneralMatrix::from_symmetric. A structural union
 * tree supplies assembly dependencies, while dynamic child sets carry delays.
 * Accepted blocks update the complete trailing front; no static SPD L pattern
 * is assumed. A nonzero unresolved root is an error, not an invented nullmode.
 */
void PivotFactor::factorize(const GeneralMatrix& input, const Symbolic& symbolic) {
    if (kind == Kind::Symmetric) {
        factorize_blocked_ldlt(*this, input, symbolic);
        return;
    }
    // Validate mode, tolerances and the structural ownership contract
    solve_plan={};
    ready = false;
    if (rank_tolerance <= 0.0 || !std::isfinite(rank_tolerance) || pivot_tolerance <= 0.0 ||
        pivot_tolerance > 0.5 || !std::isfinite(pivot_tolerance) || threads < 1 ||
        symbolic.parent.size() != static_cast<std::size_t>(input.n)) {
        throw std::runtime_error("Invalid pivot settings or assembly-tree dimension");
    }
#ifndef _OPENMP
    if (threads > 1) { throw std::runtime_error("Pivoted parallel factorization requires WITH_OPENMP=1"); }
#endif
    const int n = input.n;
    matrix = &input;
    blocks.clear();
    normalized_panel_pivots=0;
    packed_blocks.clear();
    packed_lower_rows.clear();
    packed_lower_values.clear();
    rank = positive_directions = negative_directions = two_by_two_pivots = 0;
    delayed_candidates = maximum_front = 0;
    fast_path_pivots = fallback_searches = relaxed_groups = 0;
    minimum_pivot = std::numeric_limits<double>::infinity();
    row_scale.assign(n, 0.0);
    column_scale.assign(n, 0.0);

    std::vector<std::size_t> row_ptr(static_cast<std::size_t>(n)+1,0);
    std::vector<int> row_columns(input.row.size());
    memory::Values row_values(input.value.size());
    for (int c=0;c<n;++c) {
        for (auto p=input.ptr[c];p<input.ptr[c+1];++p) {
            const int r=input.row[p];
            ++row_ptr[r+1];
            row_scale[r]=std::max(row_scale[r],std::abs(input.value[p]));
            column_scale[c]=std::max(column_scale[c],std::abs(input.value[p]));
        }
    }
    std::partial_sum(row_ptr.begin(),row_ptr.end(),row_ptr.begin());
    auto next=row_ptr;
    for (int c=0;c<n;++c) {
        for (auto p=input.ptr[c];p<input.ptr[c+1];++p) {
            const auto q=next[input.row[p]]++;
            row_columns[q]=c;
            row_values[q]=input.value[p];
        }
    }
    for (int i = 0; i < n; ++i) {
        row_scale[i]    = row_scale[i] > 0.0 ? 1.0 / std::sqrt(row_scale[i]) : 1.0;
        column_scale[i] = column_scale[i] > 0.0 ? 1.0 / std::sqrt(column_scale[i]) : 1.0;
    }

    // Dynamic payloads and accepted records have one writer per original front
    std::vector<NumericFront> contributions(n);
    std::vector<std::vector<PivotBlock>> records(n);
    std::vector<std::size_t> delays(n, 0);
    std::vector<std::size_t> widths(n, 0);
    std::atomic<bool> failed{false};
    std::exception_ptr failure;
    auto process = [&](int owner) {
        NumericFront front;
        front.rows.assign(symbolic.row.begin()+symbolic.ptr[owner],
                          symbolic.row.begin()+symbolic.ptr[owner+1]);
        front.columns=front.rows;
        for (int child=symbolic.first_child[owner];child!=-1;child=symbolic.next_child[child]) {
            const auto& src=contributions[child];
            front.rows.insert(front.rows.end(),src.rows.begin(),src.rows.end());
            front.columns.insert(front.columns.end(),src.columns.begin(),src.columns.end());
        }
        std::sort(front.rows.begin(),front.rows.end());
        std::sort(front.columns.begin(),front.columns.end());
        front.rows.erase(std::unique(front.rows.begin(),front.rows.end()),front.rows.end());
        front.columns.erase(std::unique(front.columns.begin(),front.columns.end()),front.columns.end());
        const int nr=static_cast<int>(front.rows.size()),nc=static_cast<int>(front.columns.size());
        widths[owner]=std::max(nr,nc);
        front.stride=nc;
        front.values.assign(static_cast<std::size_t>(nr)*nc,0.0);
        double* const values = front.values.data();
        auto row_position = [&](int id) {
            return static_cast<int>(std::lower_bound(front.rows.begin(), front.rows.end(), id) - front.rows.begin());
        };
        auto column_position = [&](int id) {
            return static_cast<int>(std::lower_bound(front.columns.begin(), front.columns.end(), id) - front.columns.begin());
        };
        auto at=[&](int r,int c)->double& {
            return values[static_cast<std::size_t>(r)*nc+c];
        };
        for (auto p=input.ptr[owner];p<input.ptr[owner+1];++p) {
            const int r=input.row[p];
            if (r>=owner) { at(row_position(r),column_position(owner))+=(input.value[p]*row_scale[r])*column_scale[owner]; }
        }
        for (auto p=row_ptr[owner];p<row_ptr[owner+1];++p) {
            const int c=row_columns[p];
            if (c>owner) { at(row_position(owner),column_position(c))+=(row_values[p]*row_scale[owner])*column_scale[c]; }
        }
        for (int child=symbolic.first_child[owner];child!=-1;child=symbolic.next_child[child]) {
            auto& src=contributions[child];
            std::vector<int> rows,columns;
            for (int id:src.rows) { rows.push_back(row_position(id)); }
            for (int id:src.columns) { columns.push_back(column_position(id)); }
            for (std::size_t r=0;r<rows.size();++r) {
                for (std::size_t c=0;c<columns.size();++c) {
                    at(rows[r],columns[c])+=src.values[r*src.stride+c];
                }
            }
            src=NumericFront{};
        }
        std::vector<int> active_rows(nr);
        std::vector<int> active_columns(nc);
        std::iota(active_rows.begin(), active_rows.end(), 0);
        std::iota(active_columns.begin(), active_columns.end(), 0);

        // Only original IDs that have reached this front are fully summed candidates
        while (!active_rows.empty() && !active_columns.empty()) {
            // Active IDs stay sorted after pivot removal. Eligible variables
            // occupy a prefix, so pivot search needs no temporary index lists.
            const auto eligible_end = std::upper_bound(active_rows.begin(), active_rows.end(), owner,
                [&](int id, int local) { return id < front.rows[local]; });
            const std::span<const int> eligible_rows(active_rows.begin(), eligible_end);
            const auto end=std::upper_bound(active_columns.begin(),active_columns.end(),owner,
                [&](int id,int local){ return id<front.columns[local]; });
            const std::span<const int> eligible_columns(active_columns.begin(),end);
            if (eligible_rows.empty() || eligible_columns.empty()) { break; }
            int pivot_rows[2] = {-1, -1};
            int pivot_columns[2] = {-1, -1};
            double best = rank_tolerance;

            {
                // General pivots compete independently in row and column space
                std::vector<double> row_max(nr, 0.0);
                std::vector<double> column_max(nc, 0.0);
                for (int r : eligible_rows) {
                    for (int c : active_columns) { row_max[r] = std::max(row_max[r], std::abs(at(r,c))); }
                }
                for (int c : eligible_columns) {
                    for (int r : active_rows) { column_max[c] = std::max(column_max[c], std::abs(at(r,c))); }
                }
                for (int r : eligible_rows) {
                    for (int c : eligible_columns) {
                        const double value = std::abs(at(r,c));
                        if (value > best && value >= pivot_tolerance*row_max[r] && value >= pivot_tolerance*column_max[c]) {
                            best = value;
                            pivot_rows[0] = r;
                            pivot_columns[0] = c;
                        }
                    }
                }
            }

            if (pivot_rows[0] == -1) { break; }

            PivotBlock block;
            block.rows[0]=front.rows[pivot_rows[0]];
            block.columns[0]=front.columns[pivot_columns[0]];
            block.diagonal[0]=at(pivot_rows[0],pivot_columns[0]);
            const double scale=std::abs(block.diagonal[0]);
            const double det=block.diagonal[0]/scale;
            for (int r:active_rows) {
                if (r==pivot_rows[0]) { continue; }
                const double lower=(at(r,pivot_columns[0])/scale)/det;
                if (lower!=0.0) {
                    block.lower_rows.push_back(front.rows[r]);
                    block.lower_values.push_back({lower,0.0});
                }
            }
            std::vector<double> upper(nc);
            for (int c:active_columns) {
                upper[c]=at(pivot_rows[0],c);
                if (c!=pivot_columns[0] && upper[c]!=0.0) {
                    block.upper_columns.push_back(front.columns[c]);
                    block.upper_values.push_back({upper[c],0.0});
                }
            }
            active_rows.erase(std::find(active_rows.begin(),active_rows.end(),pivot_rows[0]));
            active_columns.erase(std::find(active_columns.begin(),active_columns.end(),pivot_columns[0]));
            for (std::size_t p=0;p<block.lower_rows.size();++p) {
                const int r=row_position(block.lower_rows[p]);
                for (int c:active_columns) {
                    at(r,c)-=block.lower_values[p][0]*upper[c];
                    if (!std::isfinite(at(r,c))) { throw std::runtime_error("Nonfinite pivoted Schur update"); }
                }
            }
            records[owner].push_back(std::move(block));
        }

        // Delay unresolved candidates, or deflate only a numerically zero root block
        const bool root = symbolic.parent[owner] == -1;
        if (root) {
            double maximum = 0.0;
            for (int r : active_rows) {
                for (int c : active_columns) { maximum = std::max(maximum, std::abs(at(r, c))); }
            }
            if (maximum > rank_tolerance) {
                throw std::runtime_error("Unresolved nonzero root block: reduce rank/pivot tolerance; rank is not certified");
            }
        } else {
            auto& output = contributions[owner];
            for (int r : active_rows) {
                output.rows.push_back(front.rows[r]);
                if (front.rows[r] <= owner) { ++delays[owner]; }
            }
            for (int c : active_columns) { output.columns.push_back(front.columns[c]); }
            output.stride=static_cast<int>(active_columns.size());
            output.values.reserve(active_rows.size()*active_columns.size());
            for (int r:active_rows) {
                for (int c:active_columns) { output.values.push_back(at(r,c)); }
            }
        }
    };

    // Schedule coarse independent subtrees; pivot selection remains local and deterministic
    std::function<void(int, int)> visit;
    visit = [&](int root, int depth) {
        if (failed.load(std::memory_order_relaxed)) { return; }
        try {
            if (threads == 1 || symbolic.subtree_size[root] <= 256 || symbolic.subtree_work[root] <= 2e7 || depth >= 64) {
                const int begin = symbolic.subtree_begin[root];
                const int end = begin + symbolic.subtree_size[root];
                for (int p = begin; p < end; ++p) {
                    if (failed.load(std::memory_order_relaxed)) { return; }
                    process(symbolic.postorder[p]);
                }
            } else {
                std::vector<int> chain{root};
                int head = root;
                while (symbolic.first_child[head] != -1 && symbolic.next_child[symbolic.first_child[head]] == -1) {
                    head = symbolic.first_child[head]; chain.push_back(head);
                }
#ifdef _OPENMP
#pragma omp taskgroup
#endif
                {
                    for (int child = symbolic.first_child[head]; child != -1; child = symbolic.next_child[child]) {
#ifdef _OPENMP
#pragma omp task firstprivate(child, depth) shared(visit)
#endif
                        visit(child, depth + 1);
                    }
                }
                if (failed.load(std::memory_order_relaxed)) { return; }
                for (auto p = chain.rbegin(); p != chain.rend(); ++p) { process(*p); }
            }
        } catch (...) {
#ifdef _OPENMP
#pragma omp critical(mf_pivot_failure)
#endif
            { if (!failure) { failure = std::current_exception(); } }
            failed.store(true, std::memory_order_relaxed);
        }
    };
#ifdef _OPENMP
    if (threads > 1) {
#pragma omp parallel num_threads(threads)
        {
#pragma omp single
            {
#pragma omp taskgroup
                { for (int root : symbolic.roots) {
#pragma omp task firstprivate(root) shared(visit)
                    visit(root, 0);
                } }
            }
        }
    } else
#endif
    { for (int root : symbolic.roots) { visit(root, 0); } }
    if (failure) { std::rethrow_exception(failure); }

    // Flatten accepted records in dependency order and compute tolerance-policy diagnostics
    for (int owner : symbolic.postorder) {
        delayed_candidates += delays[owner];
        maximum_front = std::max(maximum_front, widths[owner]);
        for (auto& block : records[owner]) {
            ++rank;
            minimum_pivot=std::min(minimum_pivot,std::abs(block.diagonal[0]));
            blocks.push_back(std::move(block));
        }
    }
    if (rank == 0) { minimum_pivot = 0.0; }
    ready = true;
}

/**
 * Solve the numerical block factors and check the original unscaled equations.
 *
 * Unpivoted scaled variables are set to zero. A rank-deficient consistent
 * system therefore returns one basic solution. Failure of the original-system
 * residual check reports incompatible data rather than silently solving a
 * regularized or least-squares problem.
 */
std::vector<double> PivotFactor::solve(const std::vector<double>& rhs) const {
    // Apply equation scaling before unit-lower forward substitution
    if (!ready || !matrix || rhs.size() != static_cast<std::size_t>(matrix->n)) {
        throw std::runtime_error("Pivot factors are not ready or RHS dimension is invalid");
    }
    auto y = rhs;
    for (int i = 0; i < matrix->n; ++i) {
        if (!std::isfinite(rhs[i])) { throw std::runtime_error("Nonfinite RHS"); }
        y[i] *= row_scale[i];
    }
    // The blocked symmetric path stores its factors as contiguous arrays,
    // avoiding per-pivot vector allocations and reducing scalar-pivot storage.
    std::vector<double> x(matrix->n,0.0);
    if (kind == Kind::Symmetric) {
        const auto forward_range=[&](std::size_t begin,std::size_t end,double* work) {
        for (std::size_t bi=begin;bi<end;++bi) {
            const auto& block=packed_blocks[bi];
            if (block.normalized) {
                if (block.size==1) {
                    // Dense panels share overlapping row-ID suffixes. Use
                    // exactly the same grouped SIMD substitution as LLT,
                    // without building a new row map or copying W columns.
                    constexpr int limit=8;
                    int width=1;
                    while (width<limit && bi+width<end) {
                        const auto& prev=packed_blocks[bi+width-1];
                        const auto& next=packed_blocks[bi+width];
                        if (!next.normalized || next.size!=1 || prev.lower_count==0 ||
                            next.lower_count+1!=prev.lower_count ||
                            next.lower_begin!=prev.lower_begin+1 ||
                            next.rows[0]!=packed_lower_rows[prev.lower_begin]) { break; }
                        ++width;
                    }
                    if (width>1) {
                        const double* columns[limit];
                        double diagonal[limit];
                        for (int j=0;j<width;++j) {
                            const auto& item=packed_blocks[bi+j];
                            columns[j]=packed_lower_values.data()+item.value_begin;
                            diagonal[j]=std::sqrt(std::abs(item.diagonal[0]));
                        }
                        dense::forward_normalized_panel(static_cast<int>(block.lower_count+1),width,
                            block.rows[0],packed_lower_rows.data()+block.lower_begin,
                            columns,diagonal,work);
                        bi+=width-1;
                        continue;
                    }
                    const double root=std::sqrt(std::abs(block.diagonal[0]));
                    dense::forward_column(block.rows[0],static_cast<int>(block.lower_count),
                        packed_lower_rows.data()+block.lower_begin,
                        packed_lower_values.data()+block.value_begin,root,work);
                } else {
                    dense::NormalizedDiagonal d;
                    if (!dense::normalized_diagonal(2,block.diagonal,d)) {
                        throw std::runtime_error("Invalid normalized pivot block");
                    }
                    const double u=work[block.rows[0]],v=work[block.rows[1]];
                    const double a=d.inv[0]*u+d.inv[1]*v;
                    const double b=d.inv[2]*u+d.inv[3]*v;
                    work[block.rows[0]]=a;
                    work[block.rows[1]]=b;
                    for (std::size_t p=0;p<block.lower_count;++p) {
                        const auto i=block.value_begin+2*p;
                        work[packed_lower_rows[block.lower_begin+p]]-=
                            packed_lower_values[i]*a+packed_lower_values[i+1]*b;
                    }
                }
                continue;
            }
            const double a = work[block.rows[0]];
            if (block.size == 1) {
                for (std::size_t p = 0; p < block.lower_count; ++p) {
                    work[packed_lower_rows[block.lower_begin + p]] -=
                        packed_lower_values[block.value_begin + p] * a;
                }
            } else {
                const double b = work[block.rows[1]];
                for (std::size_t p = 0; p < block.lower_count; ++p) {
                    const auto v = block.value_begin + 2 * p;
                    work[packed_lower_rows[block.lower_begin + p]] -=
                        packed_lower_values[v] * a + packed_lower_values[v + 1] * b;
                }
            }
        }
        };
        const auto backward_range=[&](std::size_t begin,std::size_t end) {
        for (std::size_t bi=end;bi>begin;) {
            const auto& block=packed_blocks[--bi];
            double a = y[block.rows[0]];
            double b = block.size == 2 ? y[block.rows[1]] : 0.0;
            if (block.normalized) {
                if (block.size==1) {
                    const double root=std::sqrt(std::abs(block.diagonal[0]));
                    const double signed_rhs=block.diagonal[0]>0.0 ? a : -a;
                    x[block.rows[0]]=dense::backward_column(static_cast<int>(block.lower_count),
                        packed_lower_rows.data()+block.lower_begin,
                        packed_lower_values.data()+block.value_begin,root,signed_rhs,x.data());
                } else {
                    dense::NormalizedDiagonal d;
                    if (!dense::normalized_diagonal(2,block.diagonal,d)) {
                        throw std::runtime_error("Invalid normalized pivot block");
                    }
                    a*=d.signs[0];
                    b*=d.signs[1];
                    for (std::size_t p=0;p<block.lower_count;++p) {
                        const auto i=block.value_begin+2*p;
                        const double tail=x[packed_lower_rows[block.lower_begin+p]];
                        a-=packed_lower_values[i]*tail;
                        b-=packed_lower_values[i+1]*tail;
                    }
                    x[block.rows[0]]=d.inv[0]*a+d.inv[2]*b;
                    x[block.rows[1]]=d.inv[1]*a+d.inv[3]*b;
                }
                continue;
            }
            if (block.size == 1) {
                a /= block.diagonal[0];
                for (std::size_t p = 0; p < block.lower_count; ++p) {
                    a -= packed_lower_values[block.value_begin + p] *
                         x[packed_lower_rows[block.lower_begin + p]];
                }
            } else {
                const double scale = std::max({std::abs(block.diagonal[0]),
                                               std::abs(block.diagonal[1]),
                                               std::abs(block.diagonal[3])});
                const double d0 = block.diagonal[0] / scale;
                const double d1 = block.diagonal[3] / scale;
                const double off = block.diagonal[1] / scale;
                const double det = d0 * d1 - off * off;
                const double first = a / scale;
                const double second = b / scale;
                a = (d1 * first - off * second) / det;
                b = (d0 * second - off * first) / det;
                for (std::size_t p = 0; p < block.lower_count; ++p) {
                    const auto v = block.value_begin + 2 * p;
                    const double tail = x[packed_lower_rows[block.lower_begin + p]];
                    a -= packed_lower_values[v] * tail;
                    b -= packed_lower_values[v + 1] * tail;
                }
            }
            x[block.rows[0]] = a;
            if (block.size == 2) { x[block.rows[1]] = b; }
        }
        };
        const auto rows=[&](std::size_t i,auto visit) {
            const auto& block=packed_blocks[i];
            for (int j=0;j<block.size;++j) { visit(block.rows[j]); }
        };
        if (!engine::execute_solve(solve_plan,threads,y,rows,forward_range,backward_range)) {
            forward_range(0,packed_blocks.size(),y.data());
            backward_range(0,packed_blocks.size());
        }
    } else {
        for (const auto& block:blocks) {
            const double a=y[block.rows[0]];
            for (std::size_t p=0;p<block.lower_rows.size();++p) {
                y[block.lower_rows[p]]-=block.lower_values[p][0]*a;
            }
        }
        for (auto item=blocks.rbegin();item!=blocks.rend();++item) {
            const auto& block=*item;
            double a=y[block.rows[0]];
            for (std::size_t p=0;p<block.upper_columns.size();++p) {
                a-=block.upper_values[p][0]*x[block.upper_columns[p]];
            }
            x[block.columns[0]]=a/block.diagonal[0];
        }
    }
    for (int i = 0; i < matrix->n; ++i) { x[i] *= column_scale[i]; }

    // Verify against A itself, retaining the distinction between singular and inconsistent
    const auto product = matrix->multiply(x);
    long double error = 0.0L;
    long double norm = 0.0L;
    for (int i = 0; i < matrix->n; ++i) {
        const long double difference = static_cast<long double>(product[i]) - rhs[i];
        error += difference * difference;
        norm += static_cast<long double>(rhs[i]) * rhs[i];
    }
    const long double residual = norm > 0.0L ? std::sqrt(error / norm) : std::sqrt(error);
    if (!std::isfinite(residual) || residual > std::max(1e-8, 100.0 * rank_tolerance)) {
        throw std::runtime_error(rank < matrix->n ? "Singular system has an incompatible RHS at the declared tolerance" :
                                                    "Pivoted solution failed the original-system residual check");
    }
    return x;
}

} // namespace mf
