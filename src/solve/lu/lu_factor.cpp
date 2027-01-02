/**
 * @file lu_factor.cpp
 * @brief Multifrontal LU with threshold pivoting.
 *
 * Original entries belong to the front at min(row,column). Contributions carry
 * update variables and delayed rows/columns. A pivot may use only IDs whose
 * original front has arrived; unresolved candidates move to the parent.
 */
#include "femf/lu_factor.h"
#include "femf/detail/memory.h"
#include "femf/profile.h"
#include "kernel/assembly/extend_add.h"
#include "kernel/blas1/amax.h"
#include "kernel/blas2/ger.h"
#include "solve/engine/multifrontal_engine.h"
#include "solve/engine/pivoted_solve.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>

namespace mf {

namespace {

// Schur block passed from a front to its parent. Rows and columns differ after
// pivoting, but their numbers are equal. The values are stored row by row.
struct Contribution {
    std::vector<int> rows;
    std::vector<int> columns;
    memory::Values values;
    int stride = 0;
};

} // namespace

/**
 * Assemble the fronts and accept stable fully summed pivots.
 *
 * Scaling with the square roots of the row and column maxima bounds the entries
 * by one. The symbolic tree gives the order of the fronts, and the contributions
 * carry the delayed rows and columns. An unresolved nonzero root is an error.
 */
void LUFactor::factorize(const GeneralMatrix& input, const Symbolic& symbolic) {
    if (!input.square()) { throw std::runtime_error("LU/LDLT require a square matrix"); }
    // Validate mode, tolerances and the structural ownership contract
    ready = false;
    if (rank_tolerance <= 0.0 || !std::isfinite(rank_tolerance) || pivot_tolerance <= 0.0 ||
        pivot_tolerance > 0.5 || !std::isfinite(pivot_tolerance) || threads < 1 ||
        symbolic.parent.size() != static_cast<std::size_t>(input.n)) {
        throw std::runtime_error("Invalid pivot settings or assembly-tree dimension");
    }
    const int n = input.n;
    matrix = &input;
    pivots.clear();
    rank = 0;
    delayed_candidates = maximum_front = 0;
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
    engine::MultifrontalEngine<Contribution> driver(symbolic, 1, false);
    driver.prepare_contributions();
    auto& contributions = driver.contributions;
    std::vector<std::vector<LUPivot>> records(n);
    std::vector<std::size_t> delays(n, 0);
    std::vector<std::size_t> widths(n, 0);
    if (profile) { profile->prepare(threads); }
    auto process = [&](int owner) {
        Stopwatch watch(profile);
        Contribution front;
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
        watch.lap(Phase::FrontRows);
        front.stride=nc;
        front.values.assign(static_cast<std::size_t>(nr)*nc,0.0);
        double* const values = front.values.data();
        watch.lap(Phase::FrontZero);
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
        watch.lap(Phase::OriginalEntries);
        for (int child=symbolic.first_child[owner];child!=-1;child=symbolic.next_child[child]) {
            auto& src=contributions[child];
            std::vector<int> rows,columns;
            for (int id:src.rows) { rows.push_back(row_position(id)); }
            for (int id:src.columns) { columns.push_back(column_position(id)); }
            kernel::extend_add({src.values.data(),static_cast<int>(rows.size()),static_cast<int>(columns.size()),src.stride},
                rows,columns,{values,nr,nc,nc});
            src=Contribution{};
        }
        watch.lap(Phase::ExtendAdd);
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
            int pivot_row = -1;
            int pivot_column = -1;
            double best = rank_tolerance;

            // General pivots compete independently in row and column space
            std::vector<double> row_max(nr, 0.0);
            std::vector<double> column_max(nc, 0.0);
            for (int r : eligible_rows) { row_max[r] = kernel::amax(active_columns,&at(r,0)); }
            for (int c : eligible_columns) {
                for (int r : active_rows) { column_max[c] = std::max(column_max[c], std::abs(at(r,c))); }
            }
            for (int r : eligible_rows) {
                for (int c : eligible_columns) {
                    const double value = std::abs(at(r,c));
                    if (value > best && value >= pivot_tolerance*row_max[r] && value >= pivot_tolerance*column_max[c]) {
                        best = value;
                        pivot_row = r;
                        pivot_column = c;
                    }
                }
            }

            watch.lap(Phase::PivotSearch);
            if (pivot_row == -1) { break; }

            LUPivot pivot;
            pivot.row=front.rows[pivot_row];
            pivot.column=front.columns[pivot_column];
            pivot.diagonal=at(pivot_row,pivot_column);
            std::vector<int> lower_rows;
            for (int r:active_rows) {
                if (r==pivot_row) { continue; }
                const double lower=at(r,pivot_column)/pivot.diagonal;
                if (lower!=0.0) {
                    pivot.lower_rows.push_back(front.rows[r]);
                    pivot.lower_values.push_back(lower);
                    lower_rows.push_back(r);
                }
            }
            std::vector<double> upper(nc);
            for (int c:active_columns) {
                upper[c]=at(pivot_row,c);
                if (c!=pivot_column && upper[c]!=0.0) {
                    pivot.upper_columns.push_back(front.columns[c]);
                    pivot.upper_values.push_back(upper[c]);
                }
            }
            active_rows.erase(std::find(active_rows.begin(),active_rows.end(),pivot_row));
            active_columns.erase(std::find(active_columns.begin(),active_columns.end(),pivot_column));
            watch.lap(Phase::Panel);
            if (!kernel::ger(lower_rows,pivot.lower_values.data(),active_columns,upper.data(),values,nc)) {
                throw std::runtime_error("Nonfinite pivoted Schur update");
            }
            watch.lap(Phase::Schur);
            records[owner].push_back(std::move(pivot));
        }

        // Delay unresolved candidates, or deflate only a numerically zero root block
        const bool root = symbolic.parent[owner] == -1;
        if (root) {
            double maximum = 0.0;
            for (int r : active_rows) { maximum = std::max(maximum,kernel::amax(active_columns,&at(r,0))); }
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
        watch.lap(Phase::Contribution);
    };

    // Pivot selection only depends on the front, so the result is the same for
    // every number of threads
    auto run_nodes = [&](const int* nodes, int count) {
        for (int i = 0; i < count; ++i) {
            if (driver.failed.load(std::memory_order_relaxed)) { return; }
            process(nodes[i]);
        }
    };
    driver.execute(threads, true, run_nodes);
    Stopwatch pack_watch(profile);

    // Flatten accepted records in dependency order and compute tolerance-policy diagnostics
    for (int owner : symbolic.postorder) {
        delayed_candidates += delays[owner];
        maximum_front = std::max(maximum_front, widths[owner]);
        for (auto& pivot : records[owner]) {
            ++rank;
            minimum_pivot=std::min(minimum_pivot,std::abs(pivot.diagonal));
            pivots.push_back(std::move(pivot));
        }
    }
    if (rank == 0) { minimum_pivot = 0.0; }
    pack_watch.lap(Phase::FactorPack);
    ready = true;
}

/**
 * Solve with the factors and check the original equations.
 *
 * Variables without a pivot are set to zero, so a consistent singular system
 * gives one basic solution. An incompatible right-hand side is an error.
 */
std::vector<double> LUFactor::solve(const std::vector<double>& rhs) const {
    if (!ready || !matrix) { throw std::runtime_error("Pivot factors are not ready"); }
    std::vector<double> result(matrix->n);
    SolveWorkspace workspace;
    solve(rhs, result, workspace);
    return result;
}

void LUFactor::solve(std::span<const double> rhs, std::span<double> x, SolveWorkspace& workspace) const {
    const auto size = matrix ? static_cast<std::size_t>(matrix->n) : 0;
    if (!ready || !matrix || rhs.size() != size || x.size() != size) {
        throw std::runtime_error("Pivot factors are not ready or RHS dimension is invalid");
    }
    auto& y = workspace.y;
    engine::scale_rhs(rhs, row_scale, y);
    std::fill(x.begin(), x.end(), 0.0);
    for (const auto& pivot : pivots) {
        const double a = y[pivot.row];
        for (std::size_t p = 0; p < pivot.lower_rows.size(); ++p) {
            y[pivot.lower_rows[p]] -= pivot.lower_values[p] * a;
        }
    }
    for (auto pivot = pivots.rbegin(); pivot != pivots.rend(); ++pivot) {
        double a = y[pivot->row];
        for (std::size_t p = 0; p < pivot->upper_columns.size(); ++p) {
            a -= pivot->upper_values[p] * x[pivot->upper_columns[p]];
        }
        x[pivot->column] = a / pivot->diagonal;
    }
    for (int i = 0; i < matrix->n; ++i) { x[i] *= column_scale[i]; }
    engine::check_solution(*matrix, x, rhs, rank, rank_tolerance, workspace);
}

} // namespace mf
