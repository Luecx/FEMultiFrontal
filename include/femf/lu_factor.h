/**
 * @file lu_factor.h
 * @brief Multifrontal LU with threshold pivoting and delayed pivots.
 */
#pragma once

#include "femf/factor_options.h"
#include "femf/general_matrix.h"
#include "femf/solve_workspace.h"
#include "femf/symbolic.h"

#include <cstddef>
#include <span>
#include <vector>

namespace mf {

// One pivot. Rows and columns are those of the permuted input. The diagonal
// belongs to U, the lower values are divided by it.
struct LUPivot {
    int row = -1;
    int column = -1;
    double diagonal = 0.0;
    std::vector<int> lower_rows;
    std::vector<double> lower_values;
    std::vector<int> upper_columns;
    std::vector<double> upper_values;
};

/**
 * @brief LU factors of a square matrix.
 *
 * Row and column pivots are chosen independently. Candidates that are not stable
 * are delayed to the parent front. Only a root block below the rank tolerance is
 * dropped, so the rank is an estimate at this tolerance.
 *
 * The matrix must outlive solve. A consistent singular system gives a solution
 * with zeros in the free variables. An incompatible right-hand side is an error.
 */
struct LUFactor {
    double   rank_tolerance  = default_rank_tolerance;
    double   pivot_tolerance = default_pivot_tolerance;
    int      threads         = 1;
    Profile* profile         = nullptr; // receives detailed measurements if set

    std::vector<LUPivot> pivots;
    int         rank               = 0;
    std::size_t delayed_candidates = 0;
    std::size_t maximum_front      = 0;
    double      minimum_pivot      = 0.0;

    const GeneralMatrix* matrix = nullptr;
    std::vector<double> row_scale;
    std::vector<double> column_scale;
    bool ready = false;

    void factorize(const GeneralMatrix& input, const Symbolic& symbolic);
    std::vector<double> solve(const std::vector<double>& rhs) const;
    // The same without allocations. The result has one entry per column and must
    // not overlap the right-hand side.
    void solve(std::span<const double> rhs, std::span<double> result, SolveWorkspace& workspace) const;
};

} // namespace mf
