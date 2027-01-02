/**
 * @file ldlt_factor.h
 * @brief Multifrontal LDLT with 1x1 and 2x2 pivots and delayed pivots.
 */
#pragma once

#include "femf/detail/memory.h"
#include "femf/detail/pivot_block.h"
#include "femf/detail/solve_plan.h"
#include "femf/factor_options.h"
#include "femf/general_matrix.h"
#include "femf/solve_workspace.h"
#include "femf/symbolic.h"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace mf {

/**
 * @brief One 1x1 or 2x2 pivot. Its multipliers are in the arrays of LDLTFactor.
 *
 * The multipliers for a pivot occupy [lower_begin,lower_begin+lower_count)
 * in LDLTFactor::lower_rows and the corresponding values start at value_begin.
 * Dense columns in one panel can reference overlapping suffixes of a single
 * row list, while their multiplier values occupy separate ranges.
 * Scalar pivots store one coefficient per row; 2x2 pivots store two.
 * When normalized is true, these coefficients are W=L B, where D=B J B^T.
 * d always retains the original D block for inertia and diagnostics.
 * This avoids per-pivot heap allocations in the blocked LDLT path.
 */
struct LDLTPivot {
    PivotBlock d;
    std::array<int, 2> rows{-1, -1};
    std::size_t lower_begin = 0;
    std::size_t value_begin = 0;
    std::size_t lower_count = 0;
    bool normalized = false;
};

/**
 * @brief LDLT factors of a symmetric indefinite matrix.
 *
 * Rows and columns are scaled alike. Candidates that are not stable are delayed
 * to the parent front. Only a root block below the rank tolerance is dropped, so
 * the rank is an estimate at this tolerance. The diagonal is never changed.
 *
 * The matrix holds both triangles and must outlive solve. A consistent singular
 * system gives a solution with zeros in the free variables. An incompatible
 * right-hand side is an error.
 */
struct LDLTFactor {
    double   rank_tolerance  = default_rank_tolerance;
    double   pivot_tolerance = default_pivot_tolerance;
    int      threads         = 1;
    int      block_size      = 64; // columns of a panel, in [2,256]
    int      supernode_size  = 96; // largest supernode, 0 follows block_size
    Profile* profile         = nullptr; // receives detailed measurements if set

    std::vector<LDLTPivot> pivots;
    memory::UninitializedIndices lower_rows;
    memory::UninitializedValues lower_values;
    engine::SolvePlan solve_plan;

    int         rank                    = 0;
    int         positive_directions     = 0;
    int         negative_directions     = 0;
    int         two_by_two_pivots       = 0;
    std::size_t delayed_candidates      = 0;
    std::size_t maximum_front           = 0;
    std::size_t blocked_panels          = 0;
    std::size_t grouped_fronts          = 0;
    std::size_t relaxed_groups          = 0;
    std::size_t normalized_panel_pivots = 0;
    std::size_t fast_path_pivots        = 0;
    std::size_t fallback_searches       = 0;
    double      minimum_pivot           = 0.0;

    const GeneralMatrix* matrix = nullptr;
    std::vector<double> scale; // of rows and columns
    bool ready = false;

    void factorize(const GeneralMatrix& input, const Symbolic& symbolic);
    std::vector<double> solve(const std::vector<double>& rhs) const;
    // The same without allocations. The result has one entry per column and must
    // not overlap the right-hand side.
    void solve(std::span<const double> rhs, std::span<double> result, SolveWorkspace& workspace) const;
};

} // namespace mf
