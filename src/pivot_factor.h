/**
 * @file pivot_factor.h
 * @brief Defines rank-aware multifrontal LDLT/LU factors with delayed pivots.
 *
 * This robust path is separate from fast SPD Cholesky. It stores numerical
 * pivot blocks and independent row/column identities, allowing delayed variables
 * to change frontal patterns without pretending they match the SPD factor plan.
 */
#pragma once

#include "factor_options.h"
#include "math/pivot_block.h"
#include "memory.h"
#include "general_matrix.h"
#include "symbolic.h"
#include "solve_plan.h"

#include <array>
#include <cstddef>

namespace mf {

/**
 * @brief One accepted numerical elimination block of the general LU.
 *
 * Row and column IDs refer to the structurally permuted input coordinates.
 * The diagonal block belongs to U. Lower values store normalized multipliers,
 * and upper entries retain the raw pivot-row coupling.
 */
struct GeneralPivot {
    int size = 1;
    std::array<int, 2> rows{-1, -1};
    std::array<int, 2> columns{-1, -1};
    std::array<double, 4> diagonal{};
    std::vector<int> lower_rows;
    std::vector<std::array<double, 2>> lower_values;
    std::vector<int> upper_columns;
    std::vector<std::array<double, 2>> upper_values;
};

/**
 * @brief Contiguous symmetric LDLT pivot metadata.
 *
 * The multipliers for a pivot occupy [lower_begin,lower_begin+lower_count)
 * in packed_lower_rows and the corresponding values start at value_begin.
 * Dense columns in one panel can reference overlapping suffixes of a single
 * row list, while their multiplier values occupy separate ranges.
 * Scalar pivots store one coefficient per row; 2x2 pivots store two.
 * When normalized is true, these coefficients are W=L B, where D=B J B^T.
 * d always retains the original D block for inertia and diagnostics.
 * This avoids per-pivot heap allocations in the blocked LDLT path.
 */
struct PackedSymmetricPivot {
    PivotBlock d;
    std::array<int, 2> rows{-1, -1};
    std::size_t lower_begin = 0;
    std::size_t value_begin = 0;
    std::size_t lower_count = 0;
    bool normalized = false;
};

/**
 * @brief Sparse numerical pivot factorization over a symbolic assembly forest.
 *
 * Fully summed candidates may be delayed to a parent. Symmetric mode uses
 * congruent scaling and 1-by-1/2-by-2 threshold pivots. General mode chooses
 * scalar row/column pivots independently. Only root residual blocks below the
 * scaled rank threshold are deflated. Numerical rank is an estimate under that
 * policy, not a singular-value certificate. No diagonal regularization is used.
 *
 * The input matrix must outlive solve calls. Consistent singular systems return
 * a basic solution with free scaled coordinates zero, not a minimum-norm solution.
 * Inconsistent loads fail an independent residual check against the original A.
 */
struct PivotFactor {
    enum class Kind { Symmetric, General };

    // Numerical policy in equilibrated coordinates
    Kind   kind            = Kind::Symmetric;
    double rank_tolerance  = default_rank_tolerance;
    double pivot_tolerance = default_pivot_tolerance;
    int    threads         = 1;
    // Numerical LDLT panel width in [2,256].
    int    block_size      = 64; // Default numerical Schur-panel rank.
    int    supernode_size  = 96; // Default max supernode width; 0 follows block_size (legacy).
    std::size_t normalized_panel_pivots = 0;

    // Independent general LU pivot records.
    std::vector<GeneralPivot> blocks;

    // Blocked symmetric LDLT: contiguous metadata, row IDs, and multipliers.
    // The one/two values per row depend on PackedSymmetricPivot::d.size.
    engine::SolvePlan solve_plan;
    std::vector<PackedSymmetricPivot> packed_blocks;
    memory::UninitializedIndices packed_lower_rows;
    memory::UninitializedValues packed_lower_values;
    int rank                 = 0;
    int positive_directions  = 0;
    int negative_directions  = 0;
    int two_by_two_pivots    = 0;
    std::size_t delayed_candidates = 0;
    std::size_t maximum_front      = 0;
    std::size_t blocked_panels      = 0;
    std::size_t grouped_fronts     = 0;
    std::size_t fast_path_pivots   = 0;
    std::size_t fallback_searches  = 0;
    std::size_t relaxed_groups     = 0;
    double minimum_pivot          = 0.0;

    // Matrix lifetime and scaling in equation and variable spaces
    const GeneralMatrix* matrix = nullptr;
    std::vector<double> row_scale;
    std::vector<double> column_scale;
    bool ready = false;

    // Numerical assembly follows the supplied structural forest, retaining delayed IDs
    void factorize(const GeneralMatrix& input, const Symbolic& symbolic);

    // Recover one basic solution and reject an incompatible original-system residual
    std::vector<double> solve(const std::vector<double>& rhs) const;

    // Variables without a pivot, in ascending order (LDLT only)
    std::vector<int> deflated_variables() const;

    // Solve in scaled coordinates with this pivot for the deflated variables,
    // serially and without a residual check (LDLT only). Makes the factor of a
    // singular matrix usable for inverse iteration.
    std::vector<double> solve_deflated(std::vector<double> y, const std::vector<int>& deflated, double pivot) const;

private:
    void forward_symmetric(std::size_t begin, std::size_t end, double* work) const;
    void backward_symmetric(std::size_t begin, std::size_t end, const double* y, double* x) const;
};

} // namespace mf
