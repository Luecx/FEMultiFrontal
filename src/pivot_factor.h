/**
 * @file pivot_factor.h
 * @brief Defines rank-aware multifrontal LDLT/LU factors with delayed pivots.
 *
 * This robust path is separate from fast SPD Cholesky. It stores numerical
 * pivot blocks and independent row/column identities, allowing delayed variables
 * to change frontal patterns without pretending they match the SPD factor plan.
 */
#pragma once

#include "general_matrix.h"
#include "symbolic.h"
#include "memory.h"

#include <array>
#include <cstddef>

namespace mf {

/**
 * @brief One accepted scalar or two-variable numerical elimination block.
 *
 * Row and column IDs refer to the structurally permuted input coordinates.
 * A symmetric block is D in LDLT; a general block belongs to U. Lower values
 * store normalized multipliers. General upper entries retain the raw pivot-row
 * coupling; symmetric substitution instead uses D and the transpose of L.
 */
struct PivotBlock {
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
 * This avoids per-pivot heap allocations in the blocked LDLT path.
 */
struct PackedSymmetricPivot {
    int size = 1;
    std::array<int, 2> rows{-1, -1};
    std::array<double, 4> diagonal{};
    std::size_t lower_begin = 0;
    std::size_t value_begin = 0;
    std::size_t lower_count = 0;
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
    double rank_tolerance  = 1e-12;
    double pivot_tolerance = 0.1;
    int    threads         = 1;
    // 1 selects the original scalar LDLT; >=2 enables blocked multifrontal LDLT.
    int    block_size      = 64; // Default numerical Schur-panel rank.
    int    supernode_size  = 96; // Default max supernode width; 0 follows block_size (legacy).
    // Independent performance switches permit exact A/B comparisons.
    // The general LU and scalar LDLT paths are unaffected.
    bool fast_pivoting = true;
    bool tiled_schur = true;
    bool indexed_schur = true; // Experimental packed 4x8 SIMD kernel; disable for A/B.
    bool fast_contribution_copy = true; // Optimized packed outgoing triangle; false runs exact original.
    bool fast_front_prepare = true; // Merge sorted frontal row patterns; false uses original sort/unique.
    bool cached_pivot_rows = true; // Incrementally updated lookahead rows and diagonals.
    bool pivot_major_cache_refresh = true; // Rank-major SIMD rebuild of the lookahead cache.
    bool simd_cache_apply = true; // AVX2 contiguous-run updates for retained candidate rows.
    bool segmented_extend_add = true; // Contiguous-run child-to-parent packed assembly.
    bool signed_batch_panels = true; // Stable signed 1x1 LDLT batch with exact threshold checks.
    bool signed_batch_skip_diagonal_cache = true; // Skip batch diagonal maintenance if a flush is mandatory.
    bool signed_batch_simd_rectangle = true; // AVX2/FMA rectangular batch workspace updates.
    bool signed_batch_register_blocking = true; // Four-row AVX2 rectangle kernel, requires SIMD rectangle.
    bool signed_batch_simd_columns = true; // Packed pivot column threshold and multiplier SIMD.
    bool use_memory_arena = false; // Serial numerical region/slab allocator.
    memory::PagePolicy arena_page_policy = memory::PagePolicy::Automatic;
    memory::ArenaStats arena_stats;
    bool prefer_huge_pages = false; // Best-effort THP on large packed factors/fronts.
    bool reuse_front_memory = false; // Bounded serial pool for consumed frontal buffers.
    std::size_t huge_page_hints_accepted = 0;
    std::size_t front_pool_hits = 0, front_pool_reused_bytes = 0, front_pool_peak_bytes = 0;
    int signed_batch_subpanel = 8; // 1: incumbent rank-one updates; >1: deferred rectangular rank-k.
    int signed_batch_width = 63; // Max speculative pivots per dense working panel (up to block_size-1).
    bool relaxed_supernodes = true;

    // Legacy per-pivot representation for scalar LDLT and general LU.
    std::vector<PivotBlock> blocks;

    // Blocked symmetric LDLT: contiguous metadata, row IDs, and multipliers.
    // The one/two values per row depend on PackedSymmetricPivot::size.
    std::vector<PackedSymmetricPivot> packed_blocks;
    memory::Indices packed_lower_rows;
    memory::Values packed_lower_values;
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
    std::size_t signed_batch_attempts = 0; // Number of narrow batch trials.
    std::size_t signed_batch_skipped_diagonal_updates = 0; // Avoided scalar diagonal corrections.
    std::size_t signed_batch_simd_entries = 0; // Workspace entries updated by explicit SIMD.
    std::size_t signed_batch_register_block_entries = 0; // Subset of SIMD entries in 4x4 tiles.
    std::size_t signed_batch_simd_column_entries = 0; // Accepted coupling entries normalized by SIMD.
    std::size_t signed_batch_blocked_entries = 0; // Scalar-equivalent deferred rank-one corrections.
    std::size_t signed_batch_pivots = 0; // Threshold-accepted signed 1x1 pivots.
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
};

} // namespace mf
