/**
 * @file cholesky_factor.h
 * @brief Numerical multifrontal Cholesky panels and scalar CSC substitution.
 *
 * Factorization merges exact scalar-tree chains into multi-pivot fronts,
 * consumes their child Schur complements and exports one contribution each.
 * Persistent L columns are separate from temporary contribution storage.
 */
#pragma once

#include "femf/solve_workspace.h"
#include "femf/symbolic.h"
#include "femf/detail/memory.h"
#include "femf/detail/solve_plan.h"

#include <cstddef>
#include <span>
#include <vector>

namespace mf {

class Profile;

/**
 * @brief Owns scalar CSC factors computed through exact amalgamated fronts.
 *
 * All arithmetic is double precision. Positive finite pivots are required;
 * failure is reported rather than hidden through shifts or pivot replacement.
 * The caller retains the matching Symbolic object for factorization and solves.
 * Contributions are transient: a matching parent inherits the backing buffer,
 * otherwise it assembles and releases the child. Every panel is fully summed
 * before leading-block POTRF and rectangular TRSM. Its complete Schur update
 * is exported before a branch or index-set change.
 * Group width follows update_block_size. Repeated factorization reuses factor
 * capacity, not numerical results. Scalar CSC storage and solve APIs are kept.
 */
struct CholeskyFactor {
    // Numerical columns are initialized by their owning worker before use
    memory::UninitializedValues value;

    // Numerical diagnostics from the last factorization. inherited_fronts counts
    // matching scalar links, including pivots absorbed into assembled panels.
    std::size_t         peak_contribution_bytes = 0;
    double              minimum_pivot          = 0.0;
    std::size_t         inherited_fronts        = 0;
    int                 update_block_size_used = 0;

    // Maximum exact pivot group and Schur update rank, independent of thread
    // count. The common default is 128; explicit widths lie in [1,256].
    int         update_block_size = 128;

    // One OpenMP team serves subtree tasks and large Schur tiles.
    // The same count controls independent-subtree SPD substitution.
    int threads = 1;
    int threads_used = 1;

    // Receives detailed measurements if set
    Profile* profile = nullptr;

    // Numerical groups are inferred only from scalar symbolic suffix matches.
    // These counters distinguish actual assembled panels from scalar columns.
    std::size_t assembled_fronts = 0;
    std::size_t merged_pivots    = 0;

    int supernode_size=0; // 0 follows update_block_size.

    // Assemble exact pivot panels in tree order and preserve scalar CSC factors
    void factorize(const Matrix& matrix, const Symbolic& symbolic);

    // Solve in permuted coordinates using the stored lower factor and transpose.
    // Exact consecutive chains share forward row traversal in groups of eight.
    // Large plans reuse a weighted subtree cut and the common solve engine.
    std::vector<double> solve(const Symbolic& symbolic, const std::vector<double>& rhs) const;
    // The same without allocations. Both spans have n entries.
    void solve(const Symbolic& symbolic, std::span<const double> rhs, std::span<double> result,
               SolveWorkspace& workspace) const;

    std::size_t solve_tasks() const { return solve_plan_.subtrees.size(); }

private:
    engine::SolvePlan solve_plan_;

    template<bool Parallel>
    void factorize_impl(const Matrix& matrix, const Symbolic& symbolic);
};

} // namespace mf
