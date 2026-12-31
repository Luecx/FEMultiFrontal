/**
 * @file factor.h
 * @brief Numerical multifrontal Cholesky panels and scalar CSC substitution.
 *
 * Factorization merges exact scalar-tree chains into multi-pivot fronts,
 * consumes their child Schur complements and exports one contribution each.
 * Persistent L columns are separate from temporary contribution storage.
 */
#pragma once

#include "symbolic.h"
#include "memory.h"
#include "factor_options.h"
#include "ldlt/nullspace.h"
#include "pivot_factor.h"
#include "solve_plan.h"
#include "qr_factor.h"

#include <array>
#include <optional>

namespace mf {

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
    // PivotCorrection measures panel TRSM; Elimination measures leading POTRF.
    // Nonoverlapping numerical timing categories; disabled specializations of the inner
    // algorithm compile out all clock reads rather than timing empty scopes.
    enum ProfilePhase { Memory, Assembly, PivotCorrection, Elimination, SchurUpdate, Other, PhaseCount };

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

    // One OpenMP team serves subtree tasks and large Schur tiles. Profiling
    // remains serial because overlapping thread intervals are not wall phases.
    // The same count controls independent-subtree SPD substitution.
    int threads = 1;
    int threads_used = 1;
    bool        prefer_huge_pages        = false;
    std::size_t huge_page_hints_accepted = 0;

    // Optional per-factorization wall-clock totals. Other includes traversal,
    // timer bookkeeping and final temporary-container destruction.
    bool                           profile_enabled = false;
    std::array<double, PhaseCount> phase_seconds{};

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

    std::size_t solve_tasks() const { return solve_plan_.subtrees.size(); }

private:
    engine::SolvePlan solve_plan_;

    // Instantiate the panel algorithm with or without phase clock reads
    template<bool Profile, bool Parallel>
    void factorize_impl(const Matrix& matrix, const Symbolic& symbolic);
};

// Unified public factor interface. The old specialized types remain
// available internally for benchmark diagnostics and existing clients.
class Factor : public CholeskyFactor {
public:
    void factorize(const Matrix& matrix,const Symbolic& symbolic) {
        plan_=nullptr;
        mode_=Factorization::LLT;
        CholeskyFactor::factorize(matrix,symbolic);
        mode_=Factorization::LLT;
        plan_=&symbolic;
    }
    using CholeskyFactor::solve;

    // Input and symbolic plan must outlive solve. Symmetric lower CSC is
    // expanded only for pivoted modes; the wrapper owns that expansion.
    void factorize(const Matrix& matrix,const Symbolic& symbolic,const FactorOptions& options);
    void factorize(const GeneralMatrix& matrix,const Symbolic& symbolic,const FactorOptions& options);
    std::vector<double> solve(const std::vector<double>& rhs) const;
    FactorStatistics statistics() const;
    // Basis of the nullspace in the coordinates of the factorized matrix.
    // Only after an LDLT factorization with accurate_rank.
    const Nullspace& nullspace() const;
    // QR accepts arbitrary rectangular CSC. The QRSymbolic plan must outlive
    // this factor; permutations are internal and solves use original coordinates.
    void factorize(const GeneralMatrix&,const QRSymbolic&,const QROptions& options={});
    const QRFactor& qr() const;
    QRFactor& qr();

private:
    // The pivot backend retains a pointer to its input, so copying/moving
    // the wrapper would invalidate pointers into owned conversion storage.
    Factorization mode_=Factorization::LLT;
    const Symbolic* plan_=nullptr;
    GeneralMatrix expanded_;
    PivotFactor pivot_;
    std::optional<Nullspace> nullspace_;
    QRFactor qr_;
public:
    Factor()=default;
    Factor(const Factor&)=delete;
    Factor& operator=(const Factor&)=delete;
    Factor(Factor&&)=delete;
    Factor& operator=(Factor&&)=delete;
};

} // namespace mf
