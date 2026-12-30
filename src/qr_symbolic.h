#pragma once
#include "general_matrix.h"
#include <cstddef>
#include <vector>

namespace mf {

enum class QROrdering { Natural, NestedDissection, COLAMD, NDCCOLAMD, RefinedNDCCOLAMD };
struct QROptions {
    QROrdering ordering=QROrdering::COLAMD;
    int supernode_size=96;
    int block_size=32;
    int threads=1;
    bool relaxed_amalgamation=true;
    // Relative numerical rank tolerance. -1 selects a dimension-scaled
    // machine-precision threshold; 0 accepts computed nonzero directions.
    // The rank-revealing path retains the residual block in the exact R.
    double rank_tolerance=-1.0;
    bool rank_revealing=true; // false: legacy fixed-order QR, for comparison
    bool adaptive_panels=true; // block_size is the upper bound
    bool profile=false; // opt-in QR phase timings, no LLT/LDLT effect
    // Relaxed unary amalgamation allows this many extra separator columns:
    // max(relaxed_min_extra, previous_suffix_size / relaxed_divisor).
    // Both knobs are QR-only and default to the prior heuristic.
    int relaxed_min_extra=4;
    int relaxed_divisor=32;
    int hybrid_leaf_size=128; // NDCCOLAMD variants only; fixed, not automatically selected
    // QR-only non-root pivot acceptance floor relative to the original
    // column norm. Zero disables this extra floor, not the rank tolerance.
    // Rejected columns and their residuals are still passed to the parent.
    double local_pivot_quality=0.01;
};

struct QRFrontPlan {
    int first=0, pivots=0;
    std::vector<int> columns; // ordered column IDs, pivot prefix
    std::vector<int> original_rows;
    std::vector<int> original_first; // row's first local column
    struct Entry { std::size_t source; int row, column; };
    std::vector<Entry> entries;
    std::vector<std::size_t> entry_ptr; // local column ranges for parallel assembly
    struct Child { int id; std::vector<int> map; }; // child separator -> local columns
    std::vector<Child> children;
    // Conservative, no numerical dependence assumptions. A child contribution
    // has at most its separator width rows after orthogonal compression.
    std::size_t row_bound=0;
    std::size_t generic_rows=0;
    int generic_pivots=0;
    std::vector<int> staircase; // generic full structural rank simulation
    std::vector<int> contribution_first;
    double work=0;
    bool direct_parent=false; // parent is an exact unary continuation without original rows
};

struct QRSymbolic {
    int m=0,n=0;
    std::vector<int> order, inverse_order, column_parent, owner;
    std::vector<QRFrontPlan> fronts;
    // Common task scheduler interface; indexes fronts rather than scalar columns.
    std::vector<int> parent,first_child,next_child,roots,postorder,subtree_begin,subtree_size;
    std::vector<double> subtree_work;
    std::vector<std::size_t> r_ptr; // persistent upper factor row capacity per ordered column
    std::vector<std::size_t> input_ptr;
    std::vector<int> input_row; // exact pattern verification for refactorization
    std::size_t max_rows=0,max_columns=0;
    double factor_flops=0.0;
    static QRSymbolic analyze(const GeneralMatrix&, const QROptions& options={});
};
} // namespace mf
