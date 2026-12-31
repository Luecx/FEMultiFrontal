#include "solve/engine/solve_engine.h"
#include "solve/ldlt/factorization.h"

#include <algorithm>
#include <utility>

namespace mf::ldlt {

namespace {

// Whether no part of the plan needs a variable of another part
bool is_independent(const LDLTFactor& factor, const engine::SolvePlan& plan, int n) {
    // Validate actual factor dependencies rather than assuming that
    // symbolic variable IDs survived dynamic pivoting unchanged.
    // A deflated variable has no pivot and is zero in backward solve.
    const auto& blocks=factor.pivots;
    std::vector<std::size_t> pivot_of(n,blocks.size());
    for (std::size_t i=0;i<blocks.size();++i) {
        for (int j=0;j<blocks[i].d.size;++j) {
            const int row=blocks[i].rows[j];
            if (row<0 || row>=n || pivot_of[row]!=blocks.size()) {
                return false;
            }
            pivot_of[row]=i;
        }
    }
    for (std::size_t i=blocks.size();i>0;) {
        const auto bi=--i;
        const auto& block=blocks[bi];
        const int group=plan.unit_group[bi];
        auto count=block.lower_count;
        // Adjacent normalized panels share row suffixes. The next
        // block already validated that suffix in reverse traversal.
        if (count>0 && bi+1<blocks.size() &&
            plan.unit_group[bi+1]==group &&
            blocks[bi+1].lower_begin==block.lower_begin+1 &&
            blocks[bi+1].lower_count==count-1) {
            count=1;
        }
        for (std::size_t p=0;p<count;++p) {
            const int row=factor.lower_rows[block.lower_begin+p];
            if (row<0 || row>=n) { return false; }
            const auto target=pivot_of[row];
            if (target==blocks.size()) { continue; }
            const int target_group=plan.unit_group[target];
            if (target<=bi || (target_group!=-1 && target_group!=group)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

void collect_pivots(Factorization& run) {
    auto&       factor   = run.factor;
    auto&       records  = run.records;
    const auto& symbolic = run.symbolic;
    const bool  serial   = run.serial;
    Stopwatch   watch(run.profile);

    // Finalize the pivot headers in postorder. Parallel fronts pack their
    // private multiplier buffers into disjoint postorder intervals.
    std::size_t block_total = 0, row_total = 0, value_total = 0;
    for (const auto& record : records) {
        block_total += record.pivots.size();
        row_total += record.lower_rows.size();
        value_total += record.lower_values.size();
    }
    factor.pivots.reserve(block_total);
    const bool prepare_solve=!serial && value_total>=engine::min_parallel_solve_values;
    std::vector<int> pivot_owners;
    if (prepare_solve) { pivot_owners.reserve(block_total); }
    std::vector<std::size_t> row_offsets, value_offsets;
    if (!serial) {
        row_offsets.resize(run.input.n);
        value_offsets.resize(run.input.n);
        std::vector<int> pack_owners;
        pack_owners.reserve(run.driver.groups.count);
        std::size_t row_cursor=0, value_cursor=0;
        for (int owner : symbolic.postorder) {
            const auto& record=records[owner];
            row_offsets[owner]=row_cursor;
            value_offsets[owner]=value_cursor;
            row_cursor+=record.lower_rows.size();
            value_cursor+=record.lower_values.size();
            if (!record.lower_rows.empty() || !record.lower_values.empty()) {
                pack_owners.push_back(owner);
            }
        }
        // Each job initializes a disjoint interval; no serial zero-fill.
        factor.lower_rows.resize(row_total);
        factor.lower_values.resize(value_total);
        auto* const target_rows=factor.lower_rows.data();
        auto* const target_values=factor.lower_values.data();
#pragma omp parallel for schedule(dynamic,4) num_threads(factor.threads)
        for (int p=0; p<static_cast<int>(pack_owners.size()); ++p) {
            const int owner=pack_owners[p];
            auto& record=records[owner];
            if (!record.lower_rows.empty()) {
                std::copy(record.lower_rows.begin(),record.lower_rows.end(),
                          target_rows+row_offsets[owner]);
            }
            if (!record.lower_values.empty()) {
                std::copy(record.lower_values.begin(),record.lower_values.end(),
                          target_values+value_offsets[owner]);
            }
            memory::UninitializedIndices{}.swap(record.lower_rows);
            memory::UninitializedValues{}.swap(record.lower_values);
        }
    }
    factor.grouped_fronts = run.driver.groups.count;
    for (int owner : symbolic.postorder) {
        const auto& record = records[owner];
        factor.fast_path_pivots += record.fast_pivots;
        factor.normalized_panel_pivots += record.normalized_pivots;
        factor.fallback_searches += record.fallback_searches;
        factor.relaxed_groups += record.relaxed;
        factor.delayed_candidates += record.delays;
        factor.maximum_front = std::max(factor.maximum_front, record.width);
        factor.blocked_panels += record.panels;
        const std::size_t row_offset = serial ? 0 : row_offsets[owner];
        const std::size_t value_offset = serial ? 0 : value_offsets[owner];
        for (auto block : record.pivots) {
            block.lower_begin += row_offset;
            block.value_begin += value_offset;
            factor.rank += block.d.size;
            const PivotEigenvalues eigen = block.d.eigenvalues();
            factor.minimum_pivot = std::min(factor.minimum_pivot,eigen.min_abs());
            ++(eigen.large > 0.0 ? factor.positive_directions : factor.negative_directions);
            if (block.d.size == 2) {
                ++factor.two_by_two_pivots;
                ++(eigen.small > 0.0 ? factor.positive_directions : factor.negative_directions);
            }
            factor.pivots.push_back(block);
            if (prepare_solve) { pivot_owners.push_back(owner); }
        }
    }
    if (factor.rank == 0) { factor.minimum_pivot = 0.0; }
    watch.lap(Phase::FactorPack);
    if (prepare_solve) {
        auto plan=engine::make_solve_plan(symbolic,factor.threads,factor.pivots.size(),
            [&](std::size_t i) { return pivot_owners[i]; },
            [&](std::size_t i) {
                const auto& block=factor.pivots[i];
                return block.lower_count*block.d.size;
            });
        // Solve serially if an unexpected dependency crosses a cut
        if (plan.parallel() && is_independent(factor, plan, run.input.n)) { factor.solve_plan=std::move(plan); }
    }
}

} // namespace mf::ldlt
