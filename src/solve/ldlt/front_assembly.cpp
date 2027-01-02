#include "kernel/assembly/extend_add.h"
#include "solve/ldlt/factorization.h"

#include <algorithm>
#include <iterator>
#include <utility>

#include "support/openmp.h"

namespace mf::ldlt {

Front assemble_front(Factorization& run, int owner, const std::vector<int>& members, Stopwatch& watch) {
    const auto& symbolic      = run.symbolic;
    const auto& input         = run.input;
    const auto& scale         = run.factor.scale;
    auto&       contributions = run.driver.contributions;
    Profile* const profile    = run.profile;
    const int   bottom        = members.front();

    bool exact_group = true;
    for (std::size_t k = 1; k < members.size(); ++k) {
        if (symbolic.reuse_child[members[k]] != members[k-1]) {
            exact_group = false;
        }
    }
    run.records[owner].relaxed = !exact_group;

    Front front;
    const auto first = symbolic.row.begin() + symbolic.ptr[bottom];
    const auto last = symbolic.row.begin() + symbolic.ptr[bottom + 1];
    int reusable = symbolic.reuse_child[bottom];
    bool inherited = exact_group && reusable != -1 &&
        contributions[reusable].rows.size() == static_cast<std::size_t>(last - first) &&
        std::equal(first, last, contributions[reusable].rows.begin());
    if (inherited) {
        front = std::move(contributions[reusable]);
        contributions[reusable] = Front{};
    } else {
        // Symbolic column rows and completed child contribution rows are
        // sorted. Build their union incrementally in linear time per input
        // list rather than concatenate duplicates and re-sort the entire
        // potentially large frontal row pattern.
        front.rows.assign(first, last);
        std::vector<int> merged;
        auto add_sorted = [&](auto begin, auto end) {
            if (begin==end) { return; }
            if (std::includes(front.rows.begin(),front.rows.end(),begin,end)) {
                if (profile) { profile->add(Counter::RowListsContained); }
                return;
            }
            merged.clear();
            merged.reserve(front.rows.size()+static_cast<std::size_t>(end-begin));
            std::set_union(front.rows.begin(),front.rows.end(),begin,end,
                           std::back_inserter(merged));
            front.rows.swap(merged);
            if (profile) { profile->add(Counter::RowListsMerged); }
        };
        // An exact group follows reuse_child at every link. Symbolic
        // analysis proves that each parent pattern equals its child's
        // trailing suffix, so all higher members are already contained
        // in the bottom column. Only relaxed groups need these unions.
        // Still merge all numeric child rows, including delayed pivots.
        if (!exact_group) {
            for (std::size_t k=1;k<members.size();++k) {
                const int member=members[k];
                add_sorted(symbolic.row.begin()+symbolic.ptr[member],
                           symbolic.row.begin()+symbolic.ptr[member+1]);
            }
        }
        for (int child=symbolic.first_child[bottom]; child!=-1;
             child=symbolic.next_child[child]) {
            const auto& rows=contributions[child].rows;
            add_sorted(rows.begin(),rows.end());
        }
        // Preserve the original strict-unique row invariant even if an
        // input range contains repeated indices.
        front.rows.erase(std::unique(front.rows.begin(),front.rows.end()),front.rows.end());
    }
    watch.lap(Phase::FrontRows);
    // Check the assembled row union, which includes delays from every
    // child, before using the first child's contribution as the buffer.
    const int first_child = symbolic.first_child[bottom];
    if (!inherited && first_child != -1 &&
        front.rows == contributions[first_child].rows) {
        front = std::move(contributions[first_child]);
        contributions[first_child] = Front{};
        reusable = first_child;
        inherited = true;
    }
    if (!inherited) {
        // The frontal matrix must remain fully zero-initialized: original
        // columns and child contributions are subsequently added into it.
        const auto width = static_cast<std::size_t>(front.rows.size());
        front.reset(static_cast<int>(width));
        watch.lap(Phase::FrontZero);
    }
    const int width = static_cast<int>(front.rows.size());
    run.records[owner].width = width;
    const PackedLower lower = front.lower();
    auto at = [&](int r, int c) -> double& {
        return lower(std::max(r,c),std::min(r,c));
    };

    // A worker's map is live only while assembling its current front;
    // there is no internal task scheduling in this process.
    const int worker = run.serial ? 0 : omp_get_thread_num();
    auto& positions = run.positions[worker];
    if (width >= 16 && positions.empty()) { positions.resize(run.input.n); }
    if (width >= 16) {
        for (int i = 0; i < width; ++i) { positions[front.rows[i]] = i; }
    }
    watch.lap(Phase::FrontMap);
    auto locate = [&](int id) {
        return width >= 16 ? positions[id] :
            static_cast<int>(std::lower_bound(front.rows.begin(), front.rows.end(), id) -
                             front.rows.begin());
    };
    // Assemble every original lower column of the supernode exactly once.
    // Each higher member's column is already in the bottom member's pattern.
    for (int member : members) {
        const int pivot = locate(member);
        for (auto p = run.lower_start[member]; p < input.ptr[member + 1]; ++p) {
            const int r = input.row[p];
            at(locate(r), pivot) += (input.value[p] * scale[r]) *
                                   scale[member];
        }
    }

    watch.lap(Phase::OriginalEntries);
    // Extend-add completed child Schur blocks. A child's delayed variables
    // travel with its rows and can enlarge this symbolic supernode.
    for (int child = symbolic.first_child[bottom]; child != -1;
         child = symbolic.next_child[child]) {
        if (inherited && child == reusable) { continue; }
        auto& source = contributions[child];
        std::vector<int> child_map;
        child_map.reserve(source.rows.size());
        for (int id : source.rows) { child_map.push_back(locate(id)); }
        const bool in_runs = kernel::extend_add(std::as_const(source).lower(),child_map,lower);
        if (profile && in_runs) {
            profile->add(Counter::ExtendAddRunSources);
            profile->add(Counter::ExtendAddRunRows, child_map.size());
        }
        source = Front{};
    }

    watch.lap(Phase::ExtendAdd);
    return front;
}

} // namespace mf::ldlt
