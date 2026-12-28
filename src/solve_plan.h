#pragma once

#include "symbolic.h"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace mf::engine {

// Ranges index numerical elimination units, not original variable IDs.
// A unit is an entire pivot block (LDLT) or scalar column (LLT).
struct SolveRange {
    std::size_t begin=0, end=0;
};
struct SolvePlan {
    int requested_threads=1;
    std::vector<std::vector<SolveRange>> subtrees;
    std::vector<SolveRange> separator;
    // Used to validate actual numerical dependencies after dynamic pivoting.
    // -1 means separator; nonnegative IDs identify disjoint task buckets.
    std::vector<int> unit_group;
    bool parallel() const { return subtrees.size()>1; }
};

inline constexpr std::size_t min_parallel_solve_values=100000;

// owner(i) is the front that actually eliminated unit i. Delayed pivots
// belong to their consuming front, not to their original symbolic column.
// weight(i) estimates substitution work (number of stored coefficients).
// The cut follows branching nodes only, so unary supernodes are never split.
template<class Owner,class Weight>
SolvePlan make_solve_plan(const Symbolic& symbolic,int threads,
                         std::size_t units,Owner owner,Weight weight) {
    SolvePlan plan;
#ifndef _OPENMP
    (void)symbolic; (void)threads; (void)units; (void)owner; (void)weight;
    return plan;
#else
    const int n=static_cast<int>(symbolic.parent.size());
    if (threads<2 || n<2 || units<2 || symbolic.roots.empty()) { return plan; }
    const int workers=std::min({threads,n,omp_get_thread_limit()});
    if (workers<2) { return plan; }

    std::vector<double> work(n,0.0);
    for (std::size_t i=0;i<units;++i) {
        work[owner(i)]+=static_cast<double>(weight(i))+1.0;
    }
    for (int node:symbolic.postorder) {
        const int parent=symbolic.parent[node];
        if (parent!=-1) { work[parent]+=work[node]; }
    }

    std::vector<int> frontier=symbolic.roots;
    while (frontier.size()<static_cast<std::size_t>(workers)) {
        int chosen=-1,head=-1;
        double best=-1.0;
        for (int i=0;i<static_cast<int>(frontier.size());++i) {
            int branch=frontier[i];
            while (symbolic.first_child[branch]!=-1 &&
                   symbolic.next_child[symbolic.first_child[branch]]==-1) {
                branch=symbolic.first_child[branch];
            }
            int children=0;
            for (int c=symbolic.first_child[branch];c!=-1;c=symbolic.next_child[c]) {
                ++children;
            }
            // A high-degree separator may expose more branches than
            // workers; the weighted bucketing below handles that case.
            if (children>=2 && work[branch]>best) {
                chosen=i; head=branch; best=work[branch];
            }
        }
        if (chosen==-1) { break; }
        frontier.erase(frontier.begin()+chosen);
        for (int c=symbolic.first_child[head];c!=-1;c=symbolic.next_child[c]) {
            frontier.push_back(c);
        }
    }
    if (frontier.size()<2) { return plan; }

    // Multiple roots may outnumber workers. Group independent roots into
    // weighted buckets, keeping private RHS memory bounded by worker count.
    std::stable_sort(frontier.begin(),frontier.end(),
                     [&](int a,int b) { return work[a]>work[b]; });
    const int buckets=std::min(workers,static_cast<int>(frontier.size()));
    std::vector<double> load(buckets,0.0);
    std::vector<int> branch_of(n,-1);
    for (std::size_t i=0;i<frontier.size();++i) {
        const int root=frontier[i];
        const int bucket=i<static_cast<std::size_t>(buckets)
            ? static_cast<int>(i)
            : static_cast<int>(std::min_element(load.begin(),load.end())-load.begin());
        load[bucket]+=work[root];
        const int first=symbolic.subtree_begin[root];
        const int last=first+symbolic.subtree_size[root];
        for (int p=first;p<last;++p) {
            branch_of[symbolic.postorder[p]]=bucket;
        }
    }

    plan.requested_threads=threads;
    plan.subtrees.resize(buckets);
    plan.unit_group.resize(units);
    for (std::size_t first=0;first<units;) {
        const int group=branch_of[owner(first)];
        std::size_t last=first+1;
        while (last<units && branch_of[owner(last)]==group) { ++last; }
        std::fill(plan.unit_group.begin()+first,plan.unit_group.begin()+last,group);
        auto& ranges=group<0 ? plan.separator : plan.subtrees[group];
        ranges.push_back({first,last});
        first=last;
    }
    // A fully deflated subtree may own no accepted pivots. Remove its
    // empty task; original labels remain valid for dependency validation.
    plan.subtrees.erase(std::remove_if(plan.subtrees.begin(),plan.subtrees.end(),
        [](const auto& ranges) { return ranges.empty(); }),plan.subtrees.end());
    if (!plan.parallel()) { return {}; }
    return plan;
#endif
}

} // namespace mf::engine
