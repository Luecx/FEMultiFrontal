#pragma once

#include "femf/detail/memory.h"
#include "femf/detail/solve_plan.h"
#include "femf/solve_workspace.h"
#include "femf/symbolic.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <numeric>
#include "support/openmp.h"
#include <span>
#include <vector>

namespace mf::engine {

inline constexpr std::size_t min_parallel_solve_values=100000;

// owner(i) is the front that actually eliminated unit i. Delayed pivots
// belong to their consuming front, not to their original symbolic column.
// weight(i) estimates substitution work (number of stored coefficients).
// The cut follows branching nodes only, so unary supernodes are never split.
template<class Owner,class Weight>
SolvePlan make_solve_plan(const Symbolic& symbolic,int threads,
                         std::size_t units,Owner owner,Weight weight) {
    SolvePlan plan;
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
}

// Forward kernels scatter into task-private RHS arrays. Only separator
// updates are reduced, in a deterministic bucket order. Backward kernels
// gather from already solved ancestors and write disjoint pivot coordinates.
// rows(unit, visit) enumerates all pivot variable IDs of an atomic unit.
// Kernels retain their existing arithmetic and SIMD layouts.
template<class Rows,class Forward,class Backward>
bool execute_solve(const SolvePlan& plan,int threads,std::span<double> y,SolveWorkspace& workspace,
                   Rows rows,Forward forward,Backward backward) {
    if (!plan.parallel() || threads!=plan.requested_threads || threads<2) {
        return false;
    }
    const int tasks=static_cast<int>(plan.subtrees.size());
    const int workers=std::min(threads,tasks);
    auto& contributions=workspace.contributions;
    auto& errors=workspace.errors;
    if (contributions.size()<plan.subtrees.size()) { contributions.resize(tasks); }
    errors.assign(tasks,nullptr);
    for (int task=0;task<tasks;++task) { contributions[task].resize(y.size()); }

#pragma omp parallel for num_threads(workers) schedule(static)
    for (int task=0;task<tasks;++task) {
        try {
            auto& local=contributions[task];
            std::fill(local.begin(),local.end(),0.0);
            for (const auto& r:plan.subtrees[task]) {
                for (auto i=r.begin;i<r.end;++i) {
                    rows(i,[&](int node) { local[node]=y[node]; });
                }
            }
            for (const auto& r:plan.subtrees[task]) {
                forward(r.begin,r.end,local.data());
            }
            // Each task owns exactly these pivot coordinates. No task reads
            // another task's y entries, and all scatters target private arrays.
            for (const auto& r:plan.subtrees[task]) {
                for (auto i=r.begin;i<r.end;++i) {
                    rows(i,[&](int node) { y[node]=local[node]; });
                }
            }
        } catch (...) { errors[task]=std::current_exception(); }
    }
    for (const auto& error:errors) { if (error) { std::rethrow_exception(error); } }

    for (const auto& r:plan.separator) {
        for (auto i=r.begin;i<r.end;++i) {
            rows(i,[&](int node) {
                for (int task=0;task<tasks;++task) { y[node]+=contributions[task][node]; }
            });
        }
    }
    for (const auto& r:plan.separator) { forward(r.begin,r.end,y.data()); }
    for (auto it=plan.separator.rbegin();it!=plan.separator.rend();++it) {
        backward(it->begin,it->end);
    }

#pragma omp parallel for num_threads(workers) schedule(static)
    for (int task=0;task<tasks;++task) {
        try {
            const auto& ranges=plan.subtrees[task];
            for (auto it=ranges.rbegin();it!=ranges.rend();++it) {
                backward(it->begin,it->end);
            }
        } catch (...) { errors[task]=std::current_exception(); }
    }
    for (const auto& error:errors) { if (error) { std::rethrow_exception(error); } }
    return true;
}

} // namespace mf::engine
