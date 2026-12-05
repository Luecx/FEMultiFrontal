#pragma once

#include "solve_plan.h"

#include <exception>
#include <vector>

namespace mf::engine {

// Forward kernels scatter into task-private RHS arrays. Only separator
// updates are reduced, in a deterministic bucket order. Backward kernels
// gather from already solved ancestors and write disjoint pivot coordinates.
// rows(unit, visit) enumerates all pivot variable IDs of an atomic unit.
// Kernels retain their existing arithmetic and SIMD layouts.
template<class Rows,class Forward,class Backward>
bool execute_solve(const SolvePlan& plan,int threads,std::vector<double>& y,
                   Rows rows,Forward forward,Backward backward) {
#ifndef _OPENMP
    (void)plan; (void)threads; (void)y; (void)rows; (void)forward; (void)backward;
    return false;
#else
    if (!plan.parallel() || threads!=plan.requested_threads || threads<2) {
        return false;
    }
    const int tasks=static_cast<int>(plan.subtrees.size());
    const int workers=std::min(threads,tasks);
    std::vector<memory::UninitializedValues> contributions(tasks);
    std::vector<std::exception_ptr> errors(tasks);
    for (auto& buffer:contributions) { buffer.resize(y.size()); }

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
    contributions.clear();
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
#endif
}

} // namespace mf::engine
