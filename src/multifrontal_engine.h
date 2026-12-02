#pragma once

#include "symbolic.h"
#include "memory.h"
#include <cstddef>
#include <algorithm>
#include <atomic>
#include <exception>
#include <functional>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace mf::engine {

// Shared lower-triangle ownership. Policies decide whether the first pivot
// lives in a separate CSC column or inside this buffer.
struct PackedContribution {
    memory::Values values;
    int origin=0;
    int stride=0;

    static std::size_t offset(int origin,int row,int col=0) {
        const auto r=static_cast<std::size_t>(origin+row);
        return r*(r+1)/2+origin+col;
    }
    void reset(int width) {
        origin=0;
        stride=width;
        const auto n=static_cast<std::size_t>(width);
        values.assign(n*(n+1)/2,0.0);
    }
    void release() {
        memory::Values().swap(values);
        origin=0;
        stride=0;
    }
    double* row(int r) { return values.data()+offset(origin,r); }
    const double* row(int r) const { return values.data()+offset(origin,r); }
};

struct FrontGroups {
    std::vector<int> first;
    std::vector<int> width;
    std::size_t count=0;
    std::size_t merged=0;
};

// Both policies share exact chain grouping. LDLT additionally admits bounded
// relaxed unary merges; the SPD policy keeps its original exact patterns.
inline FrontGroups group_fronts(const Symbolic& symbolic,int max_width,bool relaxed,
                               int small_front_cutoff=0,int update_to_pivot_ratio=0) {
    const int n=static_cast<int>(symbolic.parent.size());
    FrontGroups groups;
    groups.first.assign(n,-1);
    groups.width.assign(n,0);
    for (int first=0;first<n;++first) {
        if (groups.first[first]!=-1) { continue; }
        int head=first,width=1;
        groups.first[head]=first;
        // The bottom symbolic column is an inexpensive proxy for the
        // physical front dimension. Small fronts use shorter chains;
        // large fronts retain the requested maximum to favor dense kernels.
        const auto initial_rows=symbolic.ptr[first+1]-symbolic.ptr[first];
        const int local_max=update_to_pivot_ratio==0 && small_front_cutoff>0 &&
            initial_rows<=static_cast<std::size_t>(small_front_cutoff)
            ? std::min(max_width,32) : max_width;
        while (width<local_max) {
            // At panel-sized boundaries, compare the symbolic remaining
            // update dimension with the number of already grouped pivots.
            // Relaxed groups use the current head's column as a proxy.
            // This policy replaces the fixed cutoff when explicitly enabled.
            if (update_to_pivot_ratio>0 && width%32==0) {
                const auto remaining=symbolic.ptr[head+1]-symbolic.ptr[head]-1;
                if (remaining/static_cast<std::size_t>(width) <
                    static_cast<std::size_t>(update_to_pivot_ratio)) { break; }
            }
            const int parent=symbolic.parent[head];
            if (parent==-1) { break; }
            if (symbolic.reuse_child[parent]!=head) {
                if (!relaxed || symbolic.first_child[parent]!=head ||
                    symbolic.next_child[head]!=-1) { break; }
                const int current=static_cast<int>(symbolic.ptr[head+1]-symbolic.ptr[head]);
                const int next=static_cast<int>(symbolic.ptr[parent+1]-symbolic.ptr[parent]);
                if (next-(current-1)>std::max(4,current/32)) { break; }
            }
            head=parent;
            groups.first[head]=first;
            ++width;
        }
        groups.width[head]=width;
        ++groups.count;
        groups.merged+=width-1;
    }
    return groups;
}


// Numerical policies supply a range processor. Exact and delayed-pivot
// front layouts remain policy-owned; the assembly forest scheduler is shared.
// The callback must skip absorbed group members and own its task workspace.
template<class Process>
void traverse(const Symbolic& symbolic,int threads,bool serial_postorder,
              Process&& process,std::atomic<bool>& failed,
              std::exception_ptr& failure,int* threads_used=nullptr) {
    if (threads<=1) {
        if (threads_used) { *threads_used=1; }
        if (serial_postorder) {
            for (int root:symbolic.roots) {
                process(symbolic.postorder.data()+symbolic.subtree_begin[root],
                        symbolic.subtree_size[root]);
            }
        } else {
            process(nullptr,static_cast<int>(symbolic.parent.size()));
        }
        return;
    }
#ifdef _OPENMP
    std::function<void(int,int)> visit;
    visit=[&](int root,int depth) {
        if (failed.load(std::memory_order_relaxed)) { return; }
        try {
            if (symbolic.subtree_work[root]<=2e7 ||
                symbolic.subtree_size[root]<=256 || depth>=64) {
                process(symbolic.postorder.data()+symbolic.subtree_begin[root],
                        symbolic.subtree_size[root]);
                return;
            }
            std::vector<int> chain{root};
            int head=root;
            while (symbolic.first_child[head]!=-1 &&
                   symbolic.next_child[symbolic.first_child[head]]==-1) {
                head=symbolic.first_child[head];
                chain.push_back(head);
            }
#pragma omp taskgroup
            {
                for (int child=symbolic.first_child[head];child!=-1;
                     child=symbolic.next_child[child]) {
#pragma omp task firstprivate(child,depth) shared(visit)
                    visit(child,depth+1);
                }
            }
            if (failed.load(std::memory_order_relaxed)) { return; }
            std::reverse(chain.begin(),chain.end());
            process(chain.data(),static_cast<int>(chain.size()));
        } catch (...) {
#pragma omp critical(mf_engine_failure)
            { if (!failure) { failure=std::current_exception(); } }
            failed.store(true,std::memory_order_relaxed);
        }
    };
#pragma omp parallel num_threads(threads)
    {
#pragma omp single
        {
            if (threads_used) { *threads_used=omp_get_num_threads(); }
#pragma omp taskgroup
            {
                for (int root:symbolic.roots) {
#pragma omp task firstprivate(root) shared(visit)
                    visit(root,0);
                }
            }
        }
    }
    if (failure) { std::rethrow_exception(failure); }
#else
    traverse(symbolic,1,serial_postorder,process,failed,failure,threads_used);
#endif
}

// The common factorization driver owns the structural groups, contribution
// buffers and task failure state. The numerical policy is the range callback:
// LLT writes exact CSC columns, LDLT may delay and pivot dynamically.
template<class Contribution=PackedContribution>
struct MultifrontalEngine {
    const Symbolic& symbolic;
    FrontGroups groups;
    std::vector<Contribution> contributions;
    std::atomic<bool> failed{false};
    std::exception_ptr failure;

    MultifrontalEngine(const Symbolic& plan,int max_width,bool relaxed,
                       int small_front_cutoff=0,int update_to_pivot_ratio=0)
        : symbolic(plan),groups(group_fronts(plan,max_width,relaxed,small_front_cutoff,
                                             update_to_pivot_ratio)) {}

    void prepare_contributions() { contributions.resize(symbolic.parent.size()); }

    template<class Process>
    void execute(int threads,bool serial_postorder,Process&& process,int* threads_used=nullptr) {
        traverse(symbolic,threads,serial_postorder,process,failed,failure,threads_used);
    }
};

} // namespace mf::engine
