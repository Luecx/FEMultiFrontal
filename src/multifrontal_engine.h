#pragma once

#include "symbolic.h"
#include <algorithm>
#include <atomic>
#include <exception>
#include <functional>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace mf::engine {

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

} // namespace mf::engine
