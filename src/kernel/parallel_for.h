#pragma once

#include <exception>

namespace mf::kernel {

// Run body(i) for i = 0 .. count-1 with several threads. The first exception
// is thrown again after the loop, because it must not leave the parallel region.
template<class Body>
void parallel_for(int count, int threads, const Body& body) {
    std::exception_ptr failure;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(threads) if (threads > 1 && count > 1)
#endif
    for (int i = 0; i < count; ++i) {
        try {
            body(i);
        } catch (...) {
#ifdef _OPENMP
#pragma omp critical(mf_parallel_for_failure)
#endif
            { if (!failure) { failure = std::current_exception(); } }
        }
    }
    static_cast<void>(threads);
    if (failure) { std::rethrow_exception(failure); }
}

} // namespace mf::kernel
