#pragma once

#include <algorithm>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace mf::kernel {

// Call update(tile) for every row tile of a rank-k update of an n by n lower
// triangle. Large updates are shared among the current OpenMP team, small ones
// run in the calling thread. update must not throw.
template<class Update>
void parallel_rows(int tiles, int n, int k, const Update& update) {
#ifdef _OPENMP
    if (omp_in_parallel() && omp_get_num_threads() > 1 && static_cast<double>(n) * n * k >= 5e7) {
        // Rows get longer towards the bottom. Square-root boundaries give all
        // jobs about the same area instead of the same number of rows.
        const int  jobs  = std::min(tiles, 4 * omp_get_num_threads());
        const auto begin = [&](int job) { return static_cast<int>(tiles * std::sqrt(static_cast<double>(job) / jobs)); };
#pragma omp taskloop grainsize(1) shared(update, begin)
        for (int job = 0; job < jobs; ++job) {
            for (int tile = begin(job); tile < begin(job + 1); ++tile) { update(tile); }
        }
        return;
    }
#else
    (void)n;
    (void)k;
#endif
    for (int tile = 0; tile < tiles; ++tile) { update(tile); }
}

} // namespace mf::kernel
