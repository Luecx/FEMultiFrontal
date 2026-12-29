#pragma once

#include "kernel/assembly/index_runs.h"

#include <algorithm>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace mf::kernel {

// to[map[i]] += from[i] for i < n. runs belongs to map and may be empty.
inline void extend_add_row(int n, const double* from, const int* map, const IndexRuns& runs, double* to) {
    if (runs.empty()) {
        for (int i = 0; i < n; ++i) { to[map[i]] += from[i]; }
        return;
    }
    for (const auto& run : runs.runs) {
        if (run.source >= n) { break; }
        const int           count  = std::min(run.length, n - run.source);
        const double* const source = from + run.source;
        double* const       target = to + run.target;
        int                 i      = 0;
#if defined(__AVX2__)
        for (; i + 4 <= count; i += 4) {
            _mm256_storeu_pd(target + i, _mm256_add_pd(_mm256_loadu_pd(target + i), _mm256_loadu_pd(source + i)));
        }
#endif
        for (; i < count; ++i) { target[i] += source[i]; }
    }
}

} // namespace mf::kernel
