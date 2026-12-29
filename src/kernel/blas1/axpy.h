#pragma once

namespace mf::kernel {

// y += a * x. The input and output ranges must not overlap.
inline void axpy(int n, double a, const double* __restrict x, double* __restrict y) {
    for (int i = 0; i < n; ++i) { y[i] += a * x[i]; }
}

} // namespace mf::kernel
