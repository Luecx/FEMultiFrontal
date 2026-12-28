#pragma once

namespace mf::kernel {

// y[index[i]] += a * x[i], for a sparse column x with the row numbers index
inline void axpy_indexed(int n, double a, const double* x, const int* index, double* y) {
    for (int i = 0; i < n; ++i) { y[index[i]] += a * x[i]; }
}

} // namespace mf::kernel
