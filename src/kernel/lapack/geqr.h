#pragma once

namespace mf::kernel {

// Triangular factor R (k x k, column-major) of the n x k matrix x = Q R, with
// k <= n. x is column-major without gaps and stays unchanged. Tall matrices are
// factored in chunks of rows. R has the singular values and the right singular
// vectors of x.
void geqr(int n, int k, const double* x, double* r, int threads);

} // namespace mf::kernel
