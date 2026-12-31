#pragma once

namespace mf::kernel {

// Replace the columns of the n x k matrix x (column-major, no gaps, k <= n) by
// an orthonormal basis Q with x = Q R. Householder QR, for tall matrices first in
// chunks of rows and then for their triangles (TSQR): Q is orthonormal
// to rounding even if the columns are almost dependent, and the first j columns
// of Q span the first j columns of x.
void orthonormalize(int n, int k, double* x, int threads);

} // namespace mf::kernel
