#pragma once

namespace mf::kernel {

// Singular values and right singular vectors of the m x n matrix a with
// one-sided Jacobi rotations. Tiny singular values keep their accuracy, unlike
// the roots of the eigenvalues of A^T A. a is column-major without gaps and is
// overwritten by A V. s receives the singular values (not sorted), and column j
// of the n x n matrix v (column-major) the right singular vector of s[j].
void gesvj(int m, int n, double* a, double* s, double* v);

} // namespace mf::kernel
