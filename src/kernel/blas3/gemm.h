#pragma once

namespace mf::kernel {

// C = A B for column-major matrices: C is m x n, A is m x k and B is k x n.
// Works on tiles of rows, so that a tall A is read only once.
void gemm(int m, int n, int k, const double* a, int lda, const double* b, int ldb, double* c, int ldc);

} // namespace mf::kernel
