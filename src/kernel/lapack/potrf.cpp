#include "kernel/lapack/potrf.h"

#include "kernel/lapack/factor_leading_block.h"

namespace mf::kernel {

int potrf(ColumnPanel<double> a, double* inverse, double& minimum) {
    return factor_leading_block<false>(a, {inverse}, minimum);
}

} // namespace mf::kernel
