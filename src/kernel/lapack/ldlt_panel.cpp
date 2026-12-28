#include "kernel/lapack/ldlt_panel.h"

#include "kernel/lapack/factor_leading_block.h"

namespace mf::kernel {

bool ldlt_panel(ColumnPanel<double> a, double* inverse, double* d, double* signs, double tolerance) {
    const PivotOutput out{inverse, d, signs, tolerance};
    double            minimum;
    if (factor_leading_block<true>(a, out, minimum) != -1) { return false; }
    solve_below_leading_block<true>(a, out);
    return true;
}

} // namespace mf::kernel
