#include "kernel/blas3/gemmt.h"

#include "kernel/blas3/gemmt_indexed.h"
#include "kernel/blas3/gemmt_rows.h"

namespace mf::kernel {

void gemmt(Panel<const double> l, Panel<const double> r, std::span<const int> active, PackedLower<> c,
           std::vector<double>& scratch) {
    // Copying L and R into tiles pays off only for larger updates
    if (active.size() >= 96 && l.cols >= 8) {
        gemmt_indexed(l, r, active, c, scratch);
    } else {
        gemmt_rows(l, r, active, c);
    }
}

} // namespace mf::kernel
