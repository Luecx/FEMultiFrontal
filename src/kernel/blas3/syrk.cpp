#include "kernel/blas3/syrk.h"

#include "kernel/blas3/syrk_direct.h"
#include "kernel/blas3/syrk_tiled.h"

namespace mf::kernel {

void syrk(ColumnPanel<const double> x, PackedLower<> c, std::vector<double>& scratch) {
    // Copying X into tiles pays off only for large fronts
    if (x.rows >= 512 && x.cols >= 8) {
        syrk_tiled(x, c, scratch);
    } else {
        syrk_direct(x, c);
    }
}

void syrk(ColumnPanel<const double> x, const double* signs, PackedLower<> c, std::vector<double>& scratch) {
    if (x.rows >= 64 && x.cols > 1) {
        syrk_tiled(x, signs, c, scratch);
    } else {
        syrk_direct(x, signs, c);
    }
}

} // namespace mf::kernel
