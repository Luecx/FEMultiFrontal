#include "kernel/blas3/gemmt_rows.h"

#include "kernel/blas2/gemv.h"

#include <cstddef>
#include <stdexcept>

namespace mf::kernel {

void gemmt_rows(Panel<const double> l, Panel<const double> r, std::span<const int> active, PackedLower<> c) {
    for (std::size_t i = 0; i < active.size(); ++i) {
        const int row = active[i];
        if (!gemv(r, l.data + row, l.stride, active.first(i + 1), c.row(row))) {
            throw std::runtime_error("Nonfinite gemmt update");
        }
    }
}

} // namespace mf::kernel
