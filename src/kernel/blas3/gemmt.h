#pragma once

#include "math/packed_lower.h"
#include "math/panel.h"

#include <span>
#include <vector>

namespace mf::kernel {

// C -= L * R^T for the lower triangle of C, where the product is known to be
// symmetric. Only the rows and columns listed in active are updated, all other
// entries of C stay as they are. active is sorted and may have holes, L and R
// are indexed like C. Throws if a result is not finite. scratch is working
// memory that the caller keeps between calls.
void gemmt(Panel<const double> l, Panel<const double> r, std::span<const int> active, PackedLower<> c,
           std::vector<double>& scratch);

} // namespace mf::kernel
