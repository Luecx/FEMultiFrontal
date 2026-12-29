#pragma once

#include "math/packed_lower.h"
#include "math/panel.h"

#include <span>

namespace mf::kernel {

// Add the contribution of a child to its parent front. Row or column i of the
// child is row or column map[i] of the parent. The maps are sorted.

// Lower triangles, with the same map for rows and columns. Returns whether the
// rows were moved in runs of neighbouring columns.
bool extend_add(PackedLower<const double> child, std::span<const int> map, PackedLower<double> parent);

// Rectangles, with separate maps for rows and columns
bool extend_add(RowPanel<const double> child, std::span<const int> rows, std::span<const int> columns,
                RowPanel<double> parent);

} // namespace mf::kernel
