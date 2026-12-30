#pragma once
#include "general_matrix.h"

namespace mf::qr_detail {
// Deterministic separator-first decomposition of the implicit column
// intersection graph. Returns postordered CCOLAMD constraint groups.
std::vector<int> refined_nd_groups(const GeneralMatrix& a,
                                   const std::vector<std::size_t>& row_ptr,
                                   int leaf_size);
}
