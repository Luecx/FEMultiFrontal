#pragma once
#include "general_matrix.h"
namespace mf::qr_detail {
// Group-constrained ordering on the complete input CSC pattern.
// Lower numbered groups must be eliminated before higher numbered groups.
std::vector<int> ccolamd_order(const GeneralMatrix& a,const std::vector<int>& group);
}
