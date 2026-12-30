#pragma once
#include "general_matrix.h"

namespace mf::qr_detail {
// Raw new-to-old column permutation, on the CSC pattern alone.
// The QR symbolic analysis then postorders the column elimination tree.
std::vector<int> colamd_order(const GeneralMatrix& a);
}
