#pragma once

#include "math/panel_lower.h"

namespace mf::kernel {

// Forward solve with up to eight neighbouring columns of a sparse factor that
// share one list of rows: solve with the leading triangle, then subtract the
// remaining rows from work. rows is sorted, row r of l belongs to entry rows[r]
// of work. If rhs is given, its entries are added to work just before each pivot
// is solved.
void trsv_panel(PanelLower<const double> l, const int* rows, double* work, const double* rhs);

// The same for columns without their diagonal, which is passed separately. Then l
// is the factor without its first row, which only contains the first pivot:
//
//     first_pivot │ ·
//         rows[0] │ a   ·        l = │ a
//         rows[1] │ b   c            │ b   c
//         rows[2] │ d   e            │ d   e
void trsv_panel(PanelLower<const double> l, const double* diagonal, int first_pivot, const int* rows, double* work);

} // namespace mf::kernel
