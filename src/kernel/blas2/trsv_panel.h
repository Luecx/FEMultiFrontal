#pragma once

#include "math/panel.h"

namespace mf::kernel {

// Forward solve with up to eight neighbouring columns of a sparse factor that
// share one list of rows: solve with the leading triangle, then subtract the
// remaining rows from work. rows is sorted and has l.rows entries, column j
// starts at its diagonal in row rows[j]. If rhs is given, its entries are
// added to work just before each pivot is solved.
void trsv_panel(ColumnPanel<const double> l, const int* rows, double* work, const double* rhs);

// The same for columns without their diagonal, which is passed separately. The
// first pivot is not part of rows either, so that rows has l.rows - 1 entries.
void trsv_panel(ColumnPanel<const double> l, const double* diagonal, int first_pivot, const int* rows, double* work);

} // namespace mf::kernel
