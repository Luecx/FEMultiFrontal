#include "kernel/assembly/add_panel.h"

#include "kernel/assembly/transfer_panel.h"

namespace mf::kernel {

void add_panel(PackedLower<const double> from, ColumnPanel<double> to) { transfer_panel<true, 1>(from, to); }

} // namespace mf::kernel
