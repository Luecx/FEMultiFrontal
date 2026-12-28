#include "kernel/assembly/extract_panel.h"

#include "kernel/assembly/transfer_panel.h"

namespace mf::kernel {

void extract_panel(PackedLower<const double> from, ColumnPanel<double> to) { transfer_panel<false, 0>(from, to); }

} // namespace mf::kernel
