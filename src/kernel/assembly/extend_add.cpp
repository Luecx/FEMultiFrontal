#include "kernel/assembly/extend_add.h"

#include "kernel/assembly/extend_add_row.h"

namespace mf::kernel {

bool extend_add(PackedLower<const double> child, std::span<const int> map, PackedLower<double> parent) {
    IndexRuns  runs;
    const bool in_runs = runs.split_if_long(map);
    const int  n       = static_cast<int>(map.size());
    for (int r = 0; r < n; ++r) { extend_add_row(r + 1, child.row(r), map.data(), runs, parent.row(map[r])); }
    return in_runs;
}

bool extend_add(RowPanel<const double> child, std::span<const int> rows, std::span<const int> columns,
                RowPanel<double> parent) {
    IndexRuns  runs;
    const bool in_runs = runs.split_if_long(columns);
    const int  n       = static_cast<int>(columns.size());
    for (int r = 0; r < static_cast<int>(rows.size()); ++r) {
        extend_add_row(n, child.row(r), columns.data(), runs, parent.row(rows[r]));
    }
    return in_runs;
}

} // namespace mf::kernel
