/**
 * @file assembly.cpp
 * @brief Compares the kernels of assembly/ with plain loops. The results have to be identical.
 */
#include "kernel/assembly/add_panel.h"
#include "kernel/assembly/extend_add.h"
#include "kernel/assembly/extract_panel.h"
#include "kernel/assembly/index_runs.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace mf;

static void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

static std::vector<double> wave(std::size_t n, double step) {
    std::vector<double> result(n);
    for (std::size_t i = 0; i < n; ++i) { result[i] = std::sin(step * static_cast<double>(i) + 0.3); }
    return result;
}

// map[i] = first + i, with `gap` skipped indices after every `run` indices
static std::vector<int> make_map(int size, int first, int run, int gap) {
    std::vector<int> map(size);
    for (int i = 0; i < size; ++i) { map[i] = first + i + i / run * gap; }
    return map;
}

static void check_index_runs(const std::vector<int>& map, bool expected) {
    kernel::IndexRuns runs;
    require(runs.split_if_long(map) == expected && runs.empty() != expected, "wrong choice between runs and entries");
    if (!runs.split(map, map.size())) {
        require(map.empty(), "map is not split");
        return;
    }
    std::vector<int> joined;
    for (const auto& run : runs.runs) {
        require(run.source == static_cast<int>(joined.size()), "runs are not adjacent");
        for (int i = 0; i < run.length; ++i) { joined.push_back(run.target + i); }
    }
    require(joined == map, "runs differ from the map");
    const std::size_t count = runs.runs.size();
    require(runs.split(map, count), "the largest allowed number of runs is rejected");
    require(count == 1 || !runs.split(map, count - 1), "too many runs are accepted");
}

static void check_lower(const std::vector<int>& map, int child_origin, int parent_origin, bool in_runs) {
    const int           n           = static_cast<int>(map.size());
    const int           parent_size = n ? map.back() + 5 : 5;
    const auto          child       = wave(packed_size(child_origin + n + 3), 0.7);
    std::vector<double> actual      = wave(packed_size(parent_origin + parent_size), 0.2);
    std::vector<double> expected    = actual;
    const PackedLower   from{child.data(), child_origin};
    const PackedLower   to{expected.data(), parent_origin};
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c <= r; ++c) { to(map[r], map[c]) += from(r, c); }
    }
    require(kernel::extend_add(from, map, PackedLower{actual.data(), parent_origin}) == in_runs, "wrong path");
    require(actual == expected, "lower extend_add mismatch");
}

static void check_rectangle(const std::vector<int>& rows, const std::vector<int>& columns) {
    const int              nr = static_cast<int>(rows.size()), nc = static_cast<int>(columns.size());
    const int              parent_rows = nr ? rows.back() + 3 : 3, parent_columns = nc ? columns.back() + 3 : 3;
    const auto             child    = wave(static_cast<std::size_t>(nr) * (nc + 2), 0.7);
    std::vector<double>    actual   = wave(static_cast<std::size_t>(parent_rows) * parent_columns, 0.2);
    std::vector<double>    expected = actual;
    const RowPanel<const double> from{child.data(), nr, nc, nc + 2};
    const RowPanel<double>       to{expected.data(), parent_rows, parent_columns, parent_columns};
    for (int r = 0; r < nr; ++r) {
        for (int c = 0; c < nc; ++c) { to(rows[r], columns[c]) += from(r, c); }
    }
    kernel::extend_add(from, rows, columns, {actual.data(), parent_rows, parent_columns, parent_columns});
    require(actual == expected, "rectangular extend_add mismatch");
}

static void check_panels(int size, int width, int origin) {
    const auto        packed = wave(packed_size(origin + size), 0.7);
    const PackedLower from{packed.data(), origin};
    for (bool add : {true, false}) {
        // One guard entry behind every column
        std::vector<std::vector<double>> actual(width), expected(width);
        std::vector<double*>             columns(width);
        for (int j = 0; j < width; ++j) {
            actual[j] = expected[j] = wave(size - j + 1, 0.1 * (j + 1));
            columns[j]              = actual[j].data();
            for (int r = j; r < size; ++r) {
                if (!add) { expected[j][r - j] = from(r, j); }
                if (add && j > 0) { expected[j][r - j] += from(r - 1, j - 1); }
            }
        }
        const ColumnPanel<double> to{columns.data(), size, width};
        add ? kernel::add_panel(from, to) : kernel::extract_panel(from, to);
        require(actual == expected, add ? "add_panel mismatch" : "extract_panel mismatch");
    }
}

int main() {
    try {
        struct Case {
            std::vector<int> map;
            bool             in_runs;
        };
        const std::vector<Case> cases{
            {{}, false},                       // empty
            {{4}, false},                      // single entry
            {make_map(31, 6, 1000, 0), false}, // too short
            {make_map(35, 6, 1000, 0), true},  // one run with a remainder
            {make_map(128, 17, 1000, 0), true},
            {make_map(96, 3, 48, 9), true},   // two runs
            {make_map(128, 5, 1, 2), false},  // no neighbours
            {make_map(95, 7, 7, 1), false},   // short runs
        };
        for (const auto& [map, in_runs] : cases) {
            check_index_runs(map, in_runs);
            for (int parent_origin : {0, 7, 29}) {
                for (int child_origin : {0, 11}) { check_lower(map, child_origin, parent_origin, in_runs); }
            }
            for (const auto& other : cases) { check_rectangle(other.map, map); }
        }
        for (int size : {1, 2, 3, 4, 5, 8, 11, 17, 40}) {
            for (int width = 1; width <= size; ++width) {
                for (int origin : {0, 5}) { check_panels(size, width, origin); }
            }
        }
        std::cout << "PASS: assembly kernels\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
