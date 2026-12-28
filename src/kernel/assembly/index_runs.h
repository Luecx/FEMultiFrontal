#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace mf::kernel {

// Splits a sorted index map into runs of neighbouring indices, so that a row can
// be moved run by run instead of entry by entry. No runs means that the map is
// too fragmented for this to pay off.
struct IndexRuns {
    // map[source + i] == target + i for i < length
    struct Run {
        int source;
        int target;
        int length;
    };
    std::vector<Run> runs;

    bool empty() const { return runs.empty(); }

    // Find the runs. Gives up and leaves none if there are more than max_runs.
    bool split(std::span<const int> map, std::size_t max_runs) {
        runs.clear();
        const int size = static_cast<int>(map.size());
        if (size == 0) { return false; }
        if (map.back() - map.front() == size - 1) {
            runs.push_back({0, map.front(), size});
            return true;
        }
        for (int first = 0; first < size;) {
            if (runs.size() == max_runs) {
                runs.clear();
                return false;
            }
            int end = first + 1;
            while (end < size && map[end] == map[end - 1] + 1) { ++end; }
            runs.push_back({first, map[first], end - first});
            first = end;
        }
        return true;
    }

    // Find the runs if at least three quarters of the map lie in runs of eight
    // or more indices
    bool split_if_long(std::span<const int> map) {
        runs.clear();
        const int size = static_cast<int>(map.size());
        if (size < 32 || !split(map, std::max(2, size / 8))) { return false; }
        int covered = 0;
        for (const Run& run : runs) {
            if (run.length >= 8) { covered += run.length; }
        }
        if (covered < size * 3 / 4) { runs.clear(); }
        return !runs.empty();
    }
};

} // namespace mf::kernel
