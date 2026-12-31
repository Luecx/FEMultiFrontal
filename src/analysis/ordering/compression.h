#pragma once

#include "analysis/ordering/adjacency.h"
#include "analysis/ordering/graph.h"

#include <vector>

namespace mf {
class Stopwatch;
}

namespace mf::ordering {

// Graph of the supervariables. The unknowns of supervariable s are
// members[member_ptr[s] .. member_ptr[s + 1]), in ascending order.
struct CompressedGraph {
    Graph            graph;
    std::vector<int> member_ptr;
    std::vector<int> members;
};

// Merge unknowns with equal or nearly equal neighbors into supervariables
CompressedGraph compress(const Adjacency& pattern, int threads, Stopwatch& watch);

} // namespace mf::ordering
