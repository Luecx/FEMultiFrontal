#pragma once

#include <cstddef>
#include <vector>

namespace mf::engine {

// Ranges index numerical elimination units, not original variable IDs.
// A unit is an entire pivot block (LDLT) or scalar column (LLT).
struct SolveRange {
    std::size_t begin=0, end=0;
};
struct SolvePlan {
    int requested_threads=1;
    std::vector<std::vector<SolveRange>> subtrees;
    std::vector<SolveRange> separator;
    // Used to validate actual numerical dependencies after dynamic pivoting.
    // -1 means separator; nonnegative IDs identify disjoint task buckets.
    std::vector<int> unit_group;
    bool parallel() const { return subtrees.size()>1; }
};

} // namespace mf::engine
