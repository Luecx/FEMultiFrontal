#pragma once

#include "solve/ldlt/factorization.h"
#include "solve/ldlt/pivot_candidates.h"
#include "solve/ldlt/pivot_panel.h"

#include <array>
#include <cstddef>
#include <vector>

namespace mf::ldlt {

// Eliminates the variables of one assembled front. Several stable scalar pivots
// are tried at once first. If that fails, single 1x1 or 2x2 pivots are searched
// and collected in a panel, which is subtracted from the front when it is full.
class FrontElimination {
public:
    FrontElimination(Factorization& run, int owner, Front& front, Stopwatch& watch);

    void run();

    // Sorted indices of the rows that are not eliminated
    const std::vector<int>& active() const { return active_; }

private:
    // One 1x1 or 2x2 pivot, size 0 if there is none
    struct Pivot {
        int                size = 0;
        std::array<int, 2> index{-1, -1};
    };

    // Eliminate up to one block of scalar pivots at once. The first stable ones
    // are kept. Returns whether there was at least one.
    bool eliminate_batch(int columns);
    int  count_stable(int columns) const;
    void record_batch(int columns);
    void update_batch(int columns);

    // Eliminate a single pivot among the first candidates of active
    Pivot find_pivot(std::size_t candidates);
    void  eliminate(const Pivot& pivot);

    void flush();
    bool normalize_panel();

    LDLTFactor&  factor_;
    Profile*     profile_;
    Stopwatch&   watch_;
    Front&       front_;
    FrontRecord& record_;
    const int    owner_;
    const int    width_;

    memory::UninitializedIndices& lower_rows_;
    memory::UninitializedValues&  lower_values_;
    Scratch                       own_scratch_; // with several threads
    Scratch&                      scratch_;

    std::vector<int> active_;
    PivotPanel       panel_;
    PivotCandidates  current_;
};

} // namespace mf::ldlt
