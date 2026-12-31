#pragma once

#include "femf/detail/memory.h"
#include "femf/ldlt_factor.h"
#include "femf/profile.h"
#include "math/packed_lower.h"
#include "solve/engine/multifrontal_engine.h"

#include <cstddef>
#include <vector>

namespace mf::ldlt {

// A front, and later the part of it that its parent has to add
struct Front : engine::PackedContribution {
    std::vector<int> rows;
};

// Pivots of one front and what is counted while they are eliminated. With one
// thread the multipliers go directly into the arrays of the factor.
struct FrontRecord {
    std::vector<LDLTPivot>       pivots;
    memory::UninitializedIndices lower_rows;
    memory::UninitializedValues  lower_values;

    std::size_t width             = 0;
    std::size_t delays            = 0;
    std::size_t panels            = 0;
    std::size_t normalized_pivots = 0;
    std::size_t fast_pivots       = 0;
    std::size_t fallback_searches = 0;
    bool        relaxed           = false;
};

// Buffers of the elimination. Their content is only valid inside one step.
struct Scratch {
    std::vector<double>        scaled_panel, signed_panel, signs, schur;
    std::vector<const double*> columns;
    std::vector<double>        batch, batch_inverse, batch_d, batch_signs;
    std::vector<double*>       batch_columns;
};

// Data shared by all fronts of one factorization
struct Factorization {
    LDLTFactor&          factor;
    const GeneralMatrix& input;
    const Symbolic&      symbolic;
    Profile* const       profile;
    const bool           serial;

    std::vector<std::size_t>           lower_start; // first entry of each column on or below the diagonal
    engine::MultifrontalEngine<Front>  driver;
    std::vector<FrontRecord>           records;
    std::vector<std::vector<int>>      positions; // per thread, row to index in the front
    Scratch                            scratch;   // with one thread, reused by all fronts

    Factorization(LDLTFactor& factor, const GeneralMatrix& input, const Symbolic& symbolic, int max_width);

    // Columns of the supernode that ends at owner, from the bottom
    std::vector<int> members(int owner) const;
};

// Collect the original entries and the contributions of the children
Front assemble_front(Factorization& run, int owner, const std::vector<int>& members, Stopwatch& watch);

// Hand the rows that are not eliminated to the parent, or check them at a root
void export_contribution(Factorization& run, int owner, Front& front, const std::vector<int>& active);

// Put the pivots of all fronts into the factor, and prepare the parallel solve
void collect_pivots(Factorization& run);

} // namespace mf::ldlt
