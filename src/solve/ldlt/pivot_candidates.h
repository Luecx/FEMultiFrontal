#pragma once

#include "solve/ldlt/pivot_panel.h"
#include "math/packed_lower.h"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace mf {

// Current entries of a front during the LDLT pivot search: the stored front
// minus the pivots of the panel, which reach the front only when the panel is
// flushed. The diagonal and the rows of the first few candidates are kept up to
// date, all other entries are computed when they are needed.
//
// active is always the sorted list of rows that are not eliminated yet.
class PivotCandidates {
public:
    static constexpr int cached_rows = 8;

    PivotCandidates(PackedLower<> front, const PivotPanel& panel);

    // Keep the rows of the first candidates. count is the number of candidates.
    // Returns how many rows had to be computed.
    int refresh(std::span<const int> active, std::size_t count);

    // Subtract the pivots first_pivot .. first_pivot+count-1 of the panel
    void apply(std::span<const int> active, int first_pivot, int count);

    // Forget an eliminated row
    void erase(int r);

    // Forget all rows, and read the diagonal from the front again
    void clear_rows();
    void load_diagonal(std::span<const int> active);

    // Single entries
    double diagonal(int r) const { return diagonal_[r]; }
    double operator()(int r, int c) const;

    // Write entry (r, c) to out[c] for every c in columns, which is sorted
    void row(int r, std::span<const int> columns, double* out) const;

    // Whether |(r, r)| >= tolerance * |(r, c)| for every c in active
    bool dominates(std::span<const int> active, int r, double tolerance);

    // Largest entry off the diagonal, with a before b in candidates. The first
    // one wins if several are equal. a and b are -1 if all entries are zero.
    struct Coupling {
        int    a = -1, b = -1;
        double magnitude = 0.0;
    };
    Coupling strongest_coupling(std::span<const int> candidates);

private:
    // Entries (r, c) for every c in columns, either the kept row or work_
    const double* read(int r, std::span<const int> columns);

    // Read a row from the front and subtract the panel
    void compute(int r, std::span<const int> columns, double* out) const;

    double*       cached(int slot) { return values_.data() + static_cast<std::size_t>(slot) * panel_.dim; }
    const double* cached(int slot) const { return values_.data() + static_cast<std::size_t>(slot) * panel_.dim; }
    double&       stored(int r, int c) const { return r >= c ? front_(r, c) : front_(c, r); }

    PackedLower<>                front_;
    const PivotPanel&            panel_;
    std::vector<double>          diagonal_;
    std::vector<double>          values_; // cached rows, one after the other
    std::vector<double>          work_;   // one row during a search
    std::vector<int>             slot_;   // cached row of each index, or -1
    std::array<int, cached_rows> row_;    // index of each cached row, or -1
};

} // namespace mf
