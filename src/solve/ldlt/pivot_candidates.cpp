#include "solve/ldlt/pivot_candidates.h"

#include "kernel/blas1/amax.h"
#include "kernel/blas1/axpy_active.h"
#include "kernel/blas2/gemv.h"
#include "math/finite.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mf {

PivotCandidates::PivotCandidates(PackedLower<> front, const PivotPanel& panel)
    : front_(front),
      panel_(panel),
      diagonal_(panel.dim),
      values_(static_cast<std::size_t>(cached_rows) * panel.dim),
      work_(panel.dim),
      slot_(panel.dim, -1) {
    row_.fill(-1);
    for (int r = 0; r < panel.dim; ++r) { diagonal_[r] = front_(r, r); }
}

int PivotCandidates::refresh(std::span<const int> active, std::size_t count) {
    const auto wanted = active.first(std::min<std::size_t>(cached_rows, count));
    for (int r : row_) {
        if (r >= 0 && std::find(wanted.begin(), wanted.end(), r) == wanted.end()) { erase(r); }
    }
    int computed = 0;
    for (int r : wanted) {
        if (slot_[r] >= 0) { continue; }
        const int     slot = static_cast<int>(std::find(row_.begin(), row_.end(), -1) - row_.begin());
        compute(r, active, cached(slot));
        row_[slot] = r;
        slot_[r]   = slot;
        ++computed;
    }
    return computed;
}

void PivotCandidates::apply(std::span<const int> active, int first_pivot, int count) {
    for (int p = first_pivot; p < first_pivot + count; ++p) {
        const double* const left  = panel_.l().col(p);
        const double* const right = panel_.r().col(p);
        for (int r : active) {
            diagonal_[r] -= left[r] * right[r];
            if (!all_finite(diagonal_[r])) { throw std::runtime_error("Nonfinite LDLT cached diagonal"); }
        }
        for (int slot = 0; slot < cached_rows; ++slot) {
            if (row_[slot] >= 0 && !kernel::axpy_active(active, -left[row_[slot]], right, cached(slot))) {
                throw std::runtime_error("Nonfinite LDLT cached candidate row");
            }
        }
    }
}

void PivotCandidates::erase(int r) {
    if (slot_[r] < 0) { return; }
    row_[slot_[r]] = -1;
    slot_[r]       = -1;
}

void PivotCandidates::clear_rows() {
    for (int r : row_) {
        if (r >= 0) { slot_[r] = -1; }
    }
    row_.fill(-1);
}

void PivotCandidates::load_diagonal(std::span<const int> active) {
    for (int r : active) { diagonal_[r] = front_(r, r); }
}

double PivotCandidates::operator()(int r, int c) const {
    if (r == c) { return diagonal_[r]; }
    if (slot_[r] >= 0) { return cached(slot_[r])[c]; }
    if (slot_[c] >= 0) { return cached(slot_[c])[r]; }
    double              value = stored(r, c);
    const double* const left  = panel_.left.data() + r;
    const double* const right = panel_.right.data() + c;
    for (int p = 0; p < panel_.rank; ++p) {
        const std::size_t offset = static_cast<std::size_t>(p) * panel_.dim;
        value -= left[offset] * right[offset];
    }
    if (!all_finite(value)) { throw std::runtime_error("Nonfinite blocked LDLT candidate"); }
    return value;
}

void PivotCandidates::row(int r, std::span<const int> columns, double* out) const {
    if (slot_[r] >= 0) {
        const double* const values = cached(slot_[r]);
        for (int c : columns) { out[c] = values[c]; }
    } else {
        compute(r, columns, out);
        // Use the kept rows where they hold the same entry
        for (int slot = 0; slot < cached_rows; ++slot) {
            const int c = row_[slot];
            if (c >= 0 && std::binary_search(columns.begin(), columns.end(), c)) { out[c] = cached(slot)[r]; }
        }
    }
    if (std::binary_search(columns.begin(), columns.end(), r)) { out[r] = diagonal_[r]; }
}

bool PivotCandidates::dominates(std::span<const int> active, int r, double tolerance) {
    // Most rejected candidates fail early, so read the row in short pieces
    constexpr std::size_t piece     = 32;
    const double          magnitude = std::abs(diagonal_[r]);
    for (std::size_t first = 0; first < active.size(); first += piece) {
        const auto columns = active.subspan(first, std::min(piece, active.size() - first));
        if (magnitude < tolerance * kernel::amax(columns, read(r, columns))) { return false; }
    }
    return true;
}

PivotCandidates::Coupling PivotCandidates::strongest_coupling(std::span<const int> candidates) {
    Coupling result;
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        const auto          columns = candidates.first(i);
        const double* const values  = read(candidates[i], columns);
        if (!(kernel::amax(columns, values) > result.magnitude)) { continue; }
        for (int c : columns) {
            if (std::abs(values[c]) > result.magnitude) { result = {c, candidates[i], std::abs(values[c])}; }
        }
    }
    return result;
}

const double* PivotCandidates::read(int r, std::span<const int> columns) {
    if (slot_[r] >= 0) { return cached(slot_[r]); }
    row(r, columns, work_.data());
    return work_.data();
}

void PivotCandidates::compute(int r, std::span<const int> columns, double* out) const {
    for (int c : columns) { out[c] = stored(r, c); }
    if (!kernel::gemv(panel_.r(), panel_.left.data() + r, panel_.dim, columns, out)) {
        throw std::runtime_error("Nonfinite blocked LDLT candidate");
    }
}

} // namespace mf
