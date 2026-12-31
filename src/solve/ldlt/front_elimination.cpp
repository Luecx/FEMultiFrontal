#include "solve/ldlt/front_elimination.h"
#include "kernel/blas3/gemmt.h"
#include "kernel/blas3/syrk.h"
#include "math/finite.h"
#include "math/pivot_root.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>

namespace mf::ldlt {

FrontElimination::FrontElimination(Factorization& run, int owner, Front& front, Stopwatch& watch)
    : factor_(run.factor), profile_(run.profile), watch_(watch), front_(front), record_(run.records[owner]),
      owner_(owner), width_(static_cast<int>(front.rows.size())),
      lower_rows_(run.serial ? run.factor.lower_rows : record_.lower_rows),
      lower_values_(run.serial ? run.factor.lower_values : record_.lower_values),
      scratch_(run.serial ? run.scratch : own_scratch_), active_(width_), panel_(width_, run.factor.block_size),
      current_(front.lower(), panel_) {
    std::iota(active_.begin(), active_.end(), 0);
    record_.pivots.reserve(run.driver.groups.width[owner]);
    watch_.lap(Phase::CacheSetup);
}

void FrontElimination::run() {
    while (!active_.empty()) {
        // Limit a panel's rank; a 2x2 pivot must not straddle its boundary.
        if (panel_.rank >= factor_.block_size - 1) { flush(); }
        const auto eligible_end = std::upper_bound(
            active_.begin(), active_.end(), owner_,
            [&](int id, int local) { return id < front_.rows[local]; });
        const auto candidates = static_cast<std::size_t>(eligible_end - active_.begin());
        if (candidates == 0) { break; }

        if (panel_.rank == 0) {
            const int columns = std::min(static_cast<int>(candidates), factor_.block_size - 1);
            if (columns >= 4 && eliminate_batch(columns)) { continue; }
        }

        const int refreshed = current_.refresh(active_, candidates);
        if (profile_) { profile_->add(Counter::CacheRows, refreshed); }
        watch_.lap(Phase::CacheRefresh);

        const Pivot pivot = find_pivot(candidates);
        watch_.lap(Phase::PivotSearch);
        if (pivot.size == 0) { break; }
        eliminate(pivot);
    }
    flush();
}

FrontElimination::Pivot FrontElimination::find_pivot(std::size_t candidates) {
    // Most structural FE pivots are found among the first candidates.
    // Each one is tested against the ENTIRE active row (including
    // delayed update variables), not only the panel.
    const std::size_t lookahead = std::min<std::size_t>(candidates,PivotCandidates::cached_rows);
    for (std::size_t i = 0; i < lookahead; ++i) {
        const int r = active_[i];
        if (std::abs(current_.diagonal(r)) > factor_.rank_tolerance &&
            current_.dominates(active_,r,factor_.pivot_tolerance)) {
            ++record_.fast_pivots;
            return {1, {r, -1}};
        }
    }
    ++record_.fallback_searches;
    int    pivot = -1;
    double best = factor_.rank_tolerance;
    // The lookahead candidates have already failed the same test.
    // Take the largest stable pivot of the remaining candidates.
    // The subsequent 2x2 search still considers every candidate.
    for (std::size_t i = lookahead; i < candidates; ++i) {
        const int r = active_[i];
        const double magnitude = std::abs(current_.diagonal(r));
        if (magnitude > best && current_.dominates(active_,r,factor_.pivot_tolerance)) {
            pivot = r;
            best = magnitude;
        }
    }
    if (pivot != -1) { return {1, {pivot, -1}}; }

    // A sufficiently stable 2x2 block handles zero-diagonal saddle
    // systems without perturbations or a positive-definiteness guess.
    if (candidates >= 2) {
        const auto [a,b,strongest] =
            current_.strongest_coupling(std::span(active_).first(candidates));
        if (a != -1 && strongest > factor_.rank_tolerance) {
            const auto block = PivotBlock::symmetric(current_(a,a),current_(b,b),current_(a,b));
            const PivotInverse inverse = block.inverse();
            double growth = 0.0;
            if (block.eigenvalues().min_abs() > factor_.rank_tolerance) {
                for (int r : active_) {
                    if (r == a || r == b) { continue; }
                    const auto [x,y] = inverse.solve(current_(r,a),current_(r,b));
                    growth = std::max({growth,std::abs(x),std::abs(y)});
                }
                if (growth <= 1.0/factor_.pivot_tolerance) { return {2, {a, b}}; }
            }
        }
    }
    return {};
}

void FrontElimination::eliminate(const Pivot& pivot) {
    const auto& pivots = pivot.index;
    const int count = pivot.size;
    LDLTPivot block;
    block.d = count == 1 ? PivotBlock::scalar(current_(pivots[0],pivots[0])) :
        PivotBlock::symmetric(current_(pivots[0],pivots[0]),current_(pivots[1],pivots[1]),
                              current_(pivots[0],pivots[1]));
    block.lower_begin = lower_rows_.size();
    block.value_begin = lower_values_.size();
    for (int p = 0; p < count; ++p) { block.rows[p] = front_.rows[pivots[p]]; }
    const auto root = pivot_root(block.d);
    const PivotInverse inverse = block.d.inverse();
    block.normalized = root.has_value();

    // Make room for the new scalar columns. current() still sees only
    // previously accepted pivots until panel.rank is incremented.
    const int base_rank = panel_.rank;
    panel_.append(count);
    for (int p = 0; p < count; ++p) {
        current_.row(pivots[p],active_,panel_.right.data()+static_cast<std::size_t>(base_rank+p)*width_);
    }
    const auto base = static_cast<std::size_t>(base_rank) * width_;
    double* const left = panel_.left.data() + base;
    const double* const right = panel_.right.data() + base;
    for (int r : active_) {
        if (r == pivots[0] || (count == 2 && r == pivots[1])) { continue; }
        // Symmetric pivot-to-row couplings were already evaluated
        // above for the panel's right factor. Reuse them instead of
        // recomputing current() and its rank-dependent dot product.
        const double x = right[r];
        const double y = count == 2 ? right[width_ + r] : 0.0;
        const auto [l0,l1] = inverse.solve(x,y);
        if (l0 != 0.0 || l1 != 0.0) {
            left[r] = l0;
            if (count == 2) { left[width_+r] = l1; }
            lower_rows_.push_back(front_.rows[r]);
            const auto stored = root ? root->times_b(l0,l1) : std::array<double,2>{l0,l1};
            lower_values_.push_back(stored[0]);
            if (count==2) { lower_values_.push_back(stored[1]); }
        }
    }
    panel_.rank += count;
    watch_.lap(Phase::Panel);

    active_.erase(std::remove_if(active_.begin(), active_.end(), [&](int r) {
        return r == pivots[0] || (count == 2 && r == pivots[1]);
    }),active_.end());
    for (int p=0;p<count;++p) { current_.erase(pivots[p]); }
    watch_.lap(Phase::PivotRecords);

    current_.apply(active_,base_rank,count);
    watch_.lap(Phase::CacheApply);

    block.lower_count = lower_rows_.size() - block.lower_begin;
    record_.pivots.push_back(block);
    watch_.lap(Phase::PivotRecords);
}

// Store the panel as W with D = +-1, so that a large update can use syrk.
// Not possible if the rows have holes or a pivot block has no usable root.
bool FrontElimination::normalize_panel() {
    if (active_.size() < 512 || panel_.rank < 8 ||
        active_.back() - active_.front() + 1 != static_cast<int>(active_.size())) { return false; }
    std::size_t first_block = record_.pivots.size();
    int block_rank = 0;
    while (block_rank < panel_.rank && first_block > 0) {
        block_rank += record_.pivots[--first_block].d.size;
    }
    if (block_rank != panel_.rank) { return false; }

    const int count=static_cast<int>(active_.size());
    const int first=active_.front();
    scratch_.scaled_panel.resize(static_cast<std::size_t>(count)*panel_.rank);
    auto& columns=scratch_.columns;
    auto& signs=scratch_.signs;
    columns.resize(panel_.rank);
    signs.resize(panel_.rank);
    int p=0;
    for (std::size_t i=first_block;i<record_.pivots.size();++i) {
        const auto& block=record_.pivots[i];
        const auto root=pivot_root(block.d);
        if (!root) { return false; }
        const double* l0=panel_.left.data()+static_cast<std::size_t>(p)*width_+first;
        double* w0=scratch_.scaled_panel.data()+static_cast<std::size_t>(p)*count;
        columns[p]=w0;
        signs[p]=root->signs[0];
        if (block.d.size==1) {
            for (int r=0;r<count;++r) { w0[r]=l0[r]*root->b.m00; }
        } else {
            const double* l1=l0+width_;
            double* w1=w0+count;
            columns[p+1]=w1;
            signs[p+1]=root->signs[1];
            for (int r=0;r<count;++r) {
                const auto [x,y]=root->times_b(l0[r],l1[r]);
                w0[r]=x;
                w1[r]=y;
            }
        }
        p+=block.d.size;
    }
    return true;
}

// Subtract the panel from the front and start a new one
void FrontElimination::flush() {
    if (panel_.rank == 0) { return; }
    const bool normalized = normalize_panel();
    if (normalized) {
        kernel::syrk({scratch_.columns.data(), static_cast<int>(active_.size()), panel_.rank}, scratch_.signs.data(),
                     {front_.values.data(), front_.origin + active_.front()}, scratch_.schur);
    } else {
        kernel::gemmt(panel_.l(), panel_.r(), active_, front_.lower(), scratch_.schur);
    }
    watch_.lap(Phase::Schur);
    ++record_.panels;
    panel_.clear();
    current_.clear_rows();
    if (normalized) {
        // The kept diagonal used other arithmetic, so read it from the front
        // again. Not needed if no candidate is left.
        for (int r : active_) {
            if (!all_finite(front_.lower()(r, r))) {
                throw std::runtime_error("Nonfinite LDLT flushed batch diagonal");
            }
        }
        if (!active_.empty() && front_.rows[active_.front()] <= owner_) { current_.load_diagonal(active_); }
    }
    watch_.lap(Phase::CacheRefresh);
}

} // namespace mf::ldlt
