#include "solve/ldlt/factorization.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mf::ldlt {

void export_contribution(Factorization& run, int owner, Front& front, const std::vector<int>& active) {
    const int width = static_cast<int>(front.rows.size());
    const PackedLower lower = front.lower();
    Profile* const profile = run.profile;

    // Root check and inter-front Schur contribution packaging/inheritance.
    // Includes allocations, active-index mapping and triangular copying.
    if (run.symbolic.parent[owner] == -1) {
        double maximum = 0.0;
        for (int r : active) {
            for (int c : active) {
                maximum = std::max(maximum, std::abs(lower(std::max(r,c),std::min(r,c))));
            }
        }
        if (maximum > run.factor.rank_tolerance) {
            throw std::runtime_error(
                "Unresolved nonzero root block: reduce rank/pivot tolerance; rank is not certified");
        }
    } else {
        auto& output = run.driver.contributions[owner];
        for (int r : active) {
            output.rows.push_back(front.rows[r]);
            if (front.rows[r] <= owner) { ++run.records[owner].delays; }
        }
        // Any contiguous tail can travel by ownership transfer. A parent
        // that assembles it by extend-add reads the live origin directly.
        if (!active.empty() &&
            active.size() == static_cast<std::size_t>(width - active.front()) &&
            front.origin + active.front() <= front.stride/2) {
            output.origin = front.origin + active.front();
            output.stride = front.stride;
            output.values = std::move(front.values);
            if (profile) { profile->add(Counter::ContributionsMoved); }
        } else {
            output.stride = static_cast<int>(active.size());
            output.values.reserve(packed_size(active.size()));
            if (!active.empty()) {
                // Active indices are sorted. For each output row, the
                // source lies entirely below the physical diagonal.
                // Avoid repeated max/min for every copied entry.
                const int first_active = active.front();
                const bool contiguous =
                    static_cast<std::size_t>(active.back()-first_active+1) == active.size();
                // Build contiguous active-column runs once, not once per
                // output row. Delayed pivots typically introduce a few
                // holes into otherwise dense suffixes. Use bulk copies for
                // those runs without materializing or zeroing a second front.
                std::vector<std::size_t> run_ends;
                if (!contiguous) {
                    for (std::size_t c=1;c<active.size();++c) {
                        if (active[c]!=active[c-1]+1) { run_ends.push_back(c); }
                    }
                    run_ends.push_back(active.size());
                }
                for (std::size_t r=0; r<active.size(); ++r) {
                    const double* row = lower.row(active[r]);
                    if (contiguous) {
                        output.values.insert(
                            output.values.end(), row+first_active,
                            row+first_active+r+1);
                    } else {
                        std::size_t c=0;
                        for (std::size_t run_end : run_ends) {
                            const std::size_t end=std::min(run_end,r+1);
                            const double* begin=row+active[c];
                            if (end-c==1) {
                                output.values.push_back(*begin);
                            } else {
                                output.values.insert(output.values.end(),begin,begin+(end-c));
                            }
                            c=end;
                            if (c==r+1) { break; }
                        }
                    }
                }
            }
            if (profile) { profile->add(Counter::ContributionEntriesCopied, packed_size(active.size())); }
        }
    }
}

} // namespace mf::ldlt
