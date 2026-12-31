/**
 * @file pivot_candidates.cpp
 * @brief Compares PivotCandidates with a dense matrix that is updated after every pivot.
 */
#include "solve/ldlt/pivot_candidates.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

using namespace mf;

static void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

static bool close(double actual, double expected) {
    return std::abs(actual - expected) <= 1e-10 * std::max(1.0, std::abs(expected));
}

// n rows, of which the first `eligible` are candidates. Every pivot is the
// `position`-th candidate, so that rows with and without a kept copy are used.
static void check_front(int n, int eligible, std::size_t position) {
    std::mt19937                           random(static_cast<unsigned>(n * 100 + eligible));
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<double>                    values(packed_size(n));
    std::vector<double>                    dense(static_cast<std::size_t>(n) * n);
    const PackedLower<>                    front{values.data()};
    auto entry = [&](int r, int c) -> double& { return dense[static_cast<std::size_t>(r) * n + c]; };
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c <= r; ++c) {
            const double value = r == c ? 3.0 + uniform(random) : uniform(random);
            front(r, c) = entry(r, c) = entry(c, r) = value;
        }
    }

    std::vector<int> active(n);
    std::iota(active.begin(), active.end(), 0);
    PivotPanel      panel(n, eligible);
    PivotCandidates candidates(front, panel);
    for (int count = eligible; count > 0; --count) {
        candidates.refresh(active, count);
        require(candidates.refresh(active, count) == 0, "kept rows are computed again");

        std::vector<double> row(n);
        for (int r : active) {
            candidates.row(r, active, row.data());
            double maximum = 0.0;
            for (int c : active) {
                require(close(row[c], entry(r, c)), "row mismatch");
                require(close(candidates(r, c), entry(r, c)), "entry mismatch");
                maximum = std::max(maximum, std::abs(entry(r, c)));
            }
            require(close(candidates.diagonal(r), entry(r, r)), "diagonal mismatch");
            const double ratio = std::abs(entry(r, r)) / maximum;
            require(candidates.dominates(active, r, 0.999 * ratio), "stable pivot rejected");
            require(!candidates.dominates(active, r, 1.001 * ratio), "unstable pivot accepted");
        }

        const auto coupling = candidates.strongest_coupling(std::span(active).first(count));
        double     maximum  = 0.0;
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < i; ++j) { maximum = std::max(maximum, std::abs(entry(active[i], active[j]))); }
        }
        require(close(coupling.magnitude, maximum), "largest coupling mismatch");
        require((coupling.a == -1) == (count == 1), "coupling of a single candidate");
        if (count > 1) {
            require(coupling.a < coupling.b, "coupling is not sorted");
            require(close(std::abs(entry(coupling.a, coupling.b)), maximum), "coupling position mismatch");
        }

        // Eliminate one candidate in the panel and in the dense matrix
        const int    pivot = active[std::min<std::size_t>(position, count - 1)];
        const double d     = entry(pivot, pivot);
        const int    rank  = panel.rank;
        panel.append(1);
        double* const right = panel.right.data() + static_cast<std::size_t>(rank) * n;
        double* const left  = panel.left.data() + static_cast<std::size_t>(rank) * n;
        candidates.row(pivot, active, right);
        for (int r : active) { left[r] = right[r] / d; }
        panel.rank += 1;
        active.erase(std::find(active.begin(), active.end(), pivot));
        for (int r : active) {
            for (int c : active) { entry(r, c) -= entry(r, pivot) * entry(pivot, c) / d; }
        }
        candidates.erase(pivot);
        candidates.apply(active, rank, 1);
    }
}

static void check_ties_and_errors() {
    std::vector<double> values(packed_size(3), 0.0);
    const PackedLower<> front{values.data()};
    const std::vector<int> active{0, 1, 2};
    PivotPanel             panel(3, 1);
    require(PivotCandidates(front, panel).strongest_coupling(active).a == -1, "zero front has a coupling");
    front(1, 0) = 2.0;
    front(2, 0) = -2.0;
    const auto coupling = PivotCandidates(front, panel).strongest_coupling(active);
    require(coupling.a == 0 && coupling.b == 1, "the first of two equal couplings must win");

    front(2, 1) = std::numeric_limits<double>::quiet_NaN();
    bool rejected = false;
    try {
        PivotCandidates(front, panel).strongest_coupling(active);
    } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "nonfinite entry accepted");
}

int main() {
    try {
        for (std::size_t position : {0, 3, 11}) {
            check_front(1, 1, position);
            check_front(9, 9, position);
            check_front(40, 25, position);
            check_front(90, 20, position);
        }
        check_ties_and_errors();
        std::cout << "PASS: LDLT pivot candidates\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
