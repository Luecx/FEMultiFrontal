/**
 * @file ldlt_factor.cpp
 * @brief Runs the multifrontal LDLT factorization.
 *
 * Every front is assembled, eliminated panel by panel and hands its remaining
 * rows to the parent. The pivots are 1x1 or 2x2 and pass a threshold test.
 * Candidates that do not pass are delayed to the parent. The diagonal is never
 * changed, and nothing assumes a positive definite matrix.
 */
#include "femf/ldlt_factor.h"
#include "solve/ldlt/factorization.h"
#include "solve/ldlt/front_elimination.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mf {

namespace {

// Group exact links and cheaply amalgamate nearly identical unary fronts.
// Relaxed merges admit only a few additional structural rows; branching
// nodes are kept separate so all children are fully assembled first.
// The dense front below always unions the patterns of every member.
// Limit narrow fronts to 32 pivots, retaining the requested maximum
// for wider fronts. The requested supernode size remains a hard cap.
constexpr int small_front_cutoff = 768;

// First entry on or below the diagonal of every column, and the scale of the
// rows and columns
std::vector<std::size_t> equilibrate(const GeneralMatrix& input, std::vector<double>& scale) {
    // Validate exactly mirrored symmetric entries and derive lower CSC starts.
    // Scale rows and columns alike.
    std::vector<std::size_t> lower_start = input.ptr;
    const int n = input.n;
    scale.assign(n, 0.0);
    for (int c = 0; c < n; ++c) {
        for (auto p = lower_start[c]; p < input.ptr[c + 1]; ++p) {
            const int r = input.row[p];
            const double value = input.value[p];
            if (r < c || !std::isfinite(value)) {
                throw std::runtime_error("LDLT requires canonical symmetric values; use from_symmetric");
            }
            if (r > c) {
                auto& mirror = lower_start[r];
                if (mirror >= input.ptr[r+1] || input.row[mirror] != c ||
                    input.value[mirror] != value) {
                    throw std::runtime_error("LDLT requires canonical symmetric values; use from_symmetric");
                }
                ++mirror;
            }
            const double magnitude = std::abs(value);
            scale[r] = std::max(scale[r], magnitude);
            scale[c] = std::max(scale[c], magnitude);
        }
    }
    for (double& s : scale) {
        s = s > 0.0 ? 1.0 / std::sqrt(s) : 1.0;
    }
    return lower_start;
}

} // namespace

ldlt::Factorization::Factorization(LDLTFactor& factor, const GeneralMatrix& input, const Symbolic& symbolic,
                                   int max_width)
    : factor(factor), input(input), symbolic(symbolic), profile(factor.profile), serial(factor.threads == 1),
      lower_start(equilibrate(input, factor.scale)), driver(symbolic, max_width, true, small_front_cutoff),
      records(input.n), positions(factor.threads) {
    driver.prepare_contributions();
    if (serial) {
        // Serial fronts emit multipliers in symbolic postorder. Reserve from
        // the structural pattern, with room for modest fill from delayed pivots.
        const auto capacity = symbolic.row.size() + static_cast<std::size_t>(input.n);
        factor.lower_rows.reserve(capacity);
        factor.lower_values.reserve(capacity);
    }
    if (profile) { profile->prepare(factor.threads); }
}

std::vector<int> ldlt::Factorization::members(int owner) const {
    std::vector<int> result;
    const int width = driver.groups.width[owner];
    if (width == 0) { return result; }
    result.reserve(width);
    for (int node = driver.groups.first[owner];; node = symbolic.parent[node]) {
        result.push_back(node);
        if (node == owner) { break; }
    }
    return result;
}

void LDLTFactor::factorize(const GeneralMatrix& input, const Symbolic& symbolic) {
    if (!input.square()) { throw std::runtime_error("LU/LDLT require a square matrix"); }
    ready = false;
    if (rank_tolerance <= 0.0 || !std::isfinite(rank_tolerance) ||
        pivot_tolerance <= 0.0 || pivot_tolerance > 0.5 ||
        !std::isfinite(pivot_tolerance) || threads < 1 ||
        block_size < 2 || block_size > 256 ||
        symbolic.parent.size() != static_cast<std::size_t>(input.n)) {
        throw std::runtime_error("Invalid blocked LDLT settings");
    }
    const int max_supernode_size = supernode_size == 0 ? block_size : supernode_size;
    if (max_supernode_size < 1 || max_supernode_size > 256) {
        throw std::runtime_error("Invalid blocked LDLT supernode size");
    }
    matrix = &input;
    solve_plan = {};
    pivots.clear();
    lower_rows.clear();
    lower_values.clear();
    rank = positive_directions = negative_directions = two_by_two_pivots = 0;
    delayed_candidates = maximum_front = 0;
    blocked_panels = grouped_fronts = 0;
    normalized_panel_pivots = fast_path_pivots = fallback_searches = relaxed_groups = 0;
    minimum_pivot = std::numeric_limits<double>::infinity();

    ldlt::Factorization run(*this, input, symbolic, max_supernode_size);
    auto process = [&](int owner) {
        const auto members = run.members(owner);
        if (members.empty()) { return; }
        Stopwatch watch(profile);
        auto front = ldlt::assemble_front(run, owner, members, watch);
        ldlt::FrontElimination elimination(run, owner, front, watch);
        elimination.run();
        ldlt::export_contribution(run, owner, front, elimination.active());
        watch.lap(Phase::Contribution);
    };
    auto run_nodes = [&](const int* nodes, int count) {
        for (int p = 0; p < count; ++p) {
            if (run.driver.failed.load(std::memory_order_relaxed)) { return; }
            process(nodes ? nodes[p] : p);
        }
    };
    run.driver.execute(threads, true, run_nodes);
    ldlt::collect_pivots(run);
    ready = true;
}

} // namespace mf
