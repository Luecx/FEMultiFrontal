#include "analysis/ordering/dissection.h"
#include "analysis/ordering/gain_heap.h"
#include "femf/profile.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <utility>

namespace mf::ordering {

namespace {

// FM passes per direction and tolerated moves without improvement
constexpr int kRefinePasses = 10;
constexpr int kStallMoves   = 400;

} // namespace

/**
 * Improve a vertex separator by one-sided Fiduccia-Mattheyses node moves.
 *
 * Moving separator vertex v into part `to` pulls all its neighbors from the
 * opposite part into the separator. The gain of this move is
 *
 *     gain_to(v) = w(v) - sum of w(u) over neighbors u in part 1 - to,
 *
 * i.e. the decrease of the separator weight. Every pass moves vertices into
 * one destination only, starting with the lighter part and alternating
 * between passes. Within a pass the move of largest gain is applied
 * repeatedly, including negative gains, moved vertices are locked and the
 * gains of affected separator vertices are updated incrementally. A pass ends
 * after a bounded number of moves without improvement and rolls back to its
 * best state. States are compared by balance violation, separator weight and
 * part weight difference, in this order. Refinement stops once both
 * directions failed to improve in consecutive passes.
 *
 * Only separator vertices enter the heap, and the separator after a pass is a
 * subset of the previous separator and the vertices touched by the retained
 * moves, so a pass costs time proportional to the separator neighborhood.
 *
 * @param g Graph of the partition.
 * @param where Part label per vertex, updated in place.
 * @param max_part Maximum weight of either part.
 */
void NestedDissection::refine(const Graph& g, std::vector<signed char>& where, int max_part) const {
    const PhaseScope scope(profile, Phase::Refine);
    const int               n  = g.size();
    const std::vector<int>& vw = g.vertex_weight;

    // Accumulate the part weights and collect the initial separator
    std::array<int, 3> weight{};
    std::vector<int>   separator;
    for (int v = 0; v < n; ++v) {
        weight[where[v]] += vw[v];
        if (where[v] == 2) { separator.push_back(v); }
    }

    // State measure: balance violation, separator weight, part weight difference
    auto state = [&]() {
        return std::array<int, 3>{
            std::max(0, std::max(weight[0], weight[1]) - max_part),
            weight[2],
            std::abs(weight[0] - weight[1])
        };
    };

    // Gain of moving separator vertex v into the given part
    auto gain = [&](int v, int to) {
        int value = vw[v];
        for (int e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
            if (where[g.adj[e]] == 1 - to) { value -= vw[g.adj[e]]; }
        }
        return value;
    };

    GainHeap heap;
    heap.resize(n);
    std::vector<int>                         locked(n, -1);
    std::vector<int>                         listed(n, -1);
    std::vector<std::pair<int, signed char>> log;
    int to   = weight[0] < weight[1] ? 1 : 0;
    int idle = 0;
    for (int pass = 0; pass < 2 * kRefinePasses && !separator.empty(); ++pass) {
        // Alternate the destination and insert the current separator vertices
        to = 1 - to;
        const int from = 1 - to;
        for (int v : separator) { heap.insert(v, gain(v, to)); }
        const std::array<int, 3> start      = state();
        std::array<int, 3>       best       = start;
        std::size_t              best_moves = 0;
        int                      stall      = 0;
        log.clear();

        while (!heap.empty()) {
            // Skip candidates that would overload the destination part
            const int v = heap.top();
            if (weight[to] + vw[v] > max_part) {
                heap.remove(v);
                continue;
            }

            // Move v into its destination and lock it for the rest of the pass
            heap.remove(v);
            locked[v] = pass;
            log.emplace_back(v, 2);
            where[v]    = static_cast<signed char>(to);
            weight[2]  -= vw[v];
            weight[to] += vw[v];

            // Pull the opposite-part neighbors into the separator. Their own
            // separator neighbors no longer pull them when moving into `to`.
            for (int e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                const int u = g.adj[e];
                if (where[u] != from) { continue; }
                log.emplace_back(u, static_cast<signed char>(from));
                where[u]      = 2;
                weight[from] -= vw[u];
                weight[2]    += vw[u];
                for (int f = g.ptr[u]; f < g.ptr[u + 1]; ++f) {
                    const int x = g.adj[f];
                    if (where[x] == 2 && heap.contains(x)) { heap.change(x, vw[u]); }
                }
                if (locked[u] != pass) { heap.insert(u, gain(u, to)); }
            }

            // Remember the best state of the pass and stop after a long stall
            const std::array<int, 3> current = state();
            if (current < best) {
                best       = current;
                best_moves = log.size();
                stall      = 0;
            } else if (++stall > kStallMoves) {
                break;
            }
        }

        // Roll back all moves after the best state of the pass
        heap.clear();
        while (log.size() > best_moves) {
            const auto [v, previous] = log.back();
            log.pop_back();
            weight[where[v]] -= vw[v];
            weight[previous] += vw[v];
            where[v]          = previous;
        }

        // Collect the new separator from the old one and the retained moves
        std::vector<int> next;
        next.reserve(separator.size());
        auto keep = [&](int v) {
            if (where[v] == 2 && listed[v] != pass) {
                listed[v] = pass;
                next.push_back(v);
            }
        };
        for (int v : separator) { keep(v); }
        for (const auto& [v, previous] : log) { keep(v); }
        separator = std::move(next);

        // Stop after both directions failed to improve
        if (best < start) { idle = 0; } else if (++idle >= 2) { break; }
    }
}

} // namespace mf::ordering
