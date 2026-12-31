#include "analysis/ordering/dissection.h"
#include "analysis/ordering/mix.h"
#include "femf/profile.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <utility>

namespace mf::ordering {

namespace {

// Coarsening stops at this graph size
constexpr int kCoarsenTo = 100;

// Grown initial separators on the coarsest graph. Graphs from kIntermediateAbove
// vertices are bisected kIntermediateRuns times on an intermediate coarse graph.
// One fine-graph hierarchy is built per subdomain.
constexpr int kInitialTries      = 8;
constexpr int kIntermediateAbove = 5000;
constexpr int kIntermediateRuns  = 2;

// Maximal weight fraction of either part
constexpr double kMaxPart = 0.6;

} // namespace

/**
 * Compute a balanced vertex separator of a connected graph.
 *
 * A complete bisection coarsens the graph by heavy-edge matching to at most
 * 100 vertices, takes the best of several grown and refined separators of the
 * coarsest graph and refines the projected partition on every finer level.
 *
 * Graphs from kIntermediateAbove vertices are first coarsened by at most four
 * levels to an intermediate graph of about 1/30 of their size. This
 * intermediate graph is bisected completely several times, and only the
 * lightest balanced result is refined back to the input graph. The repeated
 * bisections thereby cost a fraction of the fine-level work.
 *
 * @param g Connected graph with at least two vertices.
 * @param seed Seed of the pseudo-random matching and initial seeds.
 * @return Part label per vertex: 0 and 1 for the parts, 2 for the separator.
 */
std::vector<signed char> NestedDissection::separate(const Graph& g, std::uint64_t seed) const {
    // Derive the balance limit from the total weight; coarse graphs keep it
    const int     total    = std::accumulate(g.vertex_weight.begin(), g.vertex_weight.end(), 0);
    const int     max_part = std::max(static_cast<int>(kMaxPart * total), (total + 1) / 2);
    std::uint64_t rng      = seed;

    // Complete bisection: coarsen to a small graph and grow initial separators there
    auto bisect = [&](const Graph& h) {
        const int coarsen_to = std::clamp(h.size() / 8, 40, kCoarsenTo);
        return multilevel(h, rng, max_part, coarsen_to, 1 << 30, [&](const Graph& c) {
            return initial_separator(c, rng, max_part);
        });
    };
    if (g.size() < kIntermediateAbove) { return bisect(g); }

    // Large graphs: coarsen a few levels, bisect the intermediate graph several
    // times and refine only the lightest balanced separator back to g
    const int coarsen_to = std::max(kCoarsenTo, g.size() / 30);
    return multilevel(g, rng, max_part, coarsen_to, 4, [&](const Graph& mid) {
        std::vector<signed char> best;
        std::array<int, 3>       best_state{};
        for (int run = 0; run < kIntermediateRuns; ++run) {
            std::vector<signed char> where = bisect(mid);
            std::array<int, 3>       weight{};
            for (int v = 0; v < mid.size(); ++v) { weight[where[v]] += mid.vertex_weight[v]; }
            const std::array<int, 3> state{std::max(0, std::max(weight[0], weight[1]) - max_part), weight[2], 0};
            if (best.empty() || state < best_state) {
                best       = std::move(where);
                best_state = state;
            }
        }
        return best;
    });
}

/**
 * Compute a separator through a coarse hierarchy and refine it while uncoarsening.
 *
 * The graph is coarsened by heavy-edge matching until it has at most
 * coarsen_to vertices, max_levels levels were built or matching stalls. The
 * coarse vertex weight is limited to 1.5 times the average coarsest vertex
 * weight. The supplied callback separates the coarsest graph; its partition is
 * then projected to every finer level, where a separator vertex expands to
 * both matched fine vertices, and refined by node FM moves.
 *
 * @param g Graph to separate.
 * @param rng Pseudo-random state of the matching.
 * @param max_part Maximum weight of either part.
 * @param coarsen_to Target size of the coarsest graph.
 * @param max_levels Maximum number of coarsening levels.
 * @param coarsest Separator computation on the coarsest graph.
 * @return Part label per vertex: 0 and 1 for the parts, 2 for the separator.
 */
std::vector<signed char> NestedDissection::multilevel(
    const Graph&                                                 g,
    std::uint64_t&                                               rng,
    int                                                          max_part,
    int                                                          coarsen_to,
    int                                                          max_levels,
    const std::function<std::vector<signed char>(const Graph&)>& coarsest
) const {
    // Build the coarse graph hierarchy and the fine-to-coarse vertex maps
    const int total      = std::accumulate(g.vertex_weight.begin(), g.vertex_weight.end(), 0);
    const int max_vertex = std::max(1, static_cast<int>(1.5 * total / coarsen_to));
    std::vector<Graph>            levels;
    std::vector<std::vector<int>> maps;
    levels.reserve(64);
    const Graph* current = &g;
    while (current->size() > coarsen_to && static_cast<int>(levels.size()) < max_levels) {
        std::vector<int> map;
        Graph next = coarsen(*current, map, max_vertex, rng);
        if (next.size() == 0) { break; }
        maps.push_back(std::move(map));
        levels.push_back(std::move(next));
        current = &levels.back();
    }

    // Separate the coarsest graph, then project and refine level by level
    std::vector<signed char> where = coarsest(*current);
    for (int level = static_cast<int>(levels.size()) - 1; level >= 0; --level) {
        const Graph&             fine = level == 0 ? g : levels[level - 1];
        std::vector<signed char> projected(fine.size());
        for (int v = 0; v < fine.size(); ++v) { projected[v] = where[maps[level][v]]; }
        refine(fine, projected, max_part);
        where = std::move(projected);
        levels.pop_back();
        maps.pop_back();
    }
    return where;
}

/**
 * Compute the best of several grown separators of the coarsest graph.
 *
 * Every try grows part zero breadth-first from a pseudo-random seed until it
 * holds half of the total weight; the remaining vertices form part one. The
 * lighter of the two boundary layers becomes the initial vertex separator,
 * which is then improved by node FM refinement. The lightest balanced result
 * is returned.
 *
 * @param g Coarsest graph.
 * @param rng Pseudo-random state for the growing seeds.
 * @param max_part Maximum weight of either part.
 * @return Part label per vertex: 0 and 1 for the parts, 2 for the separator.
 */
std::vector<signed char> NestedDissection::initial_separator(const Graph& g, std::uint64_t& rng, int max_part) const {
    const PhaseScope scope(profile, Phase::InitialSeparator);
    const int n     = g.size();
    const int total = std::accumulate(g.vertex_weight.begin(), g.vertex_weight.end(), 0);

    std::vector<signed char> best;
    std::array<int, 3>       best_weight{};
    std::vector<signed char> where(n);
    std::vector<char>        queued(n);
    std::vector<int>         queue;
    queue.reserve(n);
    for (int attempt = 0; attempt < kInitialTries; ++attempt) {
        // Grow part zero breadth-first until it holds half of the weight. A
        // drained queue restarts from the next unvisited vertex.
        std::fill(where.begin(), where.end(), 1);
        std::fill(queued.begin(), queued.end(), 0);
        queue.clear();
        rng = mix(rng);
        int next   = static_cast<int>(rng % static_cast<std::uint64_t>(n));
        int grown  = 0;
        int head   = 0;
        while (2 * grown < total) {
            if (head == static_cast<int>(queue.size())) {
                while (queued[next]) { next = (next + 1) % n; }
                queued[next] = 1;
                queue.push_back(next);
            }
            const int v = queue[head++];
            where[v] = 0;
            grown   += g.vertex_weight[v];
            for (int e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                const int u = g.adj[e];
                if (!queued[u]) {
                    queued[u] = 1;
                    queue.push_back(u);
                }
            }
        }

        // Turn the lighter boundary layer into the initial vertex separator
        std::array<int, 2> boundary{};
        for (int v = 0; v < n; ++v) {
            for (int e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                if (where[g.adj[e]] != where[v]) {
                    boundary[where[v]] += g.vertex_weight[v];
                    break;
                }
            }
        }
        const int side = boundary[0] <= boundary[1] ? 0 : 1;
        for (int v = 0; v < n; ++v) {
            if (where[v] != side) { continue; }
            for (int e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                if (where[g.adj[e]] == 1 - side) {
                    where[v] = 2;
                    break;
                }
            }
        }

        // Refine the grown separator and keep the lightest balanced result
        {
            const PhaseScope scope(profile, Phase::InitialRefine);
            refine(g, where, max_part);
        }
        std::array<int, 3> weight{};
        for (int v = 0; v < n; ++v) { weight[where[v]] += g.vertex_weight[v]; }
        const int excess      = std::max(0, std::max(weight[0], weight[1]) - max_part);
        const int best_excess = std::max(0, std::max(best_weight[0], best_weight[1]) - max_part);
        if (best.empty() || excess < best_excess || (excess == best_excess && weight[2] < best_weight[2])) {
            best        = where;
            best_weight = weight;
        }
    }
    return best;
}

} // namespace mf::ordering
