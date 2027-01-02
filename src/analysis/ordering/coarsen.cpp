#include "analysis/ordering/dissection.h"
#include "analysis/ordering/mix.h"
#include "femf/profile.h"

#include <algorithm>
#include <numeric>
#include <utility>

#include "support/openmp.h"

namespace mf::ordering {

namespace {

// Coarsening stops once matching no longer reduces the graph below this fraction
constexpr double kCoarsenReduction = 0.9;

} // namespace

/**
 * Coarsen a graph by heavy-edge matching.
 *
 * Short contiguous vertex ranges are shuffled to retain adjacency locality.
 * Each unmatched vertex is matched with the unmatched neighbor of the heaviest
 * connecting edge, unless the merged weight would exceed max_vertex.
 * Coarse vertices are numbered in
 * increasing order of their smallest fine vertex. Parallel coarse edges are
 * merged and their weights summed; edges inside a coarse vertex vanish.
 *
 * @param g Fine graph.
 * @param map Receives the coarse vertex of every fine vertex.
 * @param max_vertex Maximum weight of a coarse vertex.
 * @param rng Pseudo-random state advanced by the visiting permutation.
 * @return Coarse graph, or an empty graph when matching cannot reduce the
 *         vertex count sufficiently. The rejected adjacency is never assembled.
 */
Graph NestedDissection::coarsen(const Graph& g, std::vector<int>& map, int max_vertex, std::uint64_t& rng) const {
    const PhaseScope scope(profile, Phase::Coarsen);
    const int n = g.size();

    // Reuse scratch owned by the executing worker. No reference survives a
    // task scheduling point; coarsen itself only runs ordinary serial loops.
    int worker = 0;
    if (threads > 1) { worker = omp_get_thread_num(); }
    auto& [blocks, match, first_member, slot] = coarsen_workspace[worker];

    // Shuffle the same short vertex ranges without materializing a full visit
    // permutation. The matching order and random-generator state are unchanged.
    constexpr int visit_block = 16;
    blocks.resize(n / visit_block + (n % visit_block != 0));
    std::iota(blocks.begin(), blocks.end(), 0);
    for (int i = static_cast<int>(blocks.size()) - 1; i > 0; --i) {
        rng = mix(rng);
        std::swap(blocks[i], blocks[static_cast<int>(rng % static_cast<std::uint64_t>(i + 1))]);
    }

    // Match every vertex with its heaviest admissible unmatched neighbor
    match.assign(n, -1);
    for (int block : blocks) {
        const int first = block * visit_block;
        const int last  = first + std::min(visit_block, n - first);
        for (int v = first; v < last; ++v) {
            if (match[v] != -1) { continue; }
            int best   = v;
            int weight = 0;
            for (int e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                const int u = g.adj[e];
                if (match[u] == -1 && g.edge_weight[e] > weight &&
                    g.vertex_weight[v] + g.vertex_weight[u] <= max_vertex) {
                    best   = u;
                    weight = g.edge_weight[e];
                }
            }
            match[v]    = best;
            match[best] = v;
        }
    }

    // Number coarse vertices by their smallest member
    map.assign(n, -1);
    first_member.clear();
    first_member.reserve(n);
    for (int v = 0; v < n; ++v) {
        if (map[v] != -1) { continue; }
        map[v] = map[match[v]] = static_cast<int>(first_member.size());
        first_member.push_back(v);
    }

    // Reject a stalled matching before building a graph that the hierarchy
    // would discard. Matching and RNG state are the same as for a full attempt.
    const int cn = static_cast<int>(first_member.size());
    if (cn > kCoarsenReduction * n) { return {}; }

    // Merge the adjacency of both members and accumulate parallel edge weights
    Graph coarse;
    coarse.ptr.reserve(static_cast<std::size_t>(cn) + 1);
    coarse.adj.reserve(g.adj.size());
    coarse.edge_weight.reserve(g.adj.size());
    coarse.vertex_weight.resize(cn);
    slot.assign(cn, -1);
    for (int c = 0; c < cn; ++c) {
        const int a     = first_member[c];
        const int b     = match[a];
        const int start = static_cast<int>(coarse.adj.size());
        coarse.vertex_weight[c] = g.vertex_weight[a] + (b != a ? g.vertex_weight[b] : 0);
        for (int member : {a, b}) {
            for (int e = g.ptr[member]; e < g.ptr[member + 1]; ++e) {
                const int t = map[g.adj[e]];
                if (t == c) { continue; }
                if (slot[t] >= start) {
                    coarse.edge_weight[slot[t]] += g.edge_weight[e];
                } else {
                    slot[t] = static_cast<int>(coarse.adj.size());
                    coarse.adj.push_back(t);
                    coarse.edge_weight.push_back(g.edge_weight[e]);
                }
            }
            if (b == a) { break; }
        }
        coarse.ptr.push_back(static_cast<int>(coarse.adj.size()));
    }
    return coarse;
}

} // namespace mf::ordering
