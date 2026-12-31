#include "analysis/ordering/dissection.h"
#include "analysis/ordering/mix.h"
#include "femf/profile.h"

#include <algorithm>
#include <array>

namespace mf::ordering {

namespace {

// Subdomains with at most this many supervariables are ordered by minimum degree
constexpr int kLeafSize = 120;

// Subgraphs below this size are dissected inside the task of their parent
constexpr int kTaskSize = 2000;

} // namespace

/**
 * Order one subgraph into the output range [first, first + g.size()).
 *
 * Small subgraphs are ordered by halo minimum degree. Larger disconnected
 * subgraphs are split into their components without a separator. A connected
 * subgraph receives a multilevel vertex separator; both parts are dissected
 * recursively, possibly as concurrent tasks, and the separator is numbered
 * last in its local order.
 *
 * The top separators dominate fill and front sizes. Several initial partitions
 * and intermediate-graph trials are compared within separate(), while one
 * fine-graph hierarchy is built per subdomain. Independent child subdomains
 * run concurrently when threads are available.
 *
 * Task synchronization uses task groups. A plain taskwait would also wait
 * for sibling subtrees spawned earlier by the same task and serialize them.
 *
 * A separator that leaves no vertex in either part cannot make progress. This
 * happens only for nearly complete graphs, where every elimination order
 * produces the same dense front, so the vertices then keep their local order.
 *
 * @param g Local subgraph to order.
 * @param ids Global compressed identifiers of the local vertices.
 * @param first First output position owned by this subgraph.
 */
void NestedDissection::dissect(const Graph& g, const std::vector<int>& ids, int first) {
    const int n = g.size();

    // Order small subdomains directly with their separator halo
    if (n <= kLeafSize) {
        order_leaf(ids, first);
        return;
    }

    // Label connected components by breadth-first search
    std::vector<int> label(n, -1);
    std::vector<int> queue;
    queue.reserve(n);
    int components = 0;
    for (int seed = 0; seed < n; ++seed) {
        if (label[seed] != -1) { continue; }
        queue.clear();
        queue.push_back(seed);
        label[seed] = components;
        for (std::size_t k = 0; k < queue.size(); ++k) {
            const int v = queue[k];
            for (int e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
                const int u = g.adj[e];
                if (label[u] == -1) {
                    label[u] = components;
                    queue.push_back(u);
                }
            }
        }
        ++components;
    }

    // Disconnected components need no separator and occupy consecutive ranges
    if (components > 1) {
        std::vector<Graph>            parts;
        std::vector<std::vector<int>> part_ids;
        split(g, ids, label, components, parts, part_ids);
        for (int c = 0; c < components; ++c) {
            dissect(parts[c], part_ids[c], first);
            first += parts[c].size();
        }
        return;
    }

    // Search one hierarchy per subdomain. Repeated coarse-level initializations
    // inside separate() retain separator diversity without rebuilding the large
    // fine-graph hierarchy for several complete independent trials.
    const std::uint64_t seed = mix(static_cast<std::uint64_t>(first) * 0x100000001b3ULL + n);
    std::vector<signed char> where = separate(g, mix(seed));

    // Collect the separator and count both parts
    std::vector<int>   separator;
    std::array<int, 2> count{};
    for (int v = 0; v < n; ++v) {
        label[v] = where[v] == 2 ? -1 : where[v];
        if (where[v] == 2) { separator.push_back(ids[v]); } else { ++count[where[v]]; }
    }

    // Keep the local order when the separator does not split the graph
    if (count[0] == n || count[1] == n || static_cast<int>(separator.size()) == n) {
        std::copy(ids.begin(), ids.end(), order.begin() + first);
        return;
    }

    // Place both parts before their separator and dissect them recursively
    std::vector<Graph>            parts;
    std::vector<std::vector<int>> part_ids;
    split(g, ids, label, 2, parts, part_ids);
    const int left  = parts[0].size();
    const int right = parts[1].size();
    std::copy(separator.begin(), separator.end(), order.begin() + first + left + right);
    label = {};
    where = {};
    if (threads > 1 && std::min(left, right) >= kTaskSize) {
#pragma omp taskgroup
        {
#pragma omp task default(shared) firstprivate(first)
            dissect(parts[0], part_ids[0], first);
            dissect(parts[1], part_ids[1], first + left);
        }
        return;
    }
    dissect(parts[0], part_ids[0], first);
    dissect(parts[1], part_ids[1], first + left);
}

/**
 * Build the induced subgraphs of all labels 0..count-1 in one traversal.
 *
 * Vertices with other labels, in particular separator vertices labeled -1,
 * are dropped together with all their edges. Local vertex numbers follow the
 * parent order, and edge weights are preserved.
 *
 * @param g Labeled parent graph.
 * @param ids Global identifiers of the parent vertices.
 * @param label Target subgraph per parent vertex.
 * @param count Number of target subgraphs.
 * @param parts Receives the induced subgraphs.
 * @param part_ids Receives the global identifiers of every subgraph.
 */
void NestedDissection::split(const Graph&                   g,
                             const std::vector<int>&        ids,
                             const std::vector<int>&        label,
                             int                            count,
                             std::vector<Graph>&            parts,
                             std::vector<std::vector<int>>& part_ids) const {
    const PhaseScope scope(profile, Phase::Split);
    // Assign local numbers and vertex data in parent order
    const int n = g.size();
    parts.assign(count, Graph{});
    part_ids.assign(count, {});
    std::vector<int> local(n, -1);
    for (int v = 0; v < n; ++v) {
        const int l = label[v];
        if (l < 0 || l >= count) { continue; }
        local[v] = static_cast<int>(part_ids[l].size());
        part_ids[l].push_back(ids[v]);
        parts[l].vertex_weight.push_back(g.vertex_weight[v]);
    }

    // Copy every edge whose endpoints share the same target subgraph
    for (int v = 0; v < n; ++v) {
        const int l = label[v];
        if (l < 0 || l >= count) { continue; }
        Graph& part = parts[l];
        for (int e = g.ptr[v]; e < g.ptr[v + 1]; ++e) {
            const int u = g.adj[e];
            if (label[u] != l) { continue; }
            part.adj.push_back(local[u]);
            part.edge_weight.push_back(g.edge_weight[e]);
        }
        part.ptr.push_back(static_cast<int>(part.adj.size()));
    }
}

} // namespace mf::ordering
