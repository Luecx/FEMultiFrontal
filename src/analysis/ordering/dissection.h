#pragma once

#include "analysis/ordering/graph.h"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace mf {
class Profile;
}

namespace mf::ordering {

/**
 * @brief Recursive multilevel nested dissection of one compressed graph.
 *
 * The complete compressed graph stays immutable. Every recursive call owns a
 * local subgraph, the global identifiers of its vertices and a contiguous
 * range of output positions. Part zero is placed first, part one second and
 * the separator last, so independent calls write disjoint ranges and can run
 * as concurrent tasks.
 *
 * Leaf ordering reads the complete graph to find the halo of a subdomain. Its
 * global-to-local marker is owned per thread because leaf ordering contains no
 * task scheduling point.
 */
struct NestedDissection {
    // Complete compressed graph and its elimination order by output position
    const Graph&     graph;
    std::vector<int> order;

    // Per-thread global-to-local markers for leaf ordering
    std::vector<std::vector<int>> leaf_local;

    // Coarsening has no task scheduling points. Each worker can reuse its
    // blocks, matching, coarse-member and adjacency-slot arrays across calls.
    mutable std::vector<std::array<std::vector<int>, 4>> coarsen_workspace;

    // Threads available for independent subdomain tasks
    int threads = 1;

    // Receives detailed measurements if set
    Profile* profile = nullptr;

    // Recursive dissection and its separator computation. Part labels are 0
    // and 1 for the two parts and 2 for separator vertices.
    void                     dissect(const Graph& g, const std::vector<int>& ids, int first);
    std::vector<signed char> separate(const Graph& g, std::uint64_t seed) const;
    std::vector<signed char> initial_separator(const Graph& g, std::uint64_t& rng, int max_part) const;
    Graph                    coarsen(const Graph& g, std::vector<int>& map, int max_vertex, std::uint64_t& rng) const;
    void                     refine(const Graph& g, std::vector<signed char>& where, int max_part) const;

    // Coarsen, separate the coarsest graph through the callback and refine the
    // projected partition on every finer level
    std::vector<signed char> multilevel(
        const Graph&                                                 g,
        std::uint64_t&                                               rng,
        int                                                          max_part,
        int                                                          coarsen_to,
        int                                                          max_levels,
        const std::function<std::vector<signed char>(const Graph&)>& coarsest
    ) const;

    // Split a labeled graph into the induced subgraphs of labels 0..count-1
    void split(const Graph&                   g,
               const std::vector<int>&        ids,
               const std::vector<int>&        label,
               int                            count,
               std::vector<Graph>&            parts,
               std::vector<std::vector<int>>& part_ids) const;

    // Halo minimum degree of a small subdomain
    void order_leaf(const std::vector<int>& ids, int first);
};

} // namespace mf::ordering
