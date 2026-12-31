/**
 * @file ordering.cpp
 * @brief Implements multilevel nested dissection on the compressed sparsity graph.
 *
 * The ordering consists of three stages:
 *
 * - Graph compression merges unknowns with identical, or for consecutive
 *   unknowns nearly identical, closed adjacency into supervariables. Their
 *   vertex weight is the number of merged unknowns, so every separator and
 *   degree measure remains a scalar DOF count. Edges are weighted by the number
 *   of common neighbors to guide coarsening along the mesh structure.
 * - Nested dissection recursively computes small balanced vertex separators.
 *   Each separator is found on a hierarchy of heavy-edge-matched coarse graphs,
 *   initialized by graph growing and refined by one-sided node FM moves while
 *   the partition is projected back to the finer graphs. Large subgraphs compare
 *   several separators on an intermediate coarse graph, sharing the expensive
 *   fine-graph hierarchy instead of rebuilding it for independent trials.
 * - Subdomains below a fixed size are ordered by minimum degree. The degree
 *   includes the halo of not yet eliminated separator vertices, which are the
 *   only external neighbors of a subdomain and remain uneliminated.
 *
 * Subdomains are numbered before their separators, so the resulting
 * elimination tree follows the dissection tree. Disconnected components are
 * ordered independently. The ordering inspects the pattern only; numerical
 * values and caller-supplied grouping information are never used.
 *
 * @see Matrix
 * @see Symbolic
 */
#include "femf/ordering.h"
#include "femf/profile.h"
#include "analysis/ordering/adjacency.h"
#include "analysis/ordering/compression.h"
#include "analysis/ordering/dissection.h"

#include <array>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace mf {

/**
 * Compute a multilevel nested-dissection ordering of a symmetric pattern.
 *
 * The full scalar adjacency is formed from the lower triangle with sorted
 * rows. Unknowns u and v are indistinguishable when their closed adjacency
 * sets N(u) + {u} and N(v) + {v} are equal. Candidates are grouped by degree
 * and a sum of hashed neighbor identifiers, and every candidate pair is then
 * verified exactly, so hash collisions cannot merge unrelated unknowns.
 *
 * Consecutive unknowns whose closed neighborhoods overlap by at least
 * kSimilarity are merged as well. This captures FE nodes whose unknowns differ
 * only by individual exact zeros; any grouping still yields a valid ordering.
 *
 * Each group becomes one weighted supervariable of the compressed graph. Its
 * edges are weighted by the number of common neighbors of their endpoints, so
 * heavy-edge matching first merges strongly coupled unknowns. This matters
 * when unknowns of one node are not structurally identical, as for the
 * decoupled membrane and bending DOFs of a flat shell. Nested dissection
 * orders the compressed graph; every supervariable is then expanded into its
 * members in ascending original order, so they form a chain of fronts in the
 * elimination tree.
 *
 * Large inputs build sorted adjacency, hash neighborhoods and sort candidates
 * with the requested OpenMP team. Worker row segments follow source-column
 * order and sorting retains the original total comparator, so preprocessing
 * produces exactly the same graph and candidate sequence as the serial path.
 *
 * @param matrix Symmetric matrix whose lower-triangular pattern is ordered.
 * @param threads Number of OpenMP threads for independent subdomains.
 * @return Permutation with order[new] = original.
 */
std::vector<int> nested_dissection(const Matrix& matrix, int threads, Profile* profile) {
    // Validate the execution mode before building any graph
    if (threads < 1) { throw std::runtime_error("Ordering thread count must be positive"); }
    const int n = matrix.n;
    if (n == 0) { return {}; }

    if (profile) { profile->prepare(threads); }
    Stopwatch watch(profile);

    ordering::CompressedGraph compressed_graph;
    {
        const auto pattern = ordering::full_adjacency(matrix, threads);
        watch.lap(Phase::Adjacency);
        compressed_graph = ordering::compress(pattern, threads, watch);
    }
    const auto& graph      = compressed_graph.graph;
    const auto& member_ptr = compressed_graph.member_ptr;
    const auto& members    = compressed_graph.members;

    // Dissect the compressed graph, concurrently for large independent parts
    const int compressed = graph.size();
    ordering::NestedDissection nd{
        graph,
        std::vector<int>(compressed, -1),
        std::vector<std::vector<int>>(threads),
        std::vector<std::array<std::vector<int>, 4>>(threads),
        threads,
        profile
    };
    std::vector<int> ids(compressed);
    std::iota(ids.begin(), ids.end(), 0);
    if (threads > 1) {
#pragma omp parallel num_threads(threads)
#pragma omp single
        nd.dissect(graph, ids, 0);
    } else {
        nd.dissect(graph, ids, 0);
    }

    watch.lap(Phase::Dissection);
    // Expand every supervariable into its consecutive scalar members
    std::vector<int> order;
    order.reserve(n);
    for (int s : nd.order) {
        order.insert(order.end(), members.begin() + member_ptr[s], members.begin() + member_ptr[s + 1]);
    }
    watch.lap(Phase::Expansion);
    return order;
}

} // namespace mf
