#include "analysis/ordering/dissection.h"
#include "femf/profile.h"

#include <algorithm>
#include <bit>
#include <cstdint>

#include "support/openmp.h"

namespace mf::ordering {

/**
 * Order a small subdomain by exact minimum degree including its halo.
 *
 * The halo consists of all complete-graph neighbors outside the subdomain.
 * These vertices belong to ancestor separators and are eliminated later, so
 * they contribute to the degree of every subdomain vertex and receive fill,
 * but are never selected. The elimination graph of the subdomain is stored as
 * dense bit rows over subdomain and halo vertices.
 *
 * The weighted degree of a vertex is the scalar DOF count of its current
 * neighbors. Eliminating v connects all its remaining neighbors pairwise;
 * only the degrees of those neighbors change. Ties keep the lower local index.
 *
 * @param ids Global identifiers of the subdomain vertices.
 * @param first First output position owned by the subdomain.
 */
void NestedDissection::order_leaf(const std::vector<int>& ids, int first) {
    const PhaseScope scope(profile, Phase::Leaf);
    // Number subdomain vertices first and append their halo
    int thread = 0;
    if (threads > 1) { thread = omp_get_thread_num(); }
    std::vector<int>& local = leaf_local[thread];
    if (local.empty()) { local.assign(graph.size(), -1); }
    const int        size = static_cast<int>(ids.size());
    std::vector<int> vertices(ids);
    for (int i = 0; i < size; ++i) { local[ids[i]] = i; }
    for (int i = 0; i < size; ++i) {
        const int v = ids[i];
        for (int e = graph.ptr[v]; e < graph.ptr[v + 1]; ++e) {
            const int u = graph.adj[e];
            if (local[u] == -1) {
                local[u] = static_cast<int>(vertices.size());
                vertices.push_back(u);
            }
        }
    }
    const int total = static_cast<int>(vertices.size());
    const int words = (total + 63) / 64;

    // Build dense adjacency rows of the subdomain vertices and the live mask
    std::vector<std::uint64_t> rows(static_cast<std::size_t>(size) * words, 0);
    std::vector<std::uint64_t> alive(words, 0);
    std::vector<int>           weight(total);
    for (int i = 0; i < total; ++i) {
        alive[i / 64] |= std::uint64_t(1) << (i % 64);
        weight[i]      = graph.vertex_weight[vertices[i]];
    }
    for (int i = 0; i < size; ++i) {
        std::uint64_t* row = rows.data() + static_cast<std::size_t>(i) * words;
        const int      v   = ids[i];
        for (int e = graph.ptr[v]; e < graph.ptr[v + 1]; ++e) {
            const int u = local[graph.adj[e]];
            row[u / 64] |= std::uint64_t(1) << (u % 64);
        }
    }

    // Count live bits directly when every compressed vertex represents one variable
    const bool unit_weights = std::all_of(weight.begin(), weight.end(), [](int w) { return w == 1; });

    // Weighted degree over the live neighbors of one subdomain vertex
    auto degree_of = [&](int i) {
        const std::uint64_t* row   = rows.data() + static_cast<std::size_t>(i) * words;
        int                  value = 0;
        for (int w = 0; w < words; ++w) {
            std::uint64_t bits = row[w] & alive[w];
            if (unit_weights) { value += std::popcount(bits); }
            else {
                for (; bits; bits &= bits - 1) { value += weight[w * 64 + std::countr_zero(bits)]; }
            }
        }
        return value;
    };
    std::vector<int> degree(size);
    for (int i = 0; i < size; ++i) { degree[i] = degree_of(i); }

    // Eliminate the vertex of minimum degree and form the clique of its neighbors
    std::vector<char>          eliminated(size, 0);
    std::vector<std::uint64_t> clique(words);
    for (int step = 0; step < size; ++step) {
        int best = -1;
        for (int i = 0; i < size; ++i) {
            if (!eliminated[i] && (best == -1 || degree[i] < degree[best])) { best = i; }
        }
        eliminated[best]          = 1;
        order[first + step]       = ids[best];
        alive[best / 64]         &= ~(std::uint64_t(1) << (best % 64));
        const std::uint64_t* row  = rows.data() + static_cast<std::size_t>(best) * words;
        for (int w = 0; w < words; ++w) { clique[w] = row[w] & alive[w]; }

        // Only subdomain neighbors are updated; halo rows are never needed
        for (int w = 0; w < words && w * 64 < size; ++w) {
            for (std::uint64_t bits = clique[w]; bits; bits &= bits - 1) {
                const int u = w * 64 + std::countr_zero(bits);
                if (u >= size) { break; }
                std::uint64_t* target = rows.data() + static_cast<std::size_t>(u) * words;
                // u was adjacent to best, which just ceased to be live.
                // All other old live neighbors remain; only newly introduced
                // clique bits add weight. The clique includes u itself, which
                // was not in target and must not contribute to its own degree.
                int delta=-weight[best]-weight[u];
                for (int k=0;k<words;++k) {
                    const std::uint64_t added=clique[k] & ~target[k];
                    target[k] |= clique[k];
                    if (unit_weights) { delta+=std::popcount(added); }
                    else {
                        for (auto bits=added;bits;bits&=bits-1) {
                            delta+=weight[k*64+std::countr_zero(bits)];
                        }
                    }
                }
                target[u / 64] &= ~(std::uint64_t(1) << (u % 64));
                degree[u]+=delta;
            }
        }
    }

    // Release the global markers for the next leaf of this thread
    for (int u : vertices) { local[u] = -1; }
}

} // namespace mf::ordering
