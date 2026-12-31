#pragma once

#include <vector>

namespace mf::ordering {

/**
 * @brief Undirected weighted graph used by the nested-dissection ordering.
 *
 * Adjacency is stored without self loops in compressed rows. A vertex weight
 * counts the scalar unknowns represented by a supervariable or coarse vertex.
 * An edge weight counts the fine graph edges merged into a coarse edge and
 * steers heavy-edge matching; separators are always measured in vertex weight.
 */
struct Graph {
    // Compressed adjacency rows and the multiplicity of every stored edge
    std::vector<int> ptr{0};
    std::vector<int> adj;
    std::vector<int> edge_weight;

    // Number of scalar unknowns per vertex
    std::vector<int> vertex_weight;

    int size() const { return static_cast<int>(vertex_weight.size()); }
};

} // namespace mf::ordering
