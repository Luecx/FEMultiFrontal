#include "analysis/ordering/compression.h"
#include "analysis/ordering/mix.h"
#include "femf/profile.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>

namespace mf::ordering {

namespace {

// Minimum closed-neighborhood overlap of consecutive unknowns merged into one group
constexpr double kSimilarity = 0.9;

std::vector<std::uint64_t> hash_neighborhoods(const Adjacency& pattern, int threads) {
    const auto& ptr = pattern.ptr;
    const auto& adj = pattern.adj;
    const int n = static_cast<int>(ptr.size()) - 1;
    // Hash every closed neighborhood and sort the unknowns into candidate runs
    std::vector<std::uint64_t> hash(n);
#pragma omp parallel for num_threads(threads) schedule(static) if(n >= 32768)
    for (int v = 0; v < n; ++v) {
        std::uint64_t h = mix(static_cast<std::uint64_t>(v));
        for (std::size_t p = ptr[v]; p < ptr[v + 1]; ++p) { h += mix(static_cast<std::uint64_t>(adj[p])); }
        hash[v] = h;
    }
    return hash;
}

// Unknowns ordered by degree and hash, so equal neighborhoods are adjacent
std::vector<int> sort_candidates(const Adjacency& pattern, const std::vector<std::uint64_t>& hash, int threads) {
    const auto& ptr = pattern.ptr;
    const int n = static_cast<int>(ptr.size()) - 1;
    std::vector<int> candidates(n);
    std::iota(candidates.begin(), candidates.end(), 0);
    auto less = [&](int a, int b) {
        const std::size_t da = ptr[a + 1] - ptr[a];
        const std::size_t db = ptr[b + 1] - ptr[b];
        if (da != db) { return da < db; }
        if (hash[a] != hash[b]) { return hash[a] < hash[b]; }
        return a < b;
    };
    // Sort independent chunks, then merge with the same total comparison.
    // The original-index tie break makes the permutation exactly deterministic.
    if (threads > 1 && n >= 65536) {
        const std::size_t total = static_cast<std::size_t>(n);
        const std::size_t chunk = (total + threads - 1) / threads;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (std::size_t first = 0; first < total; first += chunk) {
            std::sort(candidates.begin() + first, candidates.begin() + std::min(total, first + chunk), less);
        }
        std::vector<int> scratch(n);
        for (std::size_t stride = chunk; stride < total; stride *= 2) {
#pragma omp parallel for num_threads(threads) schedule(static)
            for (std::size_t first = 0; first < total; first += 2 * stride) {
                const auto middle = std::min(total, first + stride);
                const auto last   = std::min(total, first + 2 * stride);
                std::merge(candidates.begin() + first, candidates.begin() + middle,
                           candidates.begin() + middle, candidates.begin() + last,
                           scratch.begin() + first, less);
            }
            candidates.swap(scratch);
        }
    } else {
        std::sort(candidates.begin(), candidates.end(), less);
    }
    return candidates;
}

// Smallest unknown of the group of v, with path compression
int find(std::vector<int>& representative, int v) {
    while (representative[v] != v) {
        representative[v] = representative[representative[v]];
        v                 = representative[v];
    }
    return v;
}

std::vector<int> merge_equal(const Adjacency& pattern, const std::vector<std::uint64_t>& hash,
                             const std::vector<int>& candidates) {
    const auto& ptr = pattern.ptr;
    const auto& adj = pattern.adj;
    const int n = static_cast<int>(ptr.size()) - 1;
    // Verify closed-neighborhood equality inside every run. The first
    // unassigned member of a run is the smallest unknown of its group.
    std::vector<int> representative(n, -1);
    std::vector<int> marker(n, -1);
    for (int begin = 0; begin < n;) {
        int end = begin + 1;
        while (end < n && hash[candidates[end]] == hash[candidates[begin]] &&
               ptr[candidates[end] + 1] - ptr[candidates[end]] == ptr[candidates[begin] + 1] - ptr[candidates[begin]]) {
            ++end;
        }
        for (int i = begin; i < end; ++i) {
            const int v = candidates[i];
            if (representative[v] != -1) { continue; }
            representative[v] = v;
            if (end - begin == 1) { continue; }
            marker[v] = v;
            for (std::size_t p = ptr[v]; p < ptr[v + 1]; ++p) { marker[adj[p]] = v; }
            for (int j = i + 1; j < end; ++j) {
                const int w = candidates[j];
                if (representative[w] != -1 || marker[w] != v) { continue; }
                bool equal = true;
                for (std::size_t p = ptr[w]; p < ptr[w + 1] && equal; ++p) { equal = marker[adj[p]] == v; }
                if (equal) { representative[w] = v; }
            }
        }
        begin = end;
    }
    return representative;
}

void merge_similar(const Adjacency& pattern, std::vector<int>& representative) {
    const auto& ptr = pattern.ptr;
    const auto& adj = pattern.adj;
    const int n = static_cast<int>(ptr.size()) - 1;
    // Merge consecutive unknowns whose closed neighborhoods are nearly equal.
    // Exact numerical zeros removed at import make the patterns of one FE
    // node differ slightly; adjacent mesh nodes overlap far less, so a high
    // similarity threshold separates both cases. Each candidate is compared
    // with the smallest member of the current group to prevent drift along
    // a chain of unknowns.
    for (int b = 1; b < n; ++b) {
        const int a = find(representative, b - 1);
        const int c = find(representative, b);
        if (a == c) { continue; }
        const auto a_begin = adj.begin() + ptr[a];
        const auto a_end   = adj.begin() + ptr[a + 1];
        if (!std::binary_search(a_begin, a_end, b)) { continue; }
        std::size_t common = 0;
        for (auto p = a_begin, q = adj.begin() + ptr[b], q_end = adj.begin() + ptr[b + 1]; p != a_end && q != q_end;) {
            if (*p < *q) { ++p; } else if (*q < *p) { ++q; } else { ++common; ++p; ++q; }
        }
        const std::size_t shared = common + 2;
        const std::size_t joint  = (ptr[a + 1] - ptr[a] + 1) + (ptr[b + 1] - ptr[b] + 1) - shared;
        if (static_cast<double>(shared) >= kSimilarity * static_cast<double>(joint)) {
            representative[std::max(a, c)] = std::min(a, c);
        }
    }
}

CompressedGraph build_graph(const Adjacency& pattern, std::vector<int>& representative) {
    const auto& ptr = pattern.ptr;
    const auto& adj = pattern.adj;
    const int n = static_cast<int>(ptr.size()) - 1;
    // Number supervariables by their smallest member and list members ascending
    CompressedGraph result;
    auto& [graph, member_ptr, members] = result;
    member_ptr.assign(1, 0);
    std::vector<int> super(n);
    for (int v = 0; v < n; ++v) {
        const int r = find(representative, v);
        if (r == v) {
            super[v] = static_cast<int>(member_ptr.size()) - 1;
            member_ptr.push_back(0);
        } else {
            super[v] = super[r];
        }
        ++member_ptr[super[v] + 1];
    }
    const int compressed = static_cast<int>(member_ptr.size()) - 1;
    std::partial_sum(member_ptr.begin(), member_ptr.end(), member_ptr.begin());
    members.resize(n);
    {
        auto next = member_ptr;
        for (int v = 0; v < n; ++v) { members[next[super[v]]++] = v; }
    }

    // Build the compressed graph from the union of the member adjacencies.
    // Nearly equal members contribute only a few additional edges.
    graph.ptr.reserve(static_cast<std::size_t>(compressed) + 1);
    graph.vertex_weight.resize(compressed);
    std::vector<int> marker(compressed, -1);
    for (int s = 0; s < compressed; ++s) {
        graph.vertex_weight[s] = member_ptr[s + 1] - member_ptr[s];
        for (int m = member_ptr[s]; m < member_ptr[s + 1]; ++m) {
            const int v = members[m];
            for (std::size_t p = ptr[v]; p < ptr[v + 1]; ++p) {
                const int t = super[adj[p]];
                if (t != s && marker[t] != s) {
                    marker[t] = s;
                    graph.adj.push_back(t);
                }
            }
        }
        graph.ptr.push_back(static_cast<int>(graph.adj.size()));
    }
    graph.edge_weight.assign(graph.adj.size(), 1);
    return result;
}

void weight_edges(Graph& graph, int threads) {
    // Weight every edge by the number of common neighbors of its endpoints.
    // Unknowns of one mesh node share almost all neighbors, so heavy-edge
    // matching merges them first and the coarse graphs keep the mesh geometry.
    const int size = graph.size();
#pragma omp parallel num_threads(threads)
    {
        std::vector<int> mark(size, -1);
#pragma omp for schedule(dynamic, 256)
        for (int v = 0; v < size; ++v) {
            for (int e = graph.ptr[v]; e < graph.ptr[v + 1]; ++e) { mark[graph.adj[e]] = v; }
            for (int e = graph.ptr[v]; e < graph.ptr[v + 1]; ++e) {
                const int u      = graph.adj[e];
                int       common = 0;
                for (int f = graph.ptr[u]; f < graph.ptr[u + 1]; ++f) { common += mark[graph.adj[f]] == v; }
                graph.edge_weight[e] = 1 + common;
            }
        }
    }
}

} // namespace

CompressedGraph compress(const Adjacency& pattern, int threads, Stopwatch& watch) {
    const auto hash = hash_neighborhoods(pattern, threads);
    watch.lap(Phase::PatternHash);
    const auto candidates = sort_candidates(pattern, hash, threads);
    watch.lap(Phase::CandidateSort);
    auto representative = merge_equal(pattern, hash, candidates);
    watch.lap(Phase::ExactCompression);
    merge_similar(pattern, representative);
    watch.lap(Phase::NearCompression);
    auto result = build_graph(pattern, representative);
    watch.lap(Phase::CompressedGraph);
    weight_edges(result.graph, threads);
    watch.lap(Phase::EdgeWeights);
    return result;
}

} // namespace mf::ordering
