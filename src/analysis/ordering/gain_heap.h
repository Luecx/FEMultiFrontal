#pragma once

#include <vector>

namespace mf::ordering {

/**
 * @brief Addressable binary max-heap of integer separator-move gains.
 *
 * Every vertex owns one key and one heap position. Gains change by vertex
 * weights whenever a neighboring vertex enters or leaves the separator, so the
 * heap supports incremental key changes and removal of arbitrary members.
 * clear() resets only the positions of remaining members.
 */
struct GainHeap {
    // Heap-ordered members, their keys and their heap positions (-1 if absent)
    std::vector<int> items;
    std::vector<int> key;
    std::vector<int> position;

    // Construction and membership
    void resize(int n) {
        items.clear();
        key.assign(n, 0);
        position.assign(n, -1);
    }
    void clear() {
        for (int v : items) { position[v] = -1; }
        items.clear();
    }
    bool empty() const { return items.empty(); }
    int  top() const { return items.front(); }
    bool contains(int v) const { return position[v] != -1; }

    // Insert, adjust and remove members while preserving the heap order
    void insert(int v, int k) {
        key[v]      = k;
        position[v] = static_cast<int>(items.size());
        items.push_back(v);
        sift_up(position[v]);
    }
    void change(int v, int delta) {
        key[v] += delta;
        if (delta > 0) { sift_up(position[v]); } else { sift_down(position[v]); }
    }
    void remove(int v) {
        const int p    = position[v];
        const int last = items.back();
        position[v] = -1;
        items.pop_back();
        if (p < static_cast<int>(items.size())) {
            items[p]       = last;
            position[last] = p;
            sift_up(p);
            sift_down(position[last]);
        }
    }

    // Restore the heap order above or below one position
    void sift_up(int p) {
        const int v = items[p];
        while (p > 0) {
            const int parent = (p - 1) / 2;
            if (key[items[parent]] >= key[v]) { break; }
            items[p]           = items[parent];
            position[items[p]] = p;
            p                  = parent;
        }
        items[p]    = v;
        position[v] = p;
    }
    void sift_down(int p) {
        const int v = items[p];
        const int n = static_cast<int>(items.size());
        while (true) {
            int child = 2 * p + 1;
            if (child >= n) { break; }
            if (child + 1 < n && key[items[child + 1]] > key[items[child]]) { ++child; }
            if (key[items[child]] <= key[v]) { break; }
            items[p]           = items[child];
            position[items[p]] = p;
            p                  = child;
        }
        items[p]    = v;
        position[v] = p;
    }
};

} // namespace mf::ordering
