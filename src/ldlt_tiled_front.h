/**
 * Lower triangular tile-packed frontal storage. Full row-major square tiles
 * (including diagonal tiles) are stored in lower triangular tile-row order.
 * Only physical r>=c entries are meaningful. A live tail keeps its original
 * physical coordinates, so moving a contribution never requires repacking.
 */
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace mf::dense {

inline std::size_t front_storage_entries(int dim,int tile) {
    const auto n=static_cast<std::size_t>(dim);
    if (!tile) { return n*(n+1)/2; }
    const auto blocks=(n+tile-1)/tile;
    return blocks*(blocks+1)/2*tile*tile;
}

inline std::size_t front_lower_offset(int r,int c,int tile) {
    const auto row=static_cast<std::size_t>(r);
    if (!tile) { return row*(row+1)/2+c; }
    const auto tr=row/tile;
    const auto tc=static_cast<std::size_t>(c)/tile;
    return (tr*(tr+1)/2+tc)*tile*tile+(row%tile)*tile+c%tile;
}

// Number of consecutive columns within one physical row segment.
inline int front_row_run(int c,int count,int tile) {
    return tile ? std::min(count,tile-c%tile) : count;
}

// Apply an accepted signed panel to the active lower triangle. Every stored
// entry receives corrections in original pivot order; inactive entries,
// padding and diagonal upper triangles remain untouched.
void rank_k_ldlt_tile_storage(int tile,int origin,int dim,
    const std::vector<int>& active,int rank,const double* left,
    const double* right,double* storage);

} // namespace mf::dense
