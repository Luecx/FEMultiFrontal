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

template<int T>
inline std::size_t tiled_lower_offset(int r,int c) {
    const auto row=static_cast<std::size_t>(r);
    const auto col=static_cast<std::size_t>(c);
    const auto tr=row/T;
    const auto tc=col/T;
    return (tr*(tr+1)/2+tc)*T*T+(row%T)*T+col%T;
}

inline std::size_t front_lower_offset(int r,int c,int tile) {
    // All supported tile sizes are powers of two. Specialize the addressing
    // so the hot scalar pivot/assembly accesses never use integer division.
    switch (tile) {
    case 16: return tiled_lower_offset<16>(r,c);
    case 32: return tiled_lower_offset<32>(r,c);
    case 64: return tiled_lower_offset<64>(r,c);
    default: {
        const auto row=static_cast<std::size_t>(r);
        return row*(row+1)/2+c;
    }
    }
}

// Number of consecutive columns within one physical row segment.
inline int front_row_run(int c,int count,int tile) {
    return tile ? std::min(count,tile-(c&(tile-1))) : count;
}

// Transfer a lower triangle through two independently sorted index maps.
// A null index map denotes identity. Origins are physical offsets. If add
// is false the destination entries are assigned, otherwise accumulated.
// Traverse tile pairs, split at both physical tile boundaries, and never
// touch inactive entries or padding. Source and destination must not alias.
void transfer_tiled_lower(int count,int source_tile,int source_origin,
    const int* source_indices,const double* source,
    int target_tile,int target_origin,const int* target_indices,double* target,
    bool add);

// Apply an accepted signed panel to the active lower triangle. Every stored
// entry receives corrections in original pivot order; inactive entries,
// padding and diagonal upper triangles remain untouched.
void rank_k_ldlt_tile_storage(int tile,int origin,int dim,
    const std::vector<int>& active,int rank,const double* left,
    const double* right,double* storage);

// Experimental hole-tolerant kernels, used only by the synthetic lab.
// Modes: 0=masked 4x4, 1=masked 4x8, 2=blend 4x8,
// 3=dense scratch, 4=compact scratch, 5=adaptive mask/compact.
void rank_k_ldlt_tile_holes(int mode,int tile,int origin,int dim,
    const std::vector<int>& active,int rank,const double* left,
    const double* right,double* storage);

} // namespace mf::dense
