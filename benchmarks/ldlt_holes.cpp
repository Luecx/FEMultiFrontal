#include "ldlt_tiled_front.h"
#include "memory.h"
#include <array>
#include <cstdint>
#include <cmath>
#include <limits>
#include <stdexcept>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace mf::dense {
namespace {
#if defined(__AVX2__) && defined(__FMA__)
// C stays resident across rank. Tile rows have aligned 16/32/64 pitches;
// aligned column groups use aligned loads/stores; inherited origins and
// delayed-pivot holes may require unaligned groups.
template<int T,int MR,int NR,bool Aligned>
bool micro(double* tile,const int* rows,int col,int rank,
           const double* a,const double* b) {
    __m256d accum[MR][NR/4];
    for (int i=0;i<MR;++i) {
        for (int j=0;j<NR/4;++j) {
            double* ptr=tile+rows[i]*T+col+j*4;
            if constexpr (Aligned) { accum[i][j]=_mm256_load_pd(ptr); }
            else { accum[i][j]=_mm256_loadu_pd(ptr); }
        }
    }
    for (int p=0;p<rank;++p) {
        __m256d u[NR/4];
        for (int j=0;j<NR/4;++j) {
            const double* ptr=b+static_cast<std::size_t>(p)*T+col+j*4;
            if constexpr (Aligned) { u[j]=_mm256_load_pd(ptr); }
            else { u[j]=_mm256_loadu_pd(ptr); }
        }
        for (int i=0;i<MR;++i) {
            const auto v=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*T+rows[i]);
            for (int j=0;j<NR/4;++j) {
                accum[i][j]=_mm256_fnmadd_pd(v,u[j],accum[i][j]);
            }
        }
    }
    const auto sign=_mm256_set1_pd(-0.0);
    const auto limit=_mm256_set1_pd(std::numeric_limits<double>::max());
    for (int i=0;i<MR;++i) {
        for (int j=0;j<NR/4;++j) {
            const auto v=accum[i][j];
            if (_mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign,v),limit,_CMP_LE_OQ))!=15) {
                return false;
            }
            double* ptr=tile+rows[i]*T+col+j*4;
            if constexpr (Aligned) { _mm256_store_pd(ptr,v); }
            else { _mm256_storeu_pd(ptr,v); }
        }
    }
    return true;
}
#endif

// Physical-column masks are built once per tile group. Inactive panel
// entries are explicitly zeroed, and inactive matrix entries are preserved
// bit-for-bit by masked stores (or by selecting the old vector).
template<int T,int MR,int NR,bool Blend>
bool masked_micro(double* tile,const int* rows,int col,int rank,
                  const double* a,const double* b,const unsigned* masks) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256d accum[MR][NR/4];
    __m256i mask[MR][NR/4];
    for (int i=0;i<MR;++i) for (int j=0;j<NR/4;++j) {
        const unsigned m=(masks[i]>>(4*j))&15u;
        mask[i][j]=_mm256_set_epi64x(m&8?-1LL:0,m&4?-1LL:0,m&2?-1LL:0,m&1?-1LL:0);
        accum[i][j]=_mm256_load_pd(tile+rows[i]*T+col+4*j);
    }
    for (int p=0;p<rank;++p) {
        __m256d u[NR/4];
        for (int j=0;j<NR/4;++j) { u[j]=_mm256_load_pd(b+static_cast<std::size_t>(p)*T+col+4*j); }
        for (int i=0;i<MR;++i) {
            const auto v=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*T+rows[i]);
            for (int j=0;j<NR/4;++j) { accum[i][j]=_mm256_fnmadd_pd(v,u[j],accum[i][j]); }
        }
    }
    const auto sign=_mm256_set1_pd(-0.0);
    const auto limit=_mm256_set1_pd(std::numeric_limits<double>::max());
    for (int i=0;i<MR;++i) for (int j=0;j<NR/4;++j) {
        const unsigned m=(masks[i]>>(4*j))&15u;
        if (!m) { continue; }
        auto* dst=tile+rows[i]*T+col+4*j;
        const auto v=accum[i][j];
        const unsigned finite=static_cast<unsigned>(_mm256_movemask_pd(
            _mm256_cmp_pd(_mm256_andnot_pd(sign,v),limit,_CMP_LE_OQ)));
        if ((finite&m)!=m) { return false; }
        if (m==15u) { _mm256_store_pd(dst,v); }
        else if constexpr (Blend) {
            _mm256_store_pd(dst,_mm256_blendv_pd(_mm256_load_pd(dst),v,_mm256_castsi256_pd(mask[i][j])));
        } else { _mm256_maskstore_pd(dst,mask[i][j],v); }
    }
#else
    for (int i=0;i<MR;++i) for (int j=0;j<NR;++j) {
        if (!(masks[i]&(1u<<j))) { continue; }
        auto& v=tile[rows[i]*T+col+j];
        for (int p=0;p<rank;++p) { v-=a[static_cast<std::size_t>(p)*T+rows[i]]*b[static_cast<std::size_t>(p)*T+col+j]; }
        if (!std::isfinite(v)) { return false; }
    }
#endif
    return true;
}

template<int T,int NR,bool Blend>
bool masked_tile(double* tile,const int* rows,int nr,const int* cols,int nc,
                 bool diagonal,int rank,const double* a,const double* b) {
    std::uint64_t colmask=0;
    for (int j=0;j<nc;++j) { colmask|=std::uint64_t{1}<<cols[j]; }
    for (int i=0;i<nr;) {
        const int mr=i+4<=nr?4:1;
        for (int c=0;c<T;c+=NR) {
            unsigned masks[4]{};
            bool all=true,any=false;
            const unsigned full=(1u<<NR)-1u;
            const unsigned base=static_cast<unsigned>(colmask>>c)&full;
            if (!base) { continue; }
            for (int j=0;j<mr;++j) {
                unsigned m=base;
                if (diagonal) {
                    const int valid=std::clamp(rows[i+j]-c+1,0,NR);
                    m&=(1u<<valid)-1u;
                }
                masks[j]=m; all=all && m==full; any=any || m!=0;
            }
            if (!any) { continue; }
            bool ok;
#if defined(__AVX2__) && defined(__FMA__)
            if (all) {
                ok=mr==4 ? micro<T,4,NR,true>(tile,rows+i,c,rank,a,b)
                         : micro<T,1,NR,true>(tile,rows+i,c,rank,a,b);
            } else
#endif
            {
                ok=mr==4 ? masked_micro<T,4,NR,Blend>(tile,rows+i,c,rank,a,b,masks)
                         : masked_micro<T,1,NR,Blend>(tile,rows+i,c,rank,a,b,masks);
            }
            if (!ok) { return false; }
        }
        i+=mr;
    }
    return true;
}

template<int T>
struct HoleGroup {
    int physical=0,count=0;
    std::array<int,T> ids{};
    std::array<int,T> local{};
};

template<int T,int Mode>
void hole_update(int origin,int dim,const std::vector<int>& active,int rank,
                 const double* left,const double* right,double* storage) {
    if (rank<=0 || active.empty()) { return; }
    std::vector<HoleGroup<T>> groups;
    for (int idx:active) {
        const int physical=(origin+idx)/T;
        if (groups.empty() || groups.back().physical!=physical) {
            groups.emplace_back();groups.back().physical=physical;
        }
        auto& g=groups.back();
        g.ids[g.count]=idx;g.local[g.count]=(origin+idx)%T;++g.count;
    }
    const std::size_t pitch=static_cast<std::size_t>(rank)*T;
    // Adaptive mode packs both representations once, then selects per pair.
    constexpr bool need_physical=Mode!=4;
    constexpr bool need_compact=Mode==4 || Mode==5;
    const auto length=groups.size()*pitch;
    memory::Values physical(need_physical?2*length:0,0.0);
    memory::Values compact(need_compact?2*length:0,0.0);
    for (std::size_t g=0;g<groups.size();++g) {
        for (int p=0;p<rank;++p) {
            const auto src=static_cast<std::size_t>(p)*dim;
            const auto dst=g*pitch+static_cast<std::size_t>(p)*T;
            for (int j=0;j<groups[g].count;++j) {
                const auto idx=groups[g].ids[j];
                if constexpr (need_physical) {
                    const int k=groups[g].local[j];
                    physical[dst+k]=left[src+idx];physical[length+dst+k]=right[src+idx];
                }
                if constexpr (need_compact) {
                    compact[dst+j]=left[src+idx];compact[length+dst+j]=right[src+idx];
                }
            }
        }
    }
    std::array<int,T> identity{};
    for (int i=0;i<T;++i) { identity[i]=i; }
    alignas(64) std::array<double,T*T> scratch;
    for (std::size_t i=0;i<groups.size();++i) for (std::size_t j=0;j<=i;++j) {
        const auto& rg=groups[i];const auto& cg=groups[j];
        const bool diag=i==j;
        double* tile=storage+tiled_lower_offset<T>(rg.physical*T,cg.physical*T);
        bool ok=true;
        const bool use_compact=Mode==4 || (Mode==5 && (rg.count*4<3*T || cg.count*4<3*T));
        if (use_compact) {
            // Pack C to a compact tile. Only the live lower triangle is read
            // and scattered. Padding is initialized for full vector loads.
            scratch.fill(0.0);
            for (int r=0;r<rg.count;++r) for (int c=0;c<(diag?r+1:cg.count);++c) {
                scratch[r*T+c]=tile[rg.local[r]*T+cg.local[c]];
            }
            ok=masked_tile<T,8,false>(scratch.data(),identity.data(),rg.count,identity.data(),cg.count,
                diag,rank,compact.data()+i*pitch,compact.data()+length+j*pitch);
            if (ok) for (int r=0;r<rg.count;++r) for (int c=0;c<(diag?r+1:cg.count);++c) {
                tile[rg.local[r]*T+cg.local[c]]=scratch[r*T+c];
            }
        } else if constexpr (Mode==3) {
            // Deliberately compute the entire physical square, with zero
            // padded coefficients, then scatter only live lower entries.
            // Nonfinite values in inactive cells are never committed.
            scratch.fill(0.0);
            for (int r=0;r<rg.count;++r) for (int c=0;c<(diag?r+1:cg.count);++c) {
                scratch[rg.local[r]*T+cg.local[c]]=tile[rg.local[r]*T+cg.local[c]];
            }
            const auto* ap=physical.data()+i*pitch;
            const auto* bp=physical.data()+length+j*pitch;
            // Use the ordinary register kernel for dense scratch; validate
            // all entries conservatively, including redundant computations.
            ok=masked_tile<T,8,false>(scratch.data(),identity.data(),T,identity.data(),T,false,rank,ap,bp);
            if (ok) for (int r=0;r<rg.count;++r) for (int c=0;c<(diag?r+1:cg.count);++c) {
                tile[rg.local[r]*T+cg.local[c]]=scratch[rg.local[r]*T+cg.local[c]];
            }
        } else if constexpr (Mode!=4) {
            const auto* ap=physical.data()+i*pitch;
            const auto* bp=physical.data()+length+j*pitch;
            if constexpr (Mode==0) {
                ok=masked_tile<T,4,false>(tile,rg.local.data(),rg.count,cg.local.data(),cg.count,diag,rank,ap,bp);
            } else {
                ok=masked_tile<T,8,Mode==2>(tile,rg.local.data(),rg.count,cg.local.data(),cg.count,diag,rank,ap,bp);
            }
        }
        if (!ok) { throw std::runtime_error("Nonfinite experimental hole-tolerant Schur update"); }
    }
}

template<int T>
void dispatch_holes(int mode,int origin,int dim,const std::vector<int>& active,int rank,
                    const double* left,const double* right,double* storage) {
    switch (mode) {
    case 0: hole_update<T,0>(origin,dim,active,rank,left,right,storage); break;
    case 1: hole_update<T,1>(origin,dim,active,rank,left,right,storage); break;
    case 2: hole_update<T,2>(origin,dim,active,rank,left,right,storage); break;
    case 3: hole_update<T,3>(origin,dim,active,rank,left,right,storage); break;
    case 4: hole_update<T,4>(origin,dim,active,rank,left,right,storage); break;
    case 5: hole_update<T,5>(origin,dim,active,rank,left,right,storage); break;
    default: throw std::runtime_error("Unsupported hole kernel");
    }
}
} // namespace

void rank_k_ldlt_tile_holes(int mode,int tile,int origin,int dim,
    const std::vector<int>& active,int rank,const double* left,
    const double* right,double* storage) {
    switch (tile) {
    case 16: dispatch_holes<16>(mode,origin,dim,active,rank,left,right,storage); break;
    case 32: dispatch_holes<32>(mode,origin,dim,active,rank,left,right,storage); break;
    case 64: dispatch_holes<64>(mode,origin,dim,active,rank,left,right,storage); break;
    default: throw std::runtime_error("Unsupported hole tile size");
    }
}

} // namespace mf::dense
