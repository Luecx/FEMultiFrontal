#include "ldlt_tiled_front.h"
#include "memory.h"
#include <atomic>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace mf::dense {
namespace {
// Compute the separable row and column address components just once.
// For a tiled matrix the row term includes the physical triangular tile-row
// offset. The column term contains the tile column and within-tile index.
struct TransferIndex {
    std::size_t sr, dr, sc, dc;
};
struct TransferRun {
    int begin, end;
    std::size_t sc, dc;
};
struct TransferGroup {
    int begin, end, run_begin, run_end;
    int source_block, target_block;
    std::size_t sc_base, dc_base;
    bool full_source, full_target;
};
struct TransferPlan {
    std::vector<TransferIndex> ids;
    std::vector<TransferRun> runs;
    std::vector<TransferGroup> groups;
};

std::size_t row_part(int i,int tile) {
    const auto r=static_cast<std::size_t>(i);
    if (!tile) { return r*(r+1)/2; }
    const auto tr=r/tile;
    return tr*(tr+1)/2*tile*tile+(r%tile)*tile;
}
std::size_t column_part(int i,int tile) {
    const auto c=static_cast<std::size_t>(i);
    return tile ? (c/tile)*tile*tile+c%tile : c;
}

TransferPlan plan_transfer(int count,int st,int so,const int* si,
                           int dt,int to,const int* di) {
    TransferPlan p;
    p.ids.reserve(count);
    p.runs.reserve(count);
    p.groups.reserve(count/std::max(1,std::max(st,dt))+4);
    int prior_s=-2,prior_d=-2;
    for (int i=0;i<count;++i) {
        const int s=so+(si?si[i]:i), d=to+(di?di[i]:i);
        const int sb=st?s/st:0, db=dt?d/dt:0;
        const auto sc=column_part(s,st), dc=column_part(d,dt);
        if (p.groups.empty() || p.groups.back().source_block!=sb ||
                                p.groups.back().target_block!=db) {
            p.groups.push_back({i,i,static_cast<int>(p.runs.size()),
                static_cast<int>(p.runs.size()),sb,db,sc,dc,
                st && s%st==0,dt && d%dt==0});
            prior_s=prior_d=-2;
        }
        auto& g=p.groups.back();
        if (s!=prior_s+1 || d!=prior_d+1) {
            p.runs.push_back({i,i,sc,dc});
        }
        p.runs.back().end=i+1;
        g.end=i+1;
        g.run_end=static_cast<int>(p.runs.size());
        p.ids.push_back({row_part(s,st),row_part(d,dt),sc,dc});
        prior_s=s; prior_d=d;
    }
    for (auto& g:p.groups) {
        const bool one_run=g.run_end==g.run_begin+1;
        g.full_source=g.full_source && one_run && g.end-g.begin==st;
        g.full_target=g.full_target && one_run && g.end-g.begin==dt;
    }
    return p;
}

template<bool Add>
inline void transfer_span(double* dst,const double* src,int n) {
    if constexpr (!Add) {
        std::memcpy(dst,src,static_cast<std::size_t>(n)*sizeof(double));
    } else {
        int j=0;
#if defined(__AVX2__)
        for (;j+4<=n;j+=4) {
            _mm256_storeu_pd(dst+j,_mm256_add_pd(_mm256_loadu_pd(dst+j),_mm256_loadu_pd(src+j)));
        }
#endif
        for (;j<n;++j) { dst[j]+=src[j]; }
    }
}

template<bool Add>
inline void transfer_one(double& dst,double src) {
    if constexpr (Add) { dst+=src; } else { dst=src; }
}

template<bool Add,bool Diagonal>
void transfer_group(const TransferPlan& p,const TransferGroup& rg,const TransferGroup& cg,
                    const double* source,double* target) {
    // All columns precede all rows in off-diagonal group pairs. No lower
    // triangular clipping is needed there. Full single runs use a short
    // vector copy/add per row, with no index lookup in the numerical loop.
    if (cg.run_end-cg.run_begin==1) {
        const auto& run=p.runs[cg.run_begin];
        const int length=run.end-run.begin;
        for (int r=rg.begin;r<rg.end;++r) {
            const int n=Diagonal?std::min(length,r-run.begin+1):length;
            transfer_span<Add>(target+p.ids[r].dr+run.dc,source+p.ids[r].sr+run.sc,n);
        }
        return;
    }
    for (int r=rg.begin;r<rg.end;++r) {
        const auto* src=source+p.ids[r].sr;
        auto* dst=target+p.ids[r].dr;
        for (int j=cg.run_begin;j<cg.run_end;++j) {
            const auto& run=p.runs[j];
            if constexpr (Diagonal) { if (run.begin>r) { break; } }
            const int length=Diagonal?std::min(run.end-run.begin,r-run.begin+1):run.end-run.begin;
            if (length==1) { transfer_one<Add>(dst[run.dc],src[run.sc]); }
            else { transfer_span<Add>(dst+run.dc,src+run.sc,length); }
        }
    }
}

template<bool Add>
void transfer(const TransferPlan& p,int st,int dt,const double* src,double* dst) {
    for (std::size_t i=0;i<p.groups.size();++i) {
        const auto& rg=p.groups[i];
        for (std::size_t j=0;j<i;++j) {
            const auto& cg=p.groups[j];
            if (st==dt && st && rg.full_source && rg.full_target &&
                                cg.full_source && cg.full_target) {
                // Both rectangular physical tiles coincide with the mapped
                // logical tile. All rows and columns are live: one bulk
                // transfer, no per-row metadata or address computation.
                transfer_span<Add>(dst+p.ids[rg.begin].dr+cg.dc_base,
                                   src+p.ids[rg.begin].sr+cg.sc_base,st*st);
            } else {
                transfer_group<Add,false>(p,rg,cg,src,dst);
            }
        }
        transfer_group<Add,true>(p,rg,rg,src,dst);
    }
}

struct ActiveTile {
    int physical, begin, end;
};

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

template<int T>
void update(int origin,int dim,const std::vector<int>& active,int rank,
            const double* left,const double* right,double* storage) {
    if (rank<=0 || active.empty()) { return; }
    // Group active physical indices by tile; the physical tile IDs may have
    // gaps. Pack both input panels once into rank-major T-wide aligned rows.
    std::vector<ActiveTile> groups;
    for (int j=0;j<static_cast<int>(active.size());) {
        const int physical=(origin+active[j])/T;
        int end=j+1;
        while (end<static_cast<int>(active.size()) && (origin+active[end])/T==physical) { ++end; }
        groups.push_back({physical,j,end});
        j=end;
    }
    const std::size_t pitch=static_cast<std::size_t>(rank)*T;
    memory::UninitializedValues panels(groups.size()*pitch*2);
    double* ap=panels.data();
    double* bp=ap+groups.size()*pitch;
    for (std::size_t g=0;g<groups.size();++g) {
        const auto group=groups[g];
        for (int p=0;p<rank;++p) {
            const auto src=static_cast<std::size_t>(p)*dim;
            const auto dst=g*pitch+static_cast<std::size_t>(p)*T;
            for (int j=group.begin;j<group.end;++j) {
                const int i=active[j], local=(origin+i)%T;
                ap[dst+local]=left[src+i];
                bp[dst+local]=right[src+i];
            }
        }
    }
    std::atomic<bool> bad{false};
    auto update_tile_row=[&](int gi) {
        const auto rg=groups[gi];
        const double* a=ap+static_cast<std::size_t>(gi)*pitch;
        for (int gj=0;gj<=gi;++gj) {
            const auto cg=groups[gj];
            const double* b=bp+static_cast<std::size_t>(gj)*pitch;
            double* tile=storage+front_lower_offset(rg.physical*T,cg.physical*T,T);
            // Off-diagonal tiles are full rectangles of active indices.
            // Diagonal tiles restrict each row to its original lower prefix.
            auto scalar=[&](int row,int col) {
                double& target=tile[row*T+col];
                double v=target;
                for (int p=0;p<rank;++p) {
                    const auto off=static_cast<std::size_t>(p)*T;
                    v-=a[off+row]*b[off+col];
                }
                if (!std::isfinite(v)) { bad.store(true,std::memory_order_relaxed); }
                target=v;
            };
            for (int i=rg.begin;i<rg.end;) {
                int rows[4];
                int mr=1;
#if defined(__AVX2__) && defined(__FMA__)
                if (i+4<=rg.end) { mr=4; }
#endif
                for (int r=0;r<mr;++r) { rows[r]=(origin+active[i+r])%T; }
                int j=cg.begin;
                const int end=gi==gj ? i+1 : cg.end;
                while (j<end) {
                    const int col=(origin+active[j])%T;
                    int nr=1;
#if defined(__AVX2__) && defined(__FMA__)
                    if (j+8<=end && active[j+7]==active[j]+7) { nr=8; }
                    else if (j+4<=end && active[j+3]==active[j]+3) { nr=4; }
                    bool ok=true;
                    if (nr==8) {
                        if (mr==4) {
                            ok=col%4==0 ? micro<T,4,8,true>(tile,rows,col,rank,a,b)
                                        : micro<T,4,8,false>(tile,rows,col,rank,a,b);
                        } else {
                            ok=col%4==0 ? micro<T,1,8,true>(tile,rows,col,rank,a,b)
                                        : micro<T,1,8,false>(tile,rows,col,rank,a,b);
                        }
                    } else if (nr==4) {
                        if (mr==4) {
                            ok=col%4==0 ? micro<T,4,4,true>(tile,rows,col,rank,a,b)
                                        : micro<T,4,4,false>(tile,rows,col,rank,a,b);
                        } else {
                            ok=col%4==0 ? micro<T,1,4,true>(tile,rows,col,rank,a,b)
                                        : micro<T,1,4,false>(tile,rows,col,rank,a,b);
                        }
                    }
                    if (!ok) { bad.store(true,std::memory_order_relaxed); return; }
#endif
                    if (nr==1) {
                        for (int r=0;r<mr;++r) { scalar(rows[r],col); }
                    }
                    j+=nr;
                }
                if (gi==gj) {
                    for (int r=1;r<mr;++r) {
                        for (int q=end;q<=i+r;++q) {
                            scalar(rows[r],(origin+active[q])%T);
                        }
                    }
                }
                i+=mr;
            }
        }
    };
    const int count=static_cast<int>(groups.size());
#ifdef _OPENMP
    if (omp_in_parallel() && omp_get_num_threads()>1 &&
        static_cast<double>(active.size())*active.size()*rank>=5e7 && count>=8) {
        const int jobs=std::min(count,4*omp_get_num_threads());
#pragma omp taskloop grainsize(1) shared(update_tile_row)
        for (int job=0;job<jobs;++job) {
            const int first=static_cast<int>(count*std::sqrt(static_cast<double>(job)/jobs));
            const int last=static_cast<int>(count*std::sqrt(static_cast<double>(job+1)/jobs));
            for (int i=first;i<last;++i) { update_tile_row(i); }
        }
    } else
#endif
    {
        for (int i=0;i<count;++i) { update_tile_row(i); }
    }
    if (bad.load(std::memory_order_relaxed)) {
        throw std::runtime_error("Nonfinite tile-storage LDLT Schur update");
    }
}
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

void transfer_tiled_lower(int count,int source_tile,int source_origin,
    const int* source_indices,const double* source,
    int target_tile,int target_origin,const int* target_indices,double* target,
    bool add) {
    if (count<=0) { return; }
    const auto p=plan_transfer(count,source_tile,source_origin,source_indices,
                              target_tile,target_origin,target_indices);
    if (add) { transfer<true>(p,source_tile,target_tile,source,target); }
    else { transfer<false>(p,source_tile,target_tile,source,target); }
}

void rank_k_ldlt_tile_storage(int tile,int origin,int dim,
    const std::vector<int>& active,int rank,const double* left,
    const double* right,double* storage) {
    switch (tile) {
    case 16: update<16>(origin,dim,active,rank,left,right,storage); break;
    case 32: update<32>(origin,dim,active,rank,left,right,storage); break;
    case 64: update<64>(origin,dim,active,rank,left,right,storage); break;
    default: throw std::runtime_error("Unsupported LDLT front tile size");
    }
}
} // namespace mf::dense
