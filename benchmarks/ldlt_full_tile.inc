#include "ldlt_tiled_front.h"
#include "memory.h"
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace mf::dense {
namespace {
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

// Benchmark-only full off-diagonal tile fast path. Explicitly named
// accumulators avoid relying on compiler scalarization of a register array.
#if defined(__AVX2__) && defined(__FMA__)
#if LAB_MR==4 && LAB_NR==8
template<int K>
inline bool full_micro(double* dst,const double* a,const double* b,int rank) {
    __m256d c0_0=_mm256_load_pd(dst+0);
    __m256d c0_1=_mm256_load_pd(dst+4);
    __m256d c1_0=_mm256_load_pd(dst+16);
    __m256d c1_1=_mm256_load_pd(dst+20);
    __m256d c2_0=_mm256_load_pd(dst+32);
    __m256d c2_1=_mm256_load_pd(dst+36);
    __m256d c3_0=_mm256_load_pd(dst+48);
    __m256d c3_1=_mm256_load_pd(dst+52);
    const int count=K?K:rank;
#if defined(__GNUC__) && !defined(__clang__)
#if LAB_UNROLL==2
#pragma GCC unroll 2
#elif LAB_UNROLL==4
#pragma GCC unroll 4
#elif LAB_UNROLL==1
#pragma GCC unroll 1
#endif
#endif
    for (int p=0;p<count;++p) {
        const auto b0=_mm256_load_pd(b+static_cast<std::size_t>(p)*16+0);
        const auto b1=_mm256_load_pd(b+static_cast<std::size_t>(p)*16+4);
        const auto a0=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+0);
        c0_0=_mm256_fnmadd_pd(a0,b0,c0_0);
        c0_1=_mm256_fnmadd_pd(a0,b1,c0_1);
        const auto a1=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+1);
        c1_0=_mm256_fnmadd_pd(a1,b0,c1_0);
        c1_1=_mm256_fnmadd_pd(a1,b1,c1_1);
        const auto a2=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+2);
        c2_0=_mm256_fnmadd_pd(a2,b0,c2_0);
        c2_1=_mm256_fnmadd_pd(a2,b1,c2_1);
        const auto a3=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+3);
        c3_0=_mm256_fnmadd_pd(a3,b0,c3_0);
        c3_1=_mm256_fnmadd_pd(a3,b1,c3_1);
    }
    const auto sign=_mm256_set1_pd(-0.0);
    const auto limit=_mm256_set1_pd(std::numeric_limits<double>::max());
    auto ok=_mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c0_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c0_1),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c1_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c1_1),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c2_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c2_1),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c3_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c3_1),limit,_CMP_LE_OQ));
    if (_mm256_movemask_pd(ok)!=15) { return false; }
    _mm256_store_pd(dst+0,c0_0);
    _mm256_store_pd(dst+4,c0_1);
    _mm256_store_pd(dst+16,c1_0);
    _mm256_store_pd(dst+20,c1_1);
    _mm256_store_pd(dst+32,c2_0);
    _mm256_store_pd(dst+36,c2_1);
    _mm256_store_pd(dst+48,c3_0);
    _mm256_store_pd(dst+52,c3_1);
    return true;
}
#elif LAB_MR==8 && LAB_NR==4
template<int K>
inline bool full_micro(double* dst,const double* a,const double* b,int rank) {
    __m256d c0_0=_mm256_load_pd(dst+0);
    __m256d c1_0=_mm256_load_pd(dst+16);
    __m256d c2_0=_mm256_load_pd(dst+32);
    __m256d c3_0=_mm256_load_pd(dst+48);
    __m256d c4_0=_mm256_load_pd(dst+64);
    __m256d c5_0=_mm256_load_pd(dst+80);
    __m256d c6_0=_mm256_load_pd(dst+96);
    __m256d c7_0=_mm256_load_pd(dst+112);
    const int count=K?K:rank;
#if defined(__GNUC__) && !defined(__clang__)
#if LAB_UNROLL==2
#pragma GCC unroll 2
#elif LAB_UNROLL==4
#pragma GCC unroll 4
#elif LAB_UNROLL==1
#pragma GCC unroll 1
#endif
#endif
    for (int p=0;p<count;++p) {
        const auto b0=_mm256_load_pd(b+static_cast<std::size_t>(p)*16+0);
        const auto a0=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+0);
        c0_0=_mm256_fnmadd_pd(a0,b0,c0_0);
        const auto a1=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+1);
        c1_0=_mm256_fnmadd_pd(a1,b0,c1_0);
        const auto a2=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+2);
        c2_0=_mm256_fnmadd_pd(a2,b0,c2_0);
        const auto a3=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+3);
        c3_0=_mm256_fnmadd_pd(a3,b0,c3_0);
        const auto a4=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+4);
        c4_0=_mm256_fnmadd_pd(a4,b0,c4_0);
        const auto a5=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+5);
        c5_0=_mm256_fnmadd_pd(a5,b0,c5_0);
        const auto a6=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+6);
        c6_0=_mm256_fnmadd_pd(a6,b0,c6_0);
        const auto a7=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+7);
        c7_0=_mm256_fnmadd_pd(a7,b0,c7_0);
    }
    const auto sign=_mm256_set1_pd(-0.0);
    const auto limit=_mm256_set1_pd(std::numeric_limits<double>::max());
    auto ok=_mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c0_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c1_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c2_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c3_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c4_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c5_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c6_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c7_0),limit,_CMP_LE_OQ));
    if (_mm256_movemask_pd(ok)!=15) { return false; }
    _mm256_store_pd(dst+0,c0_0);
    _mm256_store_pd(dst+16,c1_0);
    _mm256_store_pd(dst+32,c2_0);
    _mm256_store_pd(dst+48,c3_0);
    _mm256_store_pd(dst+64,c4_0);
    _mm256_store_pd(dst+80,c5_0);
    _mm256_store_pd(dst+96,c6_0);
    _mm256_store_pd(dst+112,c7_0);
    return true;
}
#elif LAB_MR==2 && LAB_NR==16
template<int K>
inline bool full_micro(double* dst,const double* a,const double* b,int rank) {
    __m256d c0_0=_mm256_load_pd(dst+0);
    __m256d c0_1=_mm256_load_pd(dst+4);
    __m256d c0_2=_mm256_load_pd(dst+8);
    __m256d c0_3=_mm256_load_pd(dst+12);
    __m256d c1_0=_mm256_load_pd(dst+16);
    __m256d c1_1=_mm256_load_pd(dst+20);
    __m256d c1_2=_mm256_load_pd(dst+24);
    __m256d c1_3=_mm256_load_pd(dst+28);
    const int count=K?K:rank;
#if defined(__GNUC__) && !defined(__clang__)
#if LAB_UNROLL==2
#pragma GCC unroll 2
#elif LAB_UNROLL==4
#pragma GCC unroll 4
#elif LAB_UNROLL==1
#pragma GCC unroll 1
#endif
#endif
    for (int p=0;p<count;++p) {
        const auto b0=_mm256_load_pd(b+static_cast<std::size_t>(p)*16+0);
        const auto b1=_mm256_load_pd(b+static_cast<std::size_t>(p)*16+4);
        const auto b2=_mm256_load_pd(b+static_cast<std::size_t>(p)*16+8);
        const auto b3=_mm256_load_pd(b+static_cast<std::size_t>(p)*16+12);
        const auto a0=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+0);
        c0_0=_mm256_fnmadd_pd(a0,b0,c0_0);
        c0_1=_mm256_fnmadd_pd(a0,b1,c0_1);
        c0_2=_mm256_fnmadd_pd(a0,b2,c0_2);
        c0_3=_mm256_fnmadd_pd(a0,b3,c0_3);
        const auto a1=_mm256_broadcast_sd(a+static_cast<std::size_t>(p)*16+1);
        c1_0=_mm256_fnmadd_pd(a1,b0,c1_0);
        c1_1=_mm256_fnmadd_pd(a1,b1,c1_1);
        c1_2=_mm256_fnmadd_pd(a1,b2,c1_2);
        c1_3=_mm256_fnmadd_pd(a1,b3,c1_3);
    }
    const auto sign=_mm256_set1_pd(-0.0);
    const auto limit=_mm256_set1_pd(std::numeric_limits<double>::max());
    auto ok=_mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c0_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c0_1),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c0_2),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c0_3),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c1_0),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c1_1),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c1_2),limit,_CMP_LE_OQ));
    ok=_mm256_and_pd(ok,_mm256_cmp_pd(_mm256_andnot_pd(sign,c1_3),limit,_CMP_LE_OQ));
    if (_mm256_movemask_pd(ok)!=15) { return false; }
    _mm256_store_pd(dst+0,c0_0);
    _mm256_store_pd(dst+4,c0_1);
    _mm256_store_pd(dst+8,c0_2);
    _mm256_store_pd(dst+12,c0_3);
    _mm256_store_pd(dst+16,c1_0);
    _mm256_store_pd(dst+20,c1_1);
    _mm256_store_pd(dst+24,c1_2);
    _mm256_store_pd(dst+28,c1_3);
    return true;
}
#else
#error Unsupported lab register shape
#endif

template<int K>
bool full_tile(double* tile,const double* a,const double* b,int rank) {
    for (int i=0;i<16;i+=LAB_MR) {
        for (int j=0;j<16;j+=LAB_NR) {
            if (!full_micro<K>(tile+i*16+j,a+i,b+j,rank)) { return false; }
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
#if defined(__AVX2__) && defined(__FMA__)
            if constexpr (T==16) {
                // A sorted group with 16 active IDs in one physical tile is
                // necessarily complete. Never touch upper diagonal or holes.
                if (gi!=gj && rg.end-rg.begin==16 && cg.end-cg.begin==16) {
                    bool ok;
#if LAB_FIXED
                    if (rank==63) { ok=full_tile<63>(tile,a,b,rank); }
                    else if (rank==48) { ok=full_tile<48>(tile,a,b,rank); }
                    else
#endif
                    { ok=full_tile<0>(tile,a,b,rank); }
                    if (!ok) { bad.store(true,std::memory_order_relaxed); return; }
                    continue;
                }
            }
#endif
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
} // namespace

void LAB_FUNCTION(int tile,int origin,int dim,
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
