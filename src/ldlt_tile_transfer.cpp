#include "ldlt_tiled_front.h"
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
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

} // namespace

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

} // namespace mf::dense
