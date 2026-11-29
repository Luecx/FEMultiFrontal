// Standalone synthetic LDLT kernel experiments. Nothing in this executable
// changes production solver dispatch. All candidates run against an oracle.
#include "ldlt_tiled_front.h"
#include "ldlt_full_tile.h"
#include "ldlt_indexed_schur.h"
#include "ldlt_schur.h"
#include "ldlt_extend_add.h"
#include "memory.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {
using mf::memory::Values;
using mf::dense::front_lower_offset;
using mf::dense::front_storage_entries;

struct Options {
    int dim=512,rank=32,tile=32,origin=19,rounds=9,warmups=2;
    std::string op="all",layout="contiguous",active_runs;
    int allocated=0;
};

double cpu_time() {
#if defined(__linux__)
    timespec ts{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&ts)==0) {
        return static_cast<double>(ts.tv_sec)+static_cast<double>(ts.tv_nsec)*1e-9;
    }
#endif
    return static_cast<double>(std::clock())/CLOCKS_PER_SEC;
}

double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    const auto n=v.size();
    return n%2?v[n/2]:(v[n/2-1]+v[n/2])*.5;
}
double sample(int r,int c) {
    return .2*std::sin(.117*r+.071*c)+.1*std::cos(.013*r-.19*c);
}
std::vector<int> active_ids(const Options& o) {
    std::vector<int> ids;
    if (!o.active_runs.empty()) {
        std::size_t pos=0;
        while (pos<o.active_runs.size()) {
            const auto next=o.active_runs.find(';',pos);
            const auto run=o.active_runs.substr(pos,next==std::string::npos?next:next-pos);
            const auto sep=run.find(':');
            if (sep==std::string::npos) { throw std::runtime_error("invalid active run"); }
            const int first=std::stoi(run.substr(0,sep)),last=std::stoi(run.substr(sep+1));
            if (first<0 || last<first || last>=o.dim || (!ids.empty() && first<=ids.back())) {
                throw std::runtime_error("active runs not sorted or outside front");
            }
            for (int i=first;i<=last;++i) { ids.push_back(i); }
            if (next==std::string::npos) { break; }
            pos=next+1;
        }
        if (ids.empty()) { throw std::runtime_error("empty replay pattern"); }
        return ids;
    }
    for (int i=0;i<o.dim;++i) {
        if (o.layout=="holes" && i%37==3) { continue; }
        if (o.layout=="tail" && (i<o.dim/8 || (i<o.dim/4 && i%11==3))) { continue; }
        if (o.layout=="fragmented" && i%3==1) { continue; }
        ids.push_back(i);
    }
    return ids;
}

struct Buffer {
    Values initial,expected,work;
    explicit Buffer(std::size_t n):initial(n),expected(n),work(n) {}
    void prepare() { expected=initial; }
    void reset() { std::copy(initial.begin(),initial.end(),work.begin()); }
    void validate(const std::string& label,bool exact) const {
        for (std::size_t i=0;i<work.size();++i) {
            const auto v=work[i],ref=expected[i];
            if (!std::isfinite(v) || (exact?v!=ref:std::abs(v-ref)>2e-11*std::max(1.0,std::abs(ref)))) {
                throw std::runtime_error(label+" mismatch at "+std::to_string(i)+
                    " actual="+std::to_string(v)+" expected="+std::to_string(ref));
            }
        }
    }
};

struct Candidate {
    std::string name;
    Buffer* buffer;
    std::function<void(double*)> run;
    std::vector<double> times;
};
using Candidates=std::vector<Candidate>;

void add(Candidates& v,std::string name,Buffer& b,std::function<void(double*)> f) {
    v.push_back({std::move(name),&b,std::move(f),{}});
}

void benchmark(const Options& o,const std::string& op,Candidates& v,
               double work_units,const char* unit,bool exact) {
    std::vector<std::size_t> order(v.size());
    std::iota(order.begin(),order.end(),0);
    std::mt19937 rng(9821);
    // First call validates every candidate, including padding/guard entries.
    // Even --warmups 0 keeps this mandatory correctness pass.
    for (auto& c:v) {
        c.buffer->reset();
        c.run(c.buffer->work.data());
        c.buffer->validate(op+"/"+c.name,exact);
    }
    for (int round=-o.warmups;round<o.rounds;++round) {
        std::shuffle(order.begin(),order.end(),rng);
        for (auto i:order) {
            auto& c=v[i];
            c.buffer->reset(); // outside timed interval; warm-cache protocol
            const auto start=cpu_time();
            c.run(c.buffer->work.data());
            const auto elapsed=cpu_time()-start;
            if (round>=0) { c.times.push_back(elapsed); }
        }
    }
    // Final validation prevents silent divergence in timed iterations.
    for (auto& c:v) {
        c.buffer->reset();
        c.run(c.buffer->work.data());
        c.buffer->validate(op+"/"+c.name,exact);
    }
    const auto baseline=median(v.front().times);
    std::stable_sort(v.begin(),v.end(),[](const auto& a,const auto& b) {
        return median(a.times)<median(b.times);
    });
    for (std::size_t i=0;i<v.size();++i) {
        const auto& c=v[i];
        const double t=median(c.times);
        std::vector<double> deviations;
        for (double s:c.times) { deviations.push_back(std::abs(s-t)); }
        std::cout << op << ',' << o.dim << ',' << o.rank << ',' << o.tile << ','
                  << o.origin << ',' << o.layout << ',' << i+1 << ',' << c.name << ','
                  << std::setprecision(10) << t << ',' << median(deviations) << ','
                  << (t>0?baseline/t:0) << ',' << (t>0?work_units/t/1e9:0) << ',' << unit << '\n';
    }
}

// Five genuine register shapes, crossed with two input-panel layouts and
// two tile traversal orders. Each variant keeps C in registers across rank.
template<int MR,int NR>
void rectangle(double* dst,int stride,const int* rows,int col,
               const double* a,const double* b,int apitch,int bpitch,int rank,
               const int* ar,int bc) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256d c[MR][NR/4];
    for (int i=0;i<MR;++i) for (int j=0;j<NR/4;++j) {
        c[i][j]=_mm256_loadu_pd(dst+rows[i]*stride+col+4*j);
    }
    for (int p=0;p<rank;++p) {
        __m256d u[NR/4];
        for (int j=0;j<NR/4;++j) { u[j]=_mm256_loadu_pd(b+p*bpitch+bc+4*j); }
        for (int i=0;i<MR;++i) {
            const auto l=_mm256_broadcast_sd(a+p*apitch+ar[i]);
            for (int j=0;j<NR/4;++j) { c[i][j]=_mm256_fnmadd_pd(l,u[j],c[i][j]); }
        }
    }
    const auto sign=_mm256_set1_pd(-0.0);
    const auto limit=_mm256_set1_pd(std::numeric_limits<double>::max());
    for (int i=0;i<MR;++i) for (int j=0;j<NR/4;++j) {
        if (_mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign,c[i][j]),limit,_CMP_LE_OQ))!=15) {
            throw std::runtime_error("nonfinite SIMD kernel");
        }
        _mm256_storeu_pd(dst+rows[i]*stride+col+4*j,c[i][j]);
    }
#else
    for (int i=0;i<MR;++i) for (int j=0;j<NR;++j) {
        auto& v=dst[rows[i]*stride+col+j];
        for (int p=0;p<rank;++p) { v-=a[p*apitch+ar[i]]*b[p*bpitch+bc+j]; }
        if (!std::isfinite(v)) { throw std::runtime_error("nonfinite portable kernel"); }
    }
#endif
}

struct Group { int begin,end,physical; };
std::vector<Group> groups(const Options& o,const std::vector<int>& ids) {
    std::vector<Group> g;
    for (int i=0;i<static_cast<int>(ids.size());) {
        int j=i+1, tile=(o.origin+ids[i])/o.tile;
        while (j<static_cast<int>(ids.size()) && (o.origin+ids[j])/o.tile==tile) { ++j; }
        g.push_back({i,j,tile}); i=j;
    }
    return g;
}

template<int MR,int NR,bool Pack,bool Columns>
void schur_candidate(const Options& o,const std::vector<int>& ids,
                     const Values& left,const Values& right,double* dst) {
    const auto g=groups(o,ids);
    const int T=o.tile,k=o.rank;
    const auto pitch=static_cast<std::size_t>(T)*k;
    mf::memory::UninitializedValues scratch(Pack?2*g.size()*pitch:0);
    if constexpr (Pack) {
        for (std::size_t t=0;t<g.size();++t) for (int p=0;p<k;++p) {
            for (int i=g[t].begin;i<g[t].end;++i) {
                const int idx=ids[i],r=(o.origin+idx)%T;
                scratch[t*pitch+p*T+r]=left[p*o.dim+idx];
                scratch[(g.size()+t)*pitch+p*T+r]=right[p*o.dim+idx];
            }
        }
    }
    auto tile_update=[&](int ri,int ci) {
        const auto rg=g[ri],cg=g[ci];
        double* out=dst+front_lower_offset(rg.physical*T,cg.physical*T,T);
        const double* a=Pack?scratch.data()+ri*pitch:left.data();
        const double* b=Pack?scratch.data()+(g.size()+ci)*pitch:right.data();
        const int P=Pack?T:o.dim;
        auto scalar=[&](int i,int j) {
            const int r=(o.origin+ids[i])%T,c=(o.origin+ids[j])%T;
            const int ar=Pack?r:ids[i],bc=Pack?c:ids[j];
            auto& v=out[r*T+c];
            for (int p=0;p<k;++p) { v-=a[p*P+ar]*b[p*P+bc]; }
            if (!std::isfinite(v)) { throw std::runtime_error("nonfinite scalar kernel"); }
        };
        for (int i=rg.begin;i<rg.end;) {
            const int mr=i+MR<=rg.end?MR:1;
            const int end=ri==ci?i+1:cg.end;
            int rows[MR],ar[MR];
            for (int r=0;r<mr;++r) {
                rows[r]=(o.origin+ids[i+r])%T;
                ar[r]=Pack?rows[r]:ids[i+r];
            }
            for (int j=cg.begin;j<end;) {
                const int col=(o.origin+ids[j])%T,bc=Pack?col:ids[j];
                if (j+NR<=end && ids[j+NR-1]==ids[j]+NR-1) {
                    if (mr==MR) { rectangle<MR,NR>(out,T,rows,col,a,b,P,P,k,ar,bc); }
                    else { rectangle<1,NR>(out,T,rows,col,a,b,P,P,k,ar,bc); }
                    j+=NR;
                } else if (j+4<=end && ids[j+3]==ids[j]+3) {
                    if (mr==MR) { rectangle<MR,4>(out,T,rows,col,a,b,P,P,k,ar,bc); }
                    else { rectangle<1,4>(out,T,rows,col,a,b,P,P,k,ar,bc); }
                    j+=4;
                } else {
                    for (int r=0;r<mr;++r) { scalar(i+r,j); }
                    ++j;
                }
            }
            if (ri==ci) for (int r=1;r<mr;++r) for (int j=end;j<=i+r;++j) { scalar(i+r,j); }
            i+=mr;
        }
    };
    const int n=static_cast<int>(g.size());
    if constexpr (Columns) {
        for (int c=0;c<n;++c) for (int r=c;r<n;++r) { tile_update(r,c); }
    } else {
        for (int r=0;r<n;++r) for (int c=0;c<=r;++c) { tile_update(r,c); }
    }
}

template<int MR,int NR>
void register_schur(Candidates& v,Buffer& buf,const Options& o,
                    const std::vector<int>& ids,const Values& l,const Values& r) {
    const std::string shape=std::to_string(MR)+"x"+std::to_string(NR);
    add(v,shape+"-direct-row",buf,[&](double* dst){ schur_candidate<MR,NR,false,false>(o,ids,l,r,dst); });
    add(v,shape+"-direct-col",buf,[&](double* dst){ schur_candidate<MR,NR,false,true>(o,ids,l,r,dst); });
    add(v,shape+"-pack-row",buf,[&](double* dst){ schur_candidate<MR,NR,true,false>(o,ids,l,r,dst); });
    add(v,shape+"-pack-col",buf,[&](double* dst){ schur_candidate<MR,NR,true,true>(o,ids,l,r,dst); });
}

void run_schur(const Options& o) {
    const auto ids=active_ids(o);
    const int n=o.allocated?o.allocated:o.origin+o.dim+7;
    Values l(static_cast<std::size_t>(o.rank)*o.dim),r(l.size());
    for (int p=0;p<o.rank;++p) for (int i=0;i<o.dim;++i) {
        l[p*o.dim+i]=sample(p,i);
        r[p*o.dim+i]=(p%2?-.7:.9)*sample(i,p);
    }
    Buffer packed(front_storage_entries(n,0)),tiled(front_storage_entries(n,o.tile));
    auto fill=[&](Buffer& b,int tile) {
        std::fill(b.initial.begin(),b.initial.end(),1.25);
        b.prepare();
        for (int i:ids) for (int j:ids) {
            if (j>i) { break; }
            auto& x=b.expected[front_lower_offset(o.origin+i,o.origin+j,tile)];
            for (int p=0;p<o.rank;++p) { x-=l[p*o.dim+i]*r[p*o.dim+j]; }
        }
    };
    fill(packed,0);fill(tiled,o.tile);
    Candidates v;
    add(v,"packed-production",packed,[&](double* x){
        mf::dense::rank_k_ldlt_indexed_packed(o.origin,o.dim,ids,o.rank,l.data(),r.data(),x);
    });
    add(v,"tile-production",tiled,[&](double* x){
        mf::dense::rank_k_ldlt_tile_storage(o.tile,o.origin,o.dim,ids,o.rank,l.data(),r.data(),x);
    });
    if (o.op=="schur-full") {
        add(v,"full-4x8",tiled,[&](double* x) {
            mf::dense::full_4x8(o.tile,o.origin,o.dim,ids,o.rank,l.data(),r.data(),x);
        });
        add(v,"full-4x8-u2",tiled,[&](double* x) {
            mf::dense::full_4x8_u2(o.tile,o.origin,o.dim,ids,o.rank,l.data(),r.data(),x);
        });
        add(v,"full-4x8-u4",tiled,[&](double* x) {
            mf::dense::full_4x8_u4(o.tile,o.origin,o.dim,ids,o.rank,l.data(),r.data(),x);
        });
        add(v,"full-4x8-fixed",tiled,[&](double* x) {
            mf::dense::full_4x8_fixed(o.tile,o.origin,o.dim,ids,o.rank,l.data(),r.data(),x);
        });
        add(v,"full-8x4",tiled,[&](double* x) {
            mf::dense::full_8x4(o.tile,o.origin,o.dim,ids,o.rank,l.data(),r.data(),x);
        });
        add(v,"full-2x16",tiled,[&](double* x) {
            mf::dense::full_2x16(o.tile,o.origin,o.dim,ids,o.rank,l.data(),r.data(),x);
        });
        benchmark(o,"schur",v,static_cast<double>(ids.size())*(ids.size()+1)*o.rank,"GFLOP/s",false);
        return;
    }
    const std::array<const char*,6> hole_names={"mask-4x4","mask-4x8","blend-4x8","dense-scratch","compact-scratch","adaptive-75"};
    for (int mode=0;mode<static_cast<int>(hole_names.size());++mode) {
        if (o.op=="schur-replay" && mode!=0 && mode!=2) { continue; }
        add(v,hole_names[mode],tiled,[&,mode](double* x) {
            mf::dense::rank_k_ldlt_tile_holes(mode,o.tile,o.origin,o.dim,ids,o.rank,l.data(),r.data(),x);
        });
    }
    if (o.op!="schur-holes" && o.op!="schur-replay") {
    register_schur<2,8>(v,tiled,o,ids,l,r);
    register_schur<4,4>(v,tiled,o,ids,l,r);
    register_schur<4,8>(v,tiled,o,ids,l,r);
    register_schur<6,8>(v,tiled,o,ids,l,r);
    register_schur<4,12>(v,tiled,o,ids,l,r);
    }
    benchmark(o,"schur",v,static_cast<double>(ids.size())*(ids.size()+1)*o.rank,"GFLOP/s",false);
}

// Transfer experiments: independently precompute physical row/column
// offsets. Five group widths crossed with two traversal directions and
// scalar vs contiguous-run transfers. These work for arbitrary monotone
// maps, different physical offsets, and mixed packed/tile layouts.
struct Address { std::size_t sr,sc,dr,dc; int s,d; };
std::size_t row_part(int r,int t) { return front_lower_offset(r,0,t); }
std::size_t col_part(int c,int t) {
    return t?static_cast<std::size_t>(c/t)*t*t+c%t:static_cast<std::size_t>(c);
}
template<bool Add,bool Runs>
void transfer_block(const std::vector<Address>& a,int rb,int re,int cb,int ce,
                    bool diagonal,const double* src,double* dst) {
    // Identify contiguous spans once per column group, rather than per row.
    for (int c=cb;c<ce;) {
        int end=c+1;
        if constexpr (Runs) {
            while (end<ce && a[end].sc==a[end-1].sc+1 && a[end].dc==a[end-1].dc+1) { ++end; }
        }
        for (int r=rb;r<re;++r) {
            const int len=diagonal?std::min(end,r+1)-c:end-c;
            if (len<=0) { continue; }
            const auto* from=src+a[r].sr+a[c].sc;
            auto* to=dst+a[r].dr+a[c].dc;
            if constexpr (!Add && Runs) {
                std::memcpy(to,from,static_cast<std::size_t>(len)*sizeof(double));
            } else if constexpr (Add && Runs) {
                int j=0;
#if defined(__AVX2__)
                for (;j+4<=len;j+=4) {
                    _mm256_storeu_pd(to+j,_mm256_add_pd(_mm256_loadu_pd(to+j),_mm256_loadu_pd(from+j)));
                }
#endif
                for (;j<len;++j) { to[j]+=from[j]; }
            } else if constexpr (Add) { *to+=*from; }
            else { *to=*from; }
        }
        c=end;
    }
}

template<bool Add,bool Runs,bool Columns>
void transfer_candidate(int block,int st,int so,const std::vector<int>& si,
                        const double* src,int dt,int to,const std::vector<int>& di,double* dst) {
    const int n=static_cast<int>(si.size());
    std::vector<Address> a;
    a.reserve(n);
    std::vector<int> boundaries{0};
    for (int i=0;i<n;++i) {
        const int s=so+si[i],d=to+di[i];
        if (i && (i-boundaries.back()>=block ||
                  (st && s/st!=a.back().s/st) || (dt && d/dt!=a.back().d/dt))) {
            boundaries.push_back(i);
        }
        a.push_back({row_part(s,st),col_part(s,st),row_part(d,dt),col_part(d,dt),s,d});
    }
    boundaries.push_back(n);
    const int g=static_cast<int>(boundaries.size())-1;
    auto pair=[&](int r,int c) {
        transfer_block<Add,Runs>(a,boundaries[r],boundaries[r+1],boundaries[c],boundaries[c+1],
            r==c,src,dst);
    };
    if constexpr (Columns) {
        for (int c=0;c<g;++c) for (int r=c;r<g;++r) { pair(r,c); }
    } else {
        for (int r=0;r<g;++r) for (int c=0;c<=r;++c) { pair(r,c); }
    }
}

template<bool Add>
void run_transfer(const Options& o) {
    auto active=active_ids(o);
    std::vector<int> identity(active.size());
    std::iota(identity.begin(),identity.end(),0);
    const auto& si=Add?identity:active;
    const auto& di=Add?active:identity;
    const int so=o.origin,to=Add?o.origin+7:0;
    const int sn=so+o.dim+7,dn=to+o.dim+7,n=static_cast<int>(active.size());
    const int T=o.tile;
    Values ps(front_storage_entries(sn,0),-7.5),ts(front_storage_entries(sn,T),-7.5);
    Buffer packed(front_storage_entries(dn,0)),tiled(front_storage_entries(dn,T));
    auto init=[&](int tile,Values& src,Buffer& b) {
        std::fill(b.initial.begin(),b.initial.end(),1.25); b.prepare();
        for (int r=0;r<n;++r) for (int c=0;c<=r;++c) {
            const double x=sample(r,c);
            src[front_lower_offset(so+si[r],so+si[c],tile)]=x;
            auto& d=b.expected[front_lower_offset(to+di[r],to+di[c],tile)];
            if constexpr (Add) { d+=x; } else { d=x; }
        }
    };
    init(0,ps,packed);init(T,ts,tiled);
    Candidates v;
    add(v,"packed-production-style",packed,[&](double* dst) {
        const auto plan=mf::dense::plan_segmented_extend_add(di);
        const bool contig=si.empty() || si.back()-si.front()+1==n;
        for (int r=0;r<n;++r) {
            const auto* from=ps.data()+front_lower_offset(so+si[r],so,0);
            auto* out=dst+front_lower_offset(to+di[r],to,0);
            if constexpr (Add) {
                if (plan.enabled) { mf::dense::extend_add_row_segmented(out,from,r,plan); }
                else for (int c=0;c<=r;++c) { out[di[c]]+=from[si[c]]; }
            } else {
                if (contig) { std::copy_n(from+si.front(),r+1,out); }
                else for (int c=0;c<=r;++c) { out[di[c]]=from[si[c]]; }
            }
        }
    });
    add(v,"tile-production",tiled,[&](double* x){
        mf::dense::transfer_tiled_lower(n,T,so,si.data(),ts.data(),T,to,di.data(),x,Add);
    });
    for (int B:{4,8,16,32,64}) {
        const auto prefix=std::to_string(B);
        add(v,prefix+"-scalar-row",tiled,[&,B](double* x){transfer_candidate<Add,false,false>(B,T,so,si,ts.data(),T,to,di,x);});
        add(v,prefix+"-scalar-col",tiled,[&,B](double* x){transfer_candidate<Add,false,true>(B,T,so,si,ts.data(),T,to,di,x);});
        add(v,prefix+"-runs-row",tiled,[&,B](double* x){transfer_candidate<Add,true,false>(B,T,so,si,ts.data(),T,to,di,x);});
        add(v,prefix+"-runs-col",tiled,[&,B](double* x){transfer_candidate<Add,true,true>(B,T,so,si,ts.data(),T,to,di,x);});
    }
    benchmark(o,Add?"extend-add":"copy",v,static_cast<double>(n)*(n+1)*.5*8*(Add?3:2),"logical-GB/s",true);
}

// Panel extraction approximates the real signed-batch trial import:
// gather active lower/trapezoidal entries into a row-major m x k buffer.
// Test two traversal directions and precomputed vs direct address arithmetic.
template<bool Precompute,bool Columns>
void gather_panel(int B,int tile,int origin,const std::vector<int>& ids,int k,
                  const double* src,double* dst) {
    const int m=static_cast<int>(ids.size());
    std::vector<std::size_t> rows,cols;
    if constexpr (Precompute) {
        rows.resize(m);cols.resize(k);
        for (int i=0;i<m;++i) { rows[i]=row_part(origin+ids[i],tile); }
        for (int j=0;j<k;++j) { cols[j]=col_part(origin+ids[j],tile); }
    }
    auto get=[&](int i,int j) {
        if constexpr (Precompute) { return src[rows[i]+cols[j]]; }
        else { return src[front_lower_offset(origin+ids[i],origin+ids[j],tile)]; }
    };
    auto block=[&](int ib,int jb) {
        const int ie=std::min(ib+B,m),je=std::min(jb+B,k);
        if constexpr (Columns) {
            for (int j=jb;j<je;++j) for (int i=std::max(ib,j);i<ie;++i) { dst[i*k+j]=get(i,j); }
        } else {
            for (int i=ib;i<ie;++i) for (int j=jb;j<std::min(je,i+1);++j) { dst[i*k+j]=get(i,j); }
        }
    };
    if constexpr (Columns) {
        for (int j=0;j<k;j+=B) for (int i=0;i<m;i+=B) { block(i,j); }
    } else {
        for (int i=0;i<m;i+=B) for (int j=0;j<k && j<i+B;j+=B) { block(i,j); }
    }
}

void run_gather(const Options& o) {
    const auto ids=active_ids(o);
    const int m=static_cast<int>(ids.size()),k=std::min(o.rank,m),n=o.origin+o.dim+7,T=o.tile;
    Values ps(front_storage_entries(n,0),-1.0),ts(front_storage_entries(n,T),-1.0);
    Buffer b(static_cast<std::size_t>(m)*k);
    std::fill(b.initial.begin(),b.initial.end(),1.25);b.prepare();
    for (int i=0;i<m;++i) for (int j=0;j<std::min(k,i+1);++j) {
        const auto x=sample(i,j);
        ps[front_lower_offset(o.origin+ids[i],o.origin+ids[j],0)]=x;
        ts[front_lower_offset(o.origin+ids[i],o.origin+ids[j],T)]=x;
        b.expected[i*k+j]=x;
    }
    Candidates v;
    add(v,"packed-production-style",b,[&](double* x) {
        for (int i=0;i<m;++i) for (int j=0;j<std::min(k,i+1);++j) {
            x[i*k+j]=ps[front_lower_offset(o.origin+ids[i],o.origin+ids[j],0)];
        }
    });
    add(v,"tile-production-style",b,[&](double* x) {
        for (int i=0;i<m;++i) for (int j=0;j<std::min(k,i+1);++j) {
            x[i*k+j]=ts[front_lower_offset(o.origin+ids[i],o.origin+ids[j],T)];
        }
    });
    for (int B:{4,8,16,32,64}) {
        const auto p=std::to_string(B);
        add(v,p+"-direct-row",b,[&,B](double* x){gather_panel<false,false>(B,T,o.origin,ids,k,ts.data(),x);});
        add(v,p+"-direct-col",b,[&,B](double* x){gather_panel<false,true>(B,T,o.origin,ids,k,ts.data(),x);});
        add(v,p+"-offset-row",b,[&,B](double* x){gather_panel<true,false>(B,T,o.origin,ids,k,ts.data(),x);});
        add(v,p+"-offset-col",b,[&,B](double* x){gather_panel<true,true>(B,T,o.origin,ids,k,ts.data(),x);});
    }
    benchmark(o,"panel-gather",v,8.0*2*(static_cast<double>(m)*k-k*(k-1)/2.0),"logical-GB/s",true);
}

// Dense rectangular rank-k subproblems: signed-batch suffix and lookahead
// cache correction. The same register shapes apply, but the dimensions and
// rank are those of each respective subproblem (not full frontal GEMM).
template<int MR,int NR,bool Columns,bool PackedA>
void rect_candidate(int m,int n,int k,const Values& l,const Values& r,double* dst) {
    // A row-block-major copy gives consecutive coefficients for each rank.
    // Padded pitch permits reading only initialized entries for tail rows.
    const int mp=(m+MR-1)/MR*MR;
    mf::memory::UninitializedValues a(PackedA?static_cast<std::size_t>(mp)*k:0);
    if constexpr (PackedA) {
        for (int i=0;i<m;i+=MR) for (int p=0;p<k;++p) {
            for (int z=0;z<std::min(MR,m-i);++z) {
                a[static_cast<std::size_t>(i)*k+p*MR+z]=l[p*m+i+z];
            }
        }
    }
    auto update=[&](int i,int j) {
        const int mr=std::min(MR,m-i),nr=std::min(NR,n-j);
        if (mr==MR && nr==NR) {
            int rows[MR],ar[MR];
            for (int z=0;z<MR;++z) { rows[z]=i+z; ar[z]=PackedA?z:i+z; }
            rectangle<MR,NR>(dst,n,rows,j,PackedA?a.data()+static_cast<std::size_t>(i)*k:l.data(),
                r.data(),PackedA?MR:m,n,k,ar,j);
        } else {
            for (int rr=i;rr<i+mr;++rr) for (int cc=j;cc<j+nr;++cc) {
                auto& v=dst[rr*n+cc];
                for (int p=0;p<k;++p) { v-=l[p*m+rr]*r[p*n+cc]; }
                if (!std::isfinite(v)) { throw std::runtime_error("nonfinite rectangular tail"); }
            }
        }
    };
    if constexpr (Columns) {
        for (int j=0;j<n;j+=NR) for (int i=0;i<m;i+=MR) { update(i,j); }
    } else {
        for (int i=0;i<m;i+=MR) for (int j=0;j<n;j+=NR) { update(i,j); }
    }
}
template<int MR,int NR>
void register_rect(Candidates& v,Buffer& b,int m,int n,int k,const Values& l,const Values& r) {
    const auto p=std::to_string(MR)+"x"+std::to_string(NR);
    add(v,p+"-direct-row",b,[&,m,n,k](double* x){rect_candidate<MR,NR,false,false>(m,n,k,l,r,x);});
    add(v,p+"-direct-col",b,[&,m,n,k](double* x){rect_candidate<MR,NR,true,false>(m,n,k,l,r,x);});
    add(v,p+"-pack-row",b,[&,m,n,k](double* x){rect_candidate<MR,NR,false,true>(m,n,k,l,r,x);});
    add(v,p+"-pack-col",b,[&,m,n,k](double* x){rect_candidate<MR,NR,true,true>(m,n,k,l,r,x);});
}

void run_rect(const Options& o,bool cache) {
    const int m=cache?8:o.dim,n=cache?o.dim:std::min(63,o.dim),k=std::min(o.rank,cache?64:16);
    Values l(static_cast<std::size_t>(m)*k),r(static_cast<std::size_t>(n)*k);
    for (int p=0;p<k;++p) {
        for (int i=0;i<m;++i) { l[p*m+i]=sample(i,p); }
        for (int j=0;j<n;++j) { r[p*n+j]=sample(p,j); }
    }
    Buffer b(static_cast<std::size_t>(m)*n);
    std::fill(b.initial.begin(),b.initial.end(),1.25);b.prepare();
    for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
        auto& v=b.expected[i*n+j];
        for (int p=0;p<k;++p) { v-=l[p*m+i]*r[p*n+j]; }
    }
    Candidates v;
    add(v,"rank1-stream-reference",b,[&](double* dst){
        for (int p=0;p<k;++p) for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
            dst[i*n+j]-=l[p*m+i]*r[p*n+j];
        }
        for (std::size_t i=0;i<b.initial.size();++i) {
            if (!std::isfinite(dst[i])) { throw std::runtime_error("nonfinite rank1 reference"); }
        }
    });
    register_rect<2,8>(v,b,m,n,k,l,r);
    register_rect<4,4>(v,b,m,n,k,l,r);
    register_rect<4,8>(v,b,m,n,k,l,r);
    register_rect<6,8>(v,b,m,n,k,l,r);
    register_rect<4,12>(v,b,m,n,k,l,r);
    benchmark(o,cache?"cache-update":"batch-update",v,2.0*m*n*k,"GFLOP/s",false);
}
} // namespace

int main(int argc,char** argv) {
    try {
        Options o;
        for (int i=1;i<argc;++i) {
            const std::string arg=argv[i];
            if (arg=="--help") {
                std::cout<<"ldlt_kernels --op all|schur|schur-holes|schur-replay|schur-full|copy|extend-add|panel-gather|cache-update|batch-update "
                    "--dim N --rank K --tile 16|32|64 --origin N --layout contiguous|holes|tail|fragmented "
                    "--rounds N --warmups N --allocated N --active-runs FIRST:LAST[;FIRST:LAST...]\n"; return 0;
            }
            if (i+1>=argc) { throw std::runtime_error("missing option value: "+arg); }
            const std::string value=argv[++i];
            if (arg=="--op") { o.op=value; }
            else if (arg=="--layout") { o.layout=value; }
            else if (arg=="--dim") { o.dim=std::stoi(value); }
            else if (arg=="--allocated") { o.allocated=std::stoi(value); }
            else if (arg=="--active-runs") { o.active_runs=value; }
            else if (arg=="--rank") { o.rank=std::stoi(value); }
            else if (arg=="--tile") { o.tile=std::stoi(value); }
            else if (arg=="--origin") { o.origin=std::stoi(value); }
            else if (arg=="--rounds") { o.rounds=std::stoi(value); }
            else if (arg=="--warmups") { o.warmups=std::stoi(value); }
            else { throw std::runtime_error("unknown option: "+arg); }
        }
        if (o.dim<1 || o.dim>8192 || o.rank<1 || o.rank>256 || o.origin<0 || o.origin>8192 ||
            (o.allocated && (o.allocated<o.origin+o.dim || o.allocated>16384)) ||
            o.rounds<1 || o.warmups<0 || (o.tile!=16 && o.tile!=32 && o.tile!=64) ||
            (o.layout!="contiguous" && o.layout!="holes" && o.layout!="tail" && o.layout!="fragmented")) {
            throw std::runtime_error("invalid benchmark parameters");
        }
        if ((!o.active_runs.empty() || o.allocated) &&
            o.op!="schur" && o.op!="schur-holes" && o.op!="schur-replay" && o.op!="schur-full") {
            throw std::runtime_error("explicit front patterns require Schur operation");
        }
        if (o.op=="schur-replay" && (o.active_runs.empty() || !o.allocated)) {
            throw std::runtime_error("schur-replay requires active runs and allocated extent");
        }
        if (o.op=="schur-full" && o.tile!=16) { throw std::runtime_error("schur-full requires tile 16"); }
        const std::vector<std::string> ops={"schur","schur-holes","schur-replay","schur-full","copy","extend-add","panel-gather","cache-update","batch-update"};
        if (o.op!="all" && std::find(ops.begin(),ops.end(),o.op)==ops.end()) {
            throw std::runtime_error("unknown operation");
        }
        std::cout<<"operation,dim,requested_rank,tile,origin,layout,position,variant,median_cpu_s,mad_s,speedup_vs_reference,throughput,unit\n";
        if (o.op=="all" || o.op=="schur" || o.op=="schur-holes" || o.op=="schur-replay" || o.op=="schur-full") { run_schur(o); }
        if (o.op=="all" || o.op=="copy") { run_transfer<false>(o); }
        if (o.op=="all" || o.op=="extend-add") { run_transfer<true>(o); }
        if (o.op=="all" || o.op=="panel-gather") { run_gather(o); }
        if (o.op=="all" || o.op=="cache-update") { run_rect(o,true); }
        if (o.op=="all" || o.op=="batch-update") { run_rect(o,false); }
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1;
    }
}
