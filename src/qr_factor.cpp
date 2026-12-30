#include "qr_factor.h"
#include "kernel/lapack/householder.h"
#include "multifrontal_engine.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <array>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace mf {
namespace {
struct Contribution {
    std::vector<int> slots,first;
    std::vector<std::size_t> ptr;
    memory::UninitializedValues values; // packed staircase, or inherited dense storage
    int ld=0;
    std::size_t offset=0;
    std::size_t bytes() const {return values.size()*sizeof(double)+ptr.size()*sizeof(std::size_t)+(slots.size()+first.size())*sizeof(int);}
};
struct ActiveHouseholder {int column,first,end;double tau;};
struct WorkspaceCounter {
    std::atomic<std::size_t> live{0},peak{0};
    void add(std::size_t n){auto x=live.fetch_add(n)+n;auto p=peak.load();while(p<x&&!peak.compare_exchange_weak(p,x)){}}
    void remove(std::size_t n){live.fetch_sub(n);}
};

// A front-owned scratch buffer is safe across nested OpenMP task scheduling;
// thread-local scratch could be reentered by another task on the same thread.
struct PanelScratch {
    memory::UninitializedValues v,t,tau,work,packed;
    std::vector<int> first,last,block_first,block_last;
    std::vector<std::size_t> offsets;
    void pack(int h,int b){
        const int blocks=h/8;
        block_first.resize(blocks);block_last.resize(blocks);offsets.resize(blocks);
        std::size_t size=0;int lo=0,hi=0;
        for(int i=0;i<blocks;++i){
            while(lo<b&&last[lo]<=i*8)++lo;
            while(hi<b&&first[hi]<(i+1)*8)++hi;
            hi=std::max(hi,lo);
            block_first[i]=lo;block_last[i]=hi;offsets[i]=size;
            size+=static_cast<std::size_t>(hi-lo)*8;
        }
        resize(packed,size);
        for(int i=0;i<blocks;++i)for(int j=block_first[i];j<block_last[i];++j)
            std::copy_n(v.data()+static_cast<std::size_t>(j)*h+i*8,8,packed.data()+offsets[i]+static_cast<std::size_t>(j-block_first[i])*8);
    }
    void resize(memory::UninitializedValues& x,std::size_t n){x.clear();x.resize(n);}
};

// All tasks below own disjoint ranges and share the existing traversal team.
template<class F> void qr_ranges(int count,double work,int threads,int grain,F&& fn){
#ifdef _OPENMP
    if(threads>1&&work>=200000.&&count>grain){
        int chunk=std::max(grain,((count+2*threads-1)/(2*threads)+grain-1)/grain*grain);
#pragma omp taskgroup
        {
            for(int i=0;i<count;i+=chunk){
                int last=std::min(count,i+chunk);
#pragma omp task firstprivate(i,last) shared(fn)
                fn(i,last);
            }
        }
        return;
    }
#else
    (void)work;(void)threads;(void)grain;
#endif
    fn(0,count);
}
// Factor a panel with Householder updates restricted to its staircase, then
// use compact WY on the remaining columns. Accepted rows occupy a contiguous
// prefix even if a pivot column is identically zero.
void factor_range(double* f,int m,int ld,int n,const std::vector<int>& end,int begin,int finish,int width,
        int& row,std::vector<ActiveHouseholder>& all,std::vector<int>& accepted,int threads,PanelScratch& scratch,bool adaptive) {
    if(m==0)return;
    for(int left=begin;left<finish;){
        int panel=width;
        if(adaptive){
            int height=m-row,remaining=n-left;
            if(height<=64||remaining<=32)panel=std::min(panel,8);
            else if(height<=256||remaining<=96)panel=std::min(panel,16);
        }
        int right=std::min(finish,left+panel),start=row,panel_start=left;
        left=right;
        const auto first_h=all.size();
        for(int j=panel_start;j<right;++j){
            int h=end[j]-row;
            if(h<=0)continue;
            double* col=f+static_cast<std::size_t>(j)*ld+row;
            auto hh=kernel::larfg(h,col);
            if(!hh.nonzero)continue;
            accepted.push_back(j);
            if(hh.tau!=0){
                all.push_back({j,row,end[j],hh.tau});
                if(j+1<right)kernel::larf_columns(h,col,hh.tau,f+static_cast<std::size_t>(j+1)*ld+row,ld,right-j-1);
            }
            ++row;
        }
        int b=static_cast<int>(all.size()-first_h);
        if(!b||right==n)continue;
        if(b==1){
            auto h=all.back();auto* v=f+static_cast<std::size_t>(h.column)*ld+h.first;
            kernel::larf_columns(h.end-h.first,v,h.tau,f+static_cast<std::size_t>(right)*ld+h.first,ld,n-right);
            continue;
        }
        int stop=all.back().end, height=stop-start;
        auto& v=scratch.v;auto& t=scratch.t;auto& tau=scratch.tau;
        scratch.resize(v,static_cast<std::size_t>(height)*b);
        scratch.resize(t,static_cast<std::size_t>(b)*b);scratch.resize(tau,b);scratch.first.resize(b);scratch.last.resize(b);
        for(int j=0;j<b;++j){
            auto h=all[first_h+j];scratch.first[j]=h.first-start;scratch.last[j]=h.end-start;auto* base=v.data()+static_cast<std::size_t>(j)*height;
            auto* dest=base+h.first-start;
            const auto* src=f+static_cast<std::size_t>(h.column)*ld+h.first;
            std::fill(base,dest,0.);dest[0]=1.;
            std::copy(src+1,src+h.end-h.first,dest+1);
            std::fill(base+h.end-start,base+height,0.);tau[j]=h.tau;
        }
        kernel::larft(height,b,v.data(),tau.data(),t.data(),scratch.first.data(),scratch.last.data());
        const bool pack=height>=8&&static_cast<double>(height)*b>=1024&&n-right>=16;
        if(pack)scratch.pack(height,b);
        // A single existing OpenMP team handles tree tasks and disjoint
        // trailing-column tiles. Work is allocated before spawning tasks.
        // Aim for several tiles per worker, with a work-based lower bound
        // to amortize task cost even for narrow/tall rectangular fronts.
        int tile=64;
        auto& work=scratch.work;scratch.resize(work,static_cast<std::size_t>(n-right)*b);
#ifdef _OPENMP
        const double per_col=static_cast<double>(height)*b;
        int target=std::max(4,static_cast<int>(std::ceil(static_cast<double>(n-right)/(2.0*threads))));
        const int minimum=std::clamp(static_cast<int>(std::ceil(80000./per_col)),4,128);
        if(threads>1)tile=std::clamp(((std::max(target,minimum)+3)/4)*4,4,128);
        if(threads>1 && per_col*(n-right)>300000. && n-right>tile){
#pragma omp taskgroup
            {
                for(int c=right;c<n;c+=tile){
                    int count=std::min(tile,n-c);
#pragma omp task firstprivate(c,count) shared(v,t,work,scratch)
                    kernel::larfb(height,b,count,v.data(),t.data(),f+static_cast<std::size_t>(c)*ld+start,ld,true,work.data()+static_cast<std::size_t>(c-right)*b,scratch.first.data(),scratch.last.data(),pack?scratch.packed.data():nullptr,scratch.offsets.data(),scratch.block_first.data(),scratch.block_last.data());
                }
            }
        }else
#else
        (void)threads;
#endif
        {
            for(int c=right;c<n;c+=tile)kernel::larfb(height,b,std::min(tile,n-c),v.data(),t.data(),
                f+static_cast<std::size_t>(c)*ld+start,ld,true,work.data()+static_cast<std::size_t>(c-right)*b,scratch.first.data(),scratch.last.data(),pack?scratch.packed.data():nullptr,scratch.offsets.data(),scratch.block_first.data(),scratch.block_last.data());
        }
    }
}
}

void QRFactor::factorize(const GeneralMatrix& a,const QRSymbolic& plan,const QROptions& options){
    ready_=false;minimum_factor_.reset();minimum_plan_.reset();
    a.validate();
    if(a.rows()!=plan.m||a.n!=plan.n||a.ptr!=plan.input_ptr||a.row!=plan.input_row)
        throw std::runtime_error("QR factorization requires the analyzed CSC pattern");
    if(options.block_size<1||options.block_size>256||options.threads<1||!std::isfinite(options.rank_tolerance)||options.rank_tolerance< -1.0 || (options.rank_tolerance<0. && options.rank_tolerance!=-1.0))
        throw std::runtime_error("Invalid QR numerical options");
    if(!std::isfinite(options.local_pivot_quality)||options.local_pivot_quality<0.||options.local_pivot_quality>1.)
        throw std::runtime_error("QR local pivot quality must be in [0,1]");
    symbolic_=&plan;options_=options;
    numeric_rows_.clear();numeric_order_.clear();numeric_inverse_.clear();
    delayed_pivots_=0;absolute_rank_tolerance_=0.;numeric_max_rows_=plan.max_rows;numeric_max_columns_=plan.max_columns;
    if(options.rank_revealing){factorize_rank_revealing(a,plan,options);return;}
    const int nf=static_cast<int>(plan.fronts.size());
    // Reuse capacity without copying uninitialized rows of skipped pivots.
    r_values_.clear();r_values_.resize(plan.r_ptr.back());
    records_.resize(nf);pivot_slot_.assign(a.n,-1);pivot_columns_.clear();output_slots_.clear();
    std::vector<Contribution> contributions(nf);
    WorkspaceCounter memory;
    std::atomic<std::size_t> inherited{0};
    using Clock=std::chrono::steady_clock;
    std::vector<std::array<double,PhaseCount>> profile(options.profile?nf:0);
    profile_seconds_.fill(0.);
    std::atomic<bool> failed{false};std::exception_ptr failure;
    auto process=[&](const int* ids,int count){
        for(int ii=0;ii<count;++ii){
            if(failed.load(std::memory_order_relaxed))return;
            int id=ids?ids[ii]:ii;const auto& fp=plan.fronts[id];const int n=static_cast<int>(fp.columns.size());
            auto& record=records_[id];record.reflectors.clear();
            Clock::time_point stamp;
            if(options.profile)stamp=Clock::now();
            auto phase=[&](Phase p){
                if(options.profile){auto now=Clock::now();profile[id][p]+=std::chrono::duration<double>(now-stamp).count();stamp=now;}
            };
            // The compatible unary path owns the child's backing storage.
            // Other fronts count-sort rows, then assemble disjoint column tiles.
            int m=0,ld=0;std::size_t base=0;
            std::vector<int> end(n);
            memory::UninitializedValues storage;
            if(fp.children.size()==1&&contributions[fp.children[0].id].ld){
                auto& c=contributions[fp.children[0].id];
                memory.remove(c.bytes());
                m=static_cast<int>(c.slots.size());ld=c.ld;base=c.offset;
                record.slots=std::move(c.slots);
                for(int j=0;j<n;++j)end[j]=static_cast<int>(c.ptr[j+1]-c.ptr[j]);
                storage=std::move(c.values);c=Contribution{};
                inherited.fetch_add(1,std::memory_order_relaxed);
                memory.add(storage.size()*sizeof(double));
            }else{
                std::vector<int> counts(n,0),original_map(fp.original_rows.size());
                for(int j:fp.original_first)++counts[j];
                for(const auto& child:fp.children){
                    const auto& c=contributions[child.id];
                    for(int j:c.first)++counts[child.map[j]];
                }
                for(int j=0;j<n;++j){int k=counts[j];counts[j]=m;m+=k;end[j]=m;}
                record.slots.resize(m);
                for(std::size_t i=0;i<fp.original_rows.size();++i){
                    int dest=counts[fp.original_first[i]]++;original_map[i]=dest;record.slots[dest]=fp.original_rows[i];
                }
                struct Run {std::size_t begin,end;};
                struct Scatter {std::vector<int> dest;std::vector<Run> runs;bool contiguous=false;};
                std::vector<Scatter> maps(fp.children.size());
                for(std::size_t k=0;k<fp.children.size();++k){
                    const auto& child=fp.children[k];const auto& c=contributions[child.id];auto& map=maps[k];
                    auto& dest=map.dest;dest.resize(c.slots.size());
                    for(std::size_t i=0;i<c.slots.size();++i){dest[i]=counts[child.map[c.first[i]]]++;record.slots[dest[i]]=c.slots[i];}
                    for(std::size_t i=0;i<dest.size();){
                        std::size_t j=i+1;while(j<dest.size()&&dest[j]==dest[j-1]+1)++j;
                        map.runs.push_back({i,j});i=j;
                    }
                    map.contiguous=map.runs.size()*4<=dest.size();
                }
                ld=m;storage.resize(static_cast<std::size_t>(m)*n);
                memory.add(storage.size()*sizeof(double));
                if(m)qr_ranges(n,static_cast<double>(m)*n,options.threads,8,[&](int lo,int hi){
                    for(int j=lo;j<hi;++j){
                        auto* target=storage.data()+static_cast<std::size_t>(j)*ld;
                        std::fill_n(target,end[j],0.);
                        for(auto p=fp.entry_ptr[j];p<fp.entry_ptr[j+1];++p){
                            const auto& e=fp.entries[p];target[original_map[e.row]]=a.value[e.source];
                        }
                    }
                    for(std::size_t k=0;k<fp.children.size();++k){
                        const auto& child=fp.children[k];const auto& c=contributions[child.id];const auto& map=maps[k];
                        auto it=std::lower_bound(child.map.begin(),child.map.end(),lo);
                        for(;it!=child.map.end()&&*it<hi;++it){
                            const auto j=static_cast<std::size_t>(it-child.map.begin());
                            const auto len=c.ptr[j+1]-c.ptr[j];if(!len)continue;
                            auto* target=storage.data()+static_cast<std::size_t>(*it)*ld;
                            const auto* source=c.values.data()+c.ptr[j];
                            if(map.contiguous){for(auto run:map.runs){
                                if(run.begin>=len)break;
                                std::copy_n(source+run.begin,std::min(run.end,len)-run.begin,target+map.dest[run.begin]);
                            }}else for(std::size_t i=0;i<len;++i)target[map.dest[i]]=source[i];
                        }
                    }
                });
                for(const auto& child:fp.children){auto& c=contributions[child.id];memory.remove(c.bytes());c=Contribution{};}
            }
            auto* f=storage.empty()?nullptr:storage.data()+base;
            const auto f_bytes=storage.size()*sizeof(double);
            phase(Assembly);
            std::vector<ActiveHouseholder> all;std::vector<int> accepted;int row=0;
            all.reserve(std::min(m,n));accepted.reserve(std::min(m,n));PanelScratch scratch;
            factor_range(f,m,ld,n,end,0,fp.pivots,options.block_size,row,all,accepted,options.threads,scratch,options.adaptive_panels);
            phase(PivotPanel);
            int pivots=row;
            // Cache-blocked column-major to row-major export, with disjoint R rows.
            qr_ranges(pivots,static_cast<double>(pivots)*n,options.threads,8,[&](int lo,int hi){
                for(int r=lo;r<hi;++r)pivot_slot_[fp.columns[accepted[r]]]=record.slots[r];
                for(int rb=lo;rb<hi;rb+=8){
                    int re=std::min(hi,rb+8);
                    for(int cb=accepted[rb];cb<n;cb+=32){
                        int ce=std::min(n,cb+32);double tile[8][32];
                        for(int col=cb;col<ce;++col)for(int r=rb;r<re;++r)
                            if(col>=accepted[r])tile[r-rb][col-cb]=f[static_cast<std::size_t>(col)*ld+r];
                        for(int r=rb;r<re;++r){
                            int start=std::max(cb,accepted[r]);
                            if(start<ce)std::copy_n(tile[r-rb]+start-cb,ce-start,r_values_.data()+plan.r_ptr[fp.columns[accepted[r]]]+start-accepted[r]);
                        }
                    }
                }
            });
            phase(Export);
            // Only compress when the remaining row count exceeds the
            // separator width. Otherwise forward the existing staircase.
            // Re-triangularizing a square dense update at every ancestor
            // would introduce supercubic work on long supernode chains.
            auto& c=contributions[id];const int s=n-fp.pivots;
            c.ptr.assign(static_cast<std::size_t>(s)+1,0);
            if(s && m-pivots>s){
                factor_range(f,m,ld,n,end,fp.pivots,n,options.block_size,row,all,accepted,options.threads,scratch,options.adaptive_panels);
                for(int r=pivots;r<row;++r){c.slots.push_back(record.slots[r]);c.first.push_back(accepted[r]-fp.pivots);}
            }else if(s){
                int first=fp.pivots;
                for(int r=pivots;r<m;++r){
                    while(end[first]<=r)++first;
                    c.slots.push_back(record.slots[r]);c.first.push_back(first-fp.pivots);
                }
            }
            phase(Compression);
            std::size_t live=0;
            for(int j=0;j<s;++j){
                while(live<c.first.size()&&c.first[live]<=j)++live;
                c.ptr[j+1]=c.ptr[j]+live;
            }
            const auto logical=static_cast<std::size_t>(s)*c.slots.size();
            const bool transfer=fp.direct_parent&&logical>=4096&&storage.size()/2<=logical;
            if(!transfer)c.values.resize(c.ptr.back());
            qr_ranges(s,static_cast<double>(logical),options.threads,8,[&](int lo,int hi){
                if(!transfer)for(int j=lo;j<hi;++j){
                    const auto len=c.ptr[j+1]-c.ptr[j];if(len)
                        std::copy_n(f+static_cast<std::size_t>(fp.pivots+j)*ld+pivots,len,c.values.data()+c.ptr[j]);
                }
            });
            std::size_t tails=0;
            for(auto h:all)tails+=h.end-h.first-1;
            record.tails.clear();record.tails.resize(tails);record.reflectors.reserve(all.size());std::size_t offset=0;
            for(auto h:all){record.reflectors.push_back({h.first,h.end,offset,h.tau});offset+=h.end-h.first-1;}
            qr_ranges(static_cast<int>(all.size()),static_cast<double>(tails),options.threads,8,[&](int lo,int hi){
                for(int j=lo;j<hi;++j){
                    auto h=all[j];int len=h.end-h.first-1;
                    if(len)std::copy_n(f+static_cast<std::size_t>(h.column)*ld+h.first+1,len,record.tails.data()+record.reflectors[j].offset);
                }
            });
            std::atomic<bool> bad{false};
            qr_ranges(n,static_cast<double>(m)*n,options.threads,8,[&](int lo,int hi){
                for(int j=lo;j<hi;++j)for(int i=0;i<end[j];++i)
                    if(!std::isfinite(f[static_cast<std::size_t>(j)*ld+i]))bad.store(true,std::memory_order_relaxed);
            });
            if(bad.load(std::memory_order_relaxed))throw std::runtime_error("Nonfinite QR update");
            if(transfer){
                c.ld=ld;c.offset=base+static_cast<std::size_t>(fp.pivots)*ld+pivots;
                c.values=std::move(storage);memory.add(c.bytes()-f_bytes);
            }else{
                if(plan.parent[id]>=0)memory.add(c.bytes());else c=Contribution{};
                memory.remove(f_bytes);
            }
            phase(Export);
        }
    };
    engine::traverse<2,2000000>(plan,options.threads,true,process,failed,failure,&threads_used_);
    for(const auto& p:profile)for(int j=0;j<PhaseCount;++j)profile_seconds_[j]+=p[j];
    peak_workspace_bytes_=memory.peak.load();inherited_fronts_=inherited.load();
    std::vector<char> used(plan.m,0);
    double max_pivot=0;minimum_pivot_=std::numeric_limits<double>::infinity();
    for(int j=0;j<a.n;++j)if(pivot_slot_[j]>=0){
        pivot_columns_.push_back(j);output_slots_.push_back(pivot_slot_[j]);used[pivot_slot_[j]]=1;
        double d=std::abs(r_row(j)[0]);minimum_pivot_=std::min(minimum_pivot_,d);max_pivot=std::max(max_pivot,d);
    }
    if(pivot_columns_.empty())minimum_pivot_=0;
    estimated_rank_=0;for(int j:pivot_columns_)if(std::abs(r_row(j)[0])>std::max(0.,options.rank_tolerance)*max_pivot)++estimated_rank_;
    for(int r=0;r<plan.m;++r)if(!used[r])output_slots_.push_back(r);
    ready_=true;
}
// The numerical front owns fully summed columns (original pivots and
// delayed child pivots) and the symbolic separator. Delayed columns and
// their actual residual entries travel to the parent, never disappear.
void QRFactor::factorize_rank_revealing(const GeneralMatrix& a,const QRSymbolic& plan,const QROptions& options) {
    struct Update {
        std::vector<int> columns,slots;
        int delayed=0;
        memory::Values values;
        std::size_t bytes() const {return values.size()*sizeof(double)+(columns.size()+slots.size())*sizeof(int);}
    };
    struct FrontRows {std::vector<NumericRow> pivots,residual;std::size_t delayed=0,m=0,n=0;};
    const int nf=static_cast<int>(plan.fronts.size());
    records_.resize(nf);r_values_.clear();pivot_slot_.clear();pivot_columns_.clear();output_slots_.clear();
    std::vector<Update> updates(nf);
    std::vector<FrontRows> rows(nf);
    std::vector<double> column_norms(a.n,0.);
    auto colnorm=[](const double* x,int n){
        double scale=0.;for(int i=0;i<n;++i)scale=std::max(scale,std::abs(x[i]));
        if(scale==0.)return 0.;
        double ssq=0.;for(int i=0;i<n;++i){double z=x[i]/scale;ssq+=z*z;}
        return scale*std::sqrt(ssq);
    };
    for(int j=0;j<a.n;++j){
        int k=plan.order[j];auto nn=a.ptr[k+1]-a.ptr[k];
        if(nn)column_norms[j]=colnorm(a.value.data()+a.ptr[k],static_cast<int>(nn));
    }
    const double scale=column_norms.empty()?0.:*std::max_element(column_norms.begin(),column_norms.end());
    if(!std::isfinite(scale))throw std::runtime_error("QR column norm overflow");
    const double relative=options.rank_tolerance<0.?
        20.*(static_cast<double>(a.rows())+a.n)*std::numeric_limits<double>::epsilon():options.rank_tolerance;
    absolute_rank_tolerance_=relative*scale;
    if(!std::isfinite(absolute_rank_tolerance_))throw std::runtime_error("QR rank threshold overflow");
    // A weak but non-null local direction is delayed, not discarded. The
    // root accepts it if it exceeds the numerical rank threshold.
    const double local_quality=options.local_pivot_quality;
    WorkspaceCounter memory;
    using Clock=std::chrono::steady_clock;
    std::vector<std::array<double,PhaseCount>> profile(options.profile?nf:0);
    profile_seconds_.fill(0.);
    std::atomic<bool> failed{false};std::exception_ptr failure;
    auto process=[&](const int* ids,int count){
        for(int ii=0;ii<count;++ii){
            if(failed.load(std::memory_order_relaxed))return;
            int id=ids?ids[ii]:ii;const auto& fp=plan.fronts[id];
            auto& record=records_[id];auto& rowdata=rows[id];
            record.reflectors.clear();record.tails.clear();record.slots=fp.original_rows;
            Clock::time_point stamp;
            if(options.profile)stamp=Clock::now();
            auto phase=[&](Phase p){if(options.profile){auto now=Clock::now();profile[id][p]+=std::chrono::duration<double>(now-stamp).count();stamp=now;}};
            std::vector<int> columns(fp.columns.begin(),fp.columns.begin()+fp.pivots);
            for(const auto& child:fp.children){
                const auto& c=updates[child.id];
                columns.insert(columns.end(),c.columns.begin(),c.columns.begin()+c.delayed);
            }
            std::sort(columns.begin(),columns.end());columns.erase(std::unique(columns.begin(),columns.end()),columns.end());
            int candidates=static_cast<int>(columns.size());
            columns.insert(columns.end(),fp.columns.begin()+fp.pivots,fp.columns.end());
            int n=static_cast<int>(columns.size());
            for(const auto& child:fp.children){
                const auto& c=updates[child.id];record.slots.insert(record.slots.end(),c.slots.begin(),c.slots.end());
            }
            const int m=static_cast<int>(record.slots.size());
            rowdata.m=m;rowdata.n=n;
            const int ld=std::max(1,m);
            std::vector<std::pair<int,int>> map;map.reserve(n);
            for(int j=0;j<n;++j)map.emplace_back(columns[j],j);
            std::sort(map.begin(),map.end());
            auto index=[&](int column){auto it=std::lower_bound(map.begin(),map.end(),std::pair<int,int>{column,-1});
                if(it==map.end()||it->first!=column)throw std::logic_error("Delayed QR column missing from parent");
                return it->second;};
            memory::Values storage(static_cast<std::size_t>(ld)*n,0.);
            const auto bytes=storage.size()*sizeof(double);memory.add(bytes);
            auto* f=storage.data();
            for(const auto& e:fp.entries)f[static_cast<std::size_t>(index(fp.columns[e.column]))*ld+e.row]=a.value[e.source];
            int offset=static_cast<int>(fp.original_rows.size());
            for(const auto& child:fp.children){
                auto& c=updates[child.id];int h=static_cast<int>(c.slots.size());
                for(int j=0;j<static_cast<int>(c.columns.size());++j)
                    if(h)std::copy_n(c.values.data()+static_cast<std::size_t>(j)*h,h,f+static_cast<std::size_t>(index(c.columns[j]))*ld+offset);
                offset+=h;memory.remove(c.bytes());c=Update{};
            }
            phase(Assembly);
            std::vector<ActiveHouseholder> all;
            std::vector<double> norms(candidates),reference(candidates);
            for(int j=0;j<candidates;++j)norms[j]=reference[j]=colnorm(f+static_cast<std::size_t>(j)*ld,m);
            const bool root=plan.parent[id]<0;
            int pivot=0;
            // QR with column pivoting among fully summed columns, using
            // LAPACK-style stable partial-norm downdates. Never pivot on
            // a separator until it is fully summed.
            for(;pivot<candidates&&pivot<m;++pivot){
                int best=-1;double largest=0.;
                for(int j=pivot;j<candidates;++j){
                    const double required=root?absolute_rank_tolerance_:std::max(absolute_rank_tolerance_,local_quality*column_norms[columns[j]]);
                    if(norms[j]>required&&norms[j]>largest){largest=norms[j];best=j;}
                }
                if(best<0)break;
                // Confirm the selected residual norm before accepting the
                // pivot; partial norms can be stale at a roundoff boundary.
                norms[best]=reference[best]=colnorm(f+static_cast<std::size_t>(best)*ld+pivot,m-pivot);
                const double required=root?absolute_rank_tolerance_:std::max(absolute_rank_tolerance_,local_quality*column_norms[columns[best]]);
                if(norms[best]<=required){--pivot;continue;}
                if(best!=pivot){
                    std::swap_ranges(f+static_cast<std::size_t>(pivot)*ld,f+static_cast<std::size_t>(pivot+1)*ld,f+static_cast<std::size_t>(best)*ld);
                    std::swap(columns[pivot],columns[best]);std::swap(norms[pivot],norms[best]);std::swap(reference[pivot],reference[best]);
                }
                auto* v=f+static_cast<std::size_t>(pivot)*ld+pivot;
                auto hh=kernel::larfg(m-pivot,v);
                if(!hh.nonzero)throw std::logic_error("QR norm downdate selected zero pivot");
                if(hh.tau!=0.){
                    all.push_back({pivot,pivot,m,hh.tau});
                    if(n>pivot+1)qr_ranges(n-pivot-1,static_cast<double>(m-pivot)*(n-pivot-1),options.threads,16,[&](int lo,int hi){
                        kernel::larf_columns(m-pivot,v,hh.tau,f+static_cast<std::size_t>(pivot+1+lo)*ld+pivot,ld,hi-lo);
                    });
                }
                for(int j=pivot+1;j<candidates;++j){
                    if(norms[j]==0.)continue;
                    const double x=std::abs(f[static_cast<std::size_t>(j)*ld+pivot])/norms[j];
                    const double t=std::max(0.,(1.+x)*(1.-x));
                    const double ratio=reference[j]>0.?norms[j]/reference[j]:0.;
                    if(t*ratio*ratio<=std::sqrt(std::numeric_limits<double>::epsilon()))
                        norms[j]=reference[j]=colnorm(f+static_cast<std::size_t>(j)*ld+pivot+1,m-pivot-1);
                    else norms[j]*=std::sqrt(t);
                }
            }
            phase(PivotPanel);
            auto export_row=[&](int col,int row,std::vector<NumericRow>& out){
                NumericRow r;r.pivot=columns[col];r.slot=record.slots[row];
                r.columns.reserve(n-col);r.values.reserve(n-col);
                for(int j=col;j<n;++j){double value=f[static_cast<std::size_t>(j)*ld+row];
                    if(j==col||value!=0.){r.columns.push_back(columns[j]);r.values.push_back(value);}}
                if(r.columns.size()*2<static_cast<std::size_t>(n-col)){r.columns.shrink_to_fit();r.values.shrink_to_fit();}
                out.push_back(std::move(r));
            };
            for(int r=0;r<pivot;++r)export_row(r,r,rowdata.pivots);
            // An identically zero fully summed trailing column is already
            // represented in the exported rows. No residual remains to
            // send upward. Do not propagate such free columns through a
            // long supernode chain (no tolerance is used here).
            int keep=pivot;
            for(int j=pivot;j<candidates;++j){
                const auto* src=f+static_cast<std::size_t>(j)*ld;
                if(colnorm(src+pivot,m-pivot)==0.)continue;
                if(keep!=j){std::copy_n(src,ld,f+static_cast<std::size_t>(keep)*ld);columns[keep]=columns[j];}
                ++keep;
            }
            const int new_candidates=keep;
            for(int j=candidates;j<n;++j){
                if(keep!=j){std::copy_n(f+static_cast<std::size_t>(j)*ld,ld,f+static_cast<std::size_t>(keep)*ld);columns[keep]=columns[j];}
                ++keep;
            }
            candidates=new_candidates;n=keep;columns.resize(n);
            phase(Export);
            // Compress the trailing update using the existing blocked QR
            // kernel. At a root retain *all* computed nonzero residual
            // directions in R, even those not used by the numerical solve.
            auto& c=updates[id];
            int active=pivot;
            std::vector<int> accepted;
            const int remaining=n-pivot;
            const bool compress=remaining>0&&(root||m-pivot>remaining);
            if(compress){
                std::vector<int> end(n,m);PanelScratch scratch;
                factor_range(f,m,ld,n,end,pivot,n,options.block_size,active,all,accepted,options.threads,scratch,options.adaptive_panels);
            }
            if(root){
                for(int r=pivot;r<active;++r)export_row(accepted[r-pivot],r,rowdata.residual);
            }else if(remaining>0){
                c.columns.assign(columns.begin()+pivot,columns.end());c.delayed=candidates-pivot;
                rowdata.delayed=static_cast<std::size_t>(c.delayed);
                const int h=compress?active-pivot:m-pivot;
                c.slots.assign(record.slots.begin()+pivot,record.slots.begin()+pivot+h);
                c.values.resize(static_cast<std::size_t>(h)*remaining);
                int live=0;
                for(int j=pivot;j<n&&h>0;++j){
                    auto* dest=c.values.data()+static_cast<std::size_t>(j-pivot)*h;
                    if(compress){while(live<h&&accepted[live]<=j)++live;}
                    else live=h;
                    if(live)std::copy_n(f+static_cast<std::size_t>(j)*ld+pivot,live,dest);
                    if(h>live)std::fill(dest+live,dest+h,0.);
                }
                memory.add(c.bytes());
            }
            phase(Compression);
            std::size_t tails=0;
            for(auto h:all)tails+=h.end-h.first-1;
            record.tails.resize(tails);record.reflectors.reserve(all.size());std::size_t tail_offset=0;
            for(auto h:all){
                int len=h.end-h.first-1;
                record.reflectors.push_back({h.first,h.end,tail_offset,h.tau});
                if(len)std::copy_n(f+static_cast<std::size_t>(h.column)*ld+h.first+1,len,record.tails.data()+tail_offset);
                tail_offset+=len;
            }
            for(double value:storage)if(!std::isfinite(value))throw std::runtime_error("Nonfinite rank-revealing QR update");
            memory.remove(bytes);
            phase(Export);
        }
    };
    engine::traverse<2,2000000>(plan,options.threads,true,process,failed,failure,&threads_used_);
    for(const auto& p:profile)for(int j=0;j<PhaseCount;++j)profile_seconds_[j]+=p[j];
    peak_workspace_bytes_=memory.peak.load();inherited_fronts_=0;
    std::vector<char> used_rows(plan.m,0),used_columns(plan.n,0);
    std::vector<int> symbolic_order;
    minimum_pivot_=std::numeric_limits<double>::infinity();
    auto append=[&](NumericRow& r,bool accepted){
        if(used_rows[r.slot]||used_columns[r.pivot])throw std::logic_error("Duplicate numerical QR pivot");
        used_rows[r.slot]=1;used_columns[r.pivot]=1;
        output_slots_.push_back(r.slot);symbolic_order.push_back(r.pivot);
        if(accepted){pivot_columns_.push_back(r.pivot);minimum_pivot_=std::min(minimum_pivot_,std::abs(r.values[0]));}
        numeric_rows_.push_back(std::move(r));
    };
    numeric_max_rows_=numeric_max_columns_=0;
    for(int id:plan.postorder){numeric_max_rows_=std::max(numeric_max_rows_,rows[id].m);numeric_max_columns_=std::max(numeric_max_columns_,rows[id].n);delayed_pivots_+=rows[id].delayed;for(auto& r:rows[id].pivots)append(r,true);}
    for(int id:plan.postorder)for(auto& r:rows[id].residual)append(r,false);
    for(int j=0;j<plan.n;++j)if(!used_columns[j])symbolic_order.push_back(j);
    for(int i=0;i<plan.m;++i)if(!used_rows[i])output_slots_.push_back(i);
    numeric_order_.resize(plan.n);numeric_inverse_.resize(plan.n);
    for(int j=0;j<plan.n;++j){numeric_order_[j]=plan.order[symbolic_order[j]];numeric_inverse_[symbolic_order[j]]=j;}
    if(pivot_columns_.empty())minimum_pivot_=0.;
    estimated_rank_=rank();ready_=true;
}

void QRFactor::require_ready()const{if(!ready_)throw std::runtime_error("QR factor not ready");}
const double* QRFactor::r_row(int col)const{return r_values_.data()+symbolic_->r_ptr[col];}
std::size_t QRFactor::reflector_entries()const{std::size_t count=0;for(const auto& r:records_)count+=r.tails.size()+r.reflectors.size();return count;}
const std::vector<int>& QRFactor::column_order() const {
    require_ready();return options_.rank_revealing?numeric_order_:symbolic_->order;
}
std::size_t QRFactor::r_entries()const{if(!ready_)return 0;
    if(options_.rank_revealing){std::size_t count=0;for(const auto& r:numeric_rows_)count+=r.values.size();return count;}std::size_t count=0;for(int j:pivot_columns_)count+=symbolic_->r_ptr[j+1]-symbolic_->r_ptr[j];return count;}

void QRFactor::apply_front(const Record& record,double* w,int nrhs,bool transpose) const {
    int m=static_cast<int>(record.slots.size());if(record.reflectors.empty())return;
    memory::UninitializedValues local(static_cast<std::size_t>(m)*nrhs);
    for(int c=0;c<nrhs;++c)for(int r=0;r<m;++r)local[static_cast<std::size_t>(c)*m+r]=w[static_cast<std::size_t>(c)*symbolic_->m+record.slots[r]];
    const int count=static_cast<int>(record.reflectors.size());
    auto one=[&](int i){
        const auto& h=record.reflectors[i];int tail=h.end-h.first-1;
        for(int c=0;c<nrhs;++c){
            auto* x=local.data()+static_cast<std::size_t>(c)*m+h.first;const auto* v=record.tails.data()+h.offset;
            double a=-h.tau*(x[0]+kernel::qr_dot(tail,v,x+1));x[0]+=a;kernel::qr_axpy(tail,a,v,x+1);
        }
    };
    if(nrhs<4){
        if(transpose)for(int i=0;i<count;++i)one(i);
        else for(int i=count;i-->0;)one(i);
    }else{
        const int width=options_.block_size;
        auto block=[&](int begin,int end){
            int b=end-begin,first=record.reflectors[begin].first,last=first;
            for(int j=begin;j<end;++j)last=std::max(last,record.reflectors[j].end);
            int height=last-first;
            memory::Values v(static_cast<std::size_t>(height)*b,0.),tau(b),t(static_cast<std::size_t>(b)*b),work(static_cast<std::size_t>(b)*nrhs);
            for(int j=0;j<b;++j){const auto& h=record.reflectors[begin+j];
                auto* dest=v.data()+static_cast<std::size_t>(j)*height+h.first-first;dest[0]=1.;
                std::copy_n(record.tails.data()+h.offset,h.end-h.first-1,dest+1);tau[j]=h.tau;
            }
            kernel::larft(height,b,v.data(),tau.data(),t.data());
            kernel::larfb(height,b,nrhs,v.data(),t.data(),local.data()+first,m,transpose,work.data());
        };
        if(transpose)for(int i=0;i<count;i+=width)block(i,std::min(count,i+width));
        else for(int end=count;end>0;){int begin=std::max(0,end-width);block(begin,end);end=begin;}
    }
    for(int c=0;c<nrhs;++c)for(int r=0;r<m;++r)w[static_cast<std::size_t>(c)*symbolic_->m+record.slots[r]]=local[static_cast<std::size_t>(c)*m+r];
}
std::vector<double> QRFactor::apply(const std::vector<double>& x,int nrhs,bool transpose)const{
    require_ready();const int m=symbolic_->m;
    if(nrhs<1||x.size()!=static_cast<std::size_t>(m)*nrhs)throw std::runtime_error("Q dimension mismatch");
    std::vector<double> w=transpose?x:std::vector<double>(x.size()),out;
    if(transpose){
        out.resize(x.size());std::atomic<bool> failed{false};std::exception_ptr failure;
        auto process=[&](const int* ids,int count){for(int i=0;i<count;++i)apply_front(records_[ids?ids[i]:i],w.data(),nrhs,true);};
        engine::traverse<16,20000000>(*symbolic_,options_.threads,true,process,failed,failure);
        for(int c=0;c<nrhs;++c)for(int r=0;r<m;++r)out[static_cast<std::size_t>(c)*m+r]=w[static_cast<std::size_t>(c)*m+output_slots_[r]];
    }else{
        for(int c=0;c<nrhs;++c)for(int r=0;r<m;++r)w[static_cast<std::size_t>(c)*m+output_slots_[r]]=x[static_cast<std::size_t>(c)*m+r];
        // Reverse traversal: parent transforms precede independent children.
        std::atomic<bool> failed{false};std::exception_ptr failure;
        auto process=[&](const int* ids,int count){for(int i=count;i-->0;)apply_front(records_[ids?ids[i]:i],w.data(),nrhs,false);};
        engine::traverse<16,20000000>(*symbolic_,options_.threads,true,process,failed,failure,nullptr,true);
        out.swap(w);
    }
    return out;
}
std::vector<double> QRFactor::apply_QT(const std::vector<double>& x,int nrhs)const{return apply(x,nrhs,true);}
std::vector<double> QRFactor::apply_Q(const std::vector<double>& x,int nrhs)const{return apply(x,nrhs,false);}

GeneralMatrix QRFactor::R()const{
    require_ready();GeneralMatrix out;out.m=symbolic_->m;out.n=symbolic_->n;
    out.ptr.assign(static_cast<std::size_t>(out.n)+1,0);
    if(options_.rank_revealing){
        for(const auto& r:numeric_rows_)for(std::size_t k=0;k<r.columns.size();++k)
            if(r.values[k]!=0.)++out.ptr[numeric_inverse_[r.columns[k]]+1];
        for(int j=0;j<out.n;++j)out.ptr[j+1]+=out.ptr[j];
        out.row.resize(out.ptr.back());out.value.resize(out.ptr.back());auto next=out.ptr;
        for(int i=0;i<static_cast<int>(numeric_rows_.size());++i){const auto& r=numeric_rows_[i];
            for(std::size_t k=0;k<r.columns.size();++k)if(r.values[k]!=0.){
                int j=numeric_inverse_[r.columns[k]];auto p=next[j]++;out.row[p]=i;out.value[p]=r.values[k];}}
        return out;
    }
    for(int j:pivot_columns_){const auto& f=symbolic_->fronts[symbolic_->owner[j]];int local=j-f.first;
        for(int k=local;k<static_cast<int>(f.columns.size());++k)if(r_row(j)[k-local]!=0)++out.ptr[f.columns[k]+1];}
    std::partial_sum(out.ptr.begin(),out.ptr.end(),out.ptr.begin());out.row.resize(out.ptr.back());out.value.resize(out.ptr.back());auto next=out.ptr;
    for(int r=0;r<rank();++r){int j=pivot_columns_[r];const auto& f=symbolic_->fronts[symbolic_->owner[j]];int local=j-f.first;
        for(int k=local;k<static_cast<int>(f.columns.size());++k){double v=r_row(j)[k-local];if(v!=0){auto p=next[f.columns[k]]++;out.row[p]=r;out.value[p]=v;}}}
    return out;
}
std::vector<double> QRFactor::solve(const std::vector<double>& b)const{
    auto c=apply_QT(b);std::vector<double> y(symbolic_->n,0.),x(symbolic_->n);
    if(options_.rank_revealing){
        for(int i=rank();i-->0;){const auto& r=numeric_rows_[i];double v=c[i];
            for(std::size_t k=1;k<r.columns.size();++k)v-=r.values[k]*y[r.columns[k]];
            y[r.pivot]=v/r.values[0];if(!std::isfinite(y[r.pivot]))throw std::runtime_error("Nonfinite QR solution");}
        for(int j=0;j<symbolic_->n;++j)x[symbolic_->order[j]]=y[j];
        return x;
    }
    for(int r=rank();r-->0;){int j=pivot_columns_[r];const auto& f=symbolic_->fronts[symbolic_->owner[j]];int local=j-f.first;
        double v=c[r];const auto* values=r_row(j);for(int k=local+1;k<static_cast<int>(f.columns.size());++k)v-=values[k-local]*y[f.columns[k]];
        y[j]=v/values[0];if(!std::isfinite(y[j]))throw std::runtime_error("Nonfinite QR solution");}
    for(int j=0;j<symbolic_->n;++j)x[symbolic_->order[j]]=y[j];
    return x;
}
void QRFactor::prepare_minimum_norm(){
    require_ready();if(rank()==symbolic_->n||rank()==0){minimum_factor_.reset();minimum_plan_.reset();return;}
    // B = R_active^T, of shape n by rank and full column rank in the
    // computed factor. Its triangular transpose solves the constraint.
    GeneralMatrix b;b.m=symbolic_->n;b.n=rank();b.ptr.push_back(0);
    if(options_.rank_revealing){
        for(int i=0;i<rank();++i){const auto& r=numeric_rows_[i];std::vector<std::pair<int,double>> entries;
            for(std::size_t k=0;k<r.columns.size();++k)if(r.values[k]!=0.)entries.emplace_back(r.columns[k],r.values[k]);
            std::sort(entries.begin(),entries.end());for(auto [j,v]:entries){b.row.push_back(j);b.value.push_back(v);}
            b.ptr.push_back(b.row.size());}
    }else for(int j:pivot_columns_){const auto& f=symbolic_->fronts[symbolic_->owner[j]];int local=j-f.first;
        for(int k=local;k<static_cast<int>(f.columns.size());++k){double v=r_row(j)[k-local];if(v!=0){b.row.push_back(f.columns[k]);b.value.push_back(v);}}
        b.ptr.push_back(b.row.size());
    }
    QROptions opt=options_;opt.ordering=QROrdering::Natural;opt.rank_tolerance=0;
    minimum_factor_.reset();minimum_plan_=std::make_unique<QRSymbolic>(QRSymbolic::analyze(b,opt));
    auto factor=std::make_unique<QRFactor>();factor->factorize(b,*minimum_plan_,opt);
    if(factor->rank()!=rank())throw std::runtime_error("Minimum-norm QR lost computed rank");
    minimum_factor_=std::move(factor);
}
std::vector<double> QRFactor::solve_transposed_full_column_rank(const std::vector<double>& c)const{
    require_ready();if(rank()!=symbolic_->n||c.size()!=static_cast<std::size_t>(rank()))throw std::runtime_error("Full-column-rank transpose solve required");
    std::vector<double> y(symbolic_->m,0.);
    if(options_.rank_revealing){
        for(int j=0;j<rank();++j)y[j]=c[numeric_order_[j]];
        for(int j=0;j<rank();++j){const auto& r=numeric_rows_[j];y[j]/=r.values[0];
            if(!std::isfinite(y[j]))throw std::runtime_error("Nonfinite transpose QR solution");
            for(std::size_t k=1;k<r.columns.size();++k)y[numeric_inverse_[r.columns[k]]]-=r.values[k]*y[j];}
        return apply_Q(y);
    }
    for(int j=0;j<rank();++j)y[j]=c[symbolic_->order[j]];
    for(int j=0;j<rank();++j){const auto& f=symbolic_->fronts[symbolic_->owner[j]];int local=j-f.first;
        const auto* values=r_row(j);y[j]/=values[0];if(!std::isfinite(y[j]))throw std::runtime_error("Nonfinite transpose QR solution");
        for(int k=local+1;k<static_cast<int>(f.columns.size());++k)y[f.columns[k]]-=values[k-local]*y[j];
    }
    return apply_Q(y);
}
std::vector<double> QRFactor::solve_minimum_norm(const std::vector<double>& b)const{
    require_ready();if(b.size()!=static_cast<std::size_t>(symbolic_->m))throw std::runtime_error("QR RHS dimension mismatch");
    if(rank()==symbolic_->n)return solve(b);
    if(rank()==0)return std::vector<double>(symbolic_->n,0.);
    if(!minimum_factor_)throw std::runtime_error("Call prepare_minimum_norm before the minimum-norm solve");
    auto c=apply_QT(b);c.resize(rank());auto y=minimum_factor_->solve_transposed_full_column_rank(c);
    std::vector<double> x(symbolic_->n);for(int j=0;j<symbolic_->n;++j)x[symbolic_->order[j]]=y[j];
    return x;
}
} // namespace mf
