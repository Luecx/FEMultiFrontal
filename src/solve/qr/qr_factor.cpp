#include "femf/qr_factor.h"
#include "femf/profile.h"
#include "kernel/lapack/householder.h"
#include "solve/engine/multifrontal_engine.h"
#include "support/openmp.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace mf {
namespace {
struct Contribution {
    std::vector<int> slots,first;
    std::vector<std::size_t> ptr;
    memory::UninitializedValues values; // ragged column upper trapezoid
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
    memory::UninitializedValues v,t,tau,work;
    void resize(memory::UninitializedValues& x,std::size_t n){x.clear();x.resize(n);}
};

// Factor a panel with Householder updates restricted to its staircase, then
// use compact WY on the remaining columns. Accepted rows occupy a contiguous
// prefix even if a pivot column is identically zero.
void factor_range(memory::UninitializedValues& f,int m,int n,const std::vector<int>& end,int begin,int finish,int width,
        int& row,std::vector<ActiveHouseholder>& all,std::vector<int>& accepted,int threads,PanelScratch& scratch) {
    if(m==0)return;
    for(int left=begin;left<finish;left+=width){
        int right=std::min(finish,left+width),start=row;
        const auto first_h=all.size();
        for(int j=left;j<right;++j){
            int h=end[j]-row;
            if(h<=0)continue;
            double* col=f.data()+static_cast<std::size_t>(j)*m+row;
            auto hh=kernel::larfg(h,col);
            if(!hh.nonzero)continue;
            accepted.push_back(j);
            if(hh.tau!=0){
                all.push_back({j,row,end[j],hh.tau});
                if(j+1<right)kernel::larf_columns(h,col,hh.tau,f.data()+static_cast<std::size_t>(j+1)*m+row,m,right-j-1);
            }
            ++row;
        }
        int b=static_cast<int>(all.size()-first_h);
        if(!b||right==n)continue;
        if(b==1){
            auto h=all.back();auto* v=f.data()+static_cast<std::size_t>(h.column)*m+h.first;
            kernel::larf_columns(h.end-h.first,v,h.tau,f.data()+static_cast<std::size_t>(right)*m+h.first,m,n-right);
            continue;
        }
        int stop=all.back().end, height=stop-start;
        auto& v=scratch.v;auto& t=scratch.t;auto& tau=scratch.tau;
        scratch.resize(v,static_cast<std::size_t>(height)*b);
        scratch.resize(t,static_cast<std::size_t>(b)*b);scratch.resize(tau,b);
        for(int j=0;j<b;++j){
            auto h=all[first_h+j];auto* base=v.data()+static_cast<std::size_t>(j)*height;
            auto* dest=base+h.first-start;
            const auto* src=f.data()+static_cast<std::size_t>(h.column)*m+h.first;
            std::fill(base,dest,0.);dest[0]=1.;
            std::copy(src+1,src+h.end-h.first,dest+1);
            std::fill(base+h.end-start,base+height,0.);tau[j]=h.tau;
        }
        kernel::larft(height,b,v.data(),tau.data(),t.data());
        // A single existing OpenMP team handles tree tasks and disjoint
        // trailing-column tiles. Work is allocated before spawning tasks.
        // Aim for several tiles per worker, with a work-based lower bound
        // to amortize task cost even for narrow/tall rectangular fronts.
        int tile=64;
        auto& work=scratch.work;scratch.resize(work,static_cast<std::size_t>(n-right)*b);
        const double per_col=static_cast<double>(height)*b;
        int target=std::max(4,static_cast<int>(std::ceil(static_cast<double>(n-right)/(2.0*threads))));
        const int minimum=std::clamp(static_cast<int>(std::ceil(80000./per_col)),4,128);
        if(threads>1)tile=std::clamp(((std::max(target,minimum)+3)/4)*4,4,128);
        if(threads>1 && per_col*(n-right)>300000. && n-right>tile){
#pragma omp taskgroup
            {
                for(int c=right;c<n;c+=tile){
                    int count=std::min(tile,n-c);
#pragma omp task firstprivate(c,count) shared(f,v,t,work)
                    kernel::larfb(height,b,count,v.data(),t.data(),f.data()+static_cast<std::size_t>(c)*m+start,m,true,work.data()+static_cast<std::size_t>(c-right)*b);
                }
            }
        }else
        {
            for(int c=right;c<n;c+=tile)kernel::larfb(height,b,std::min(tile,n-c),v.data(),t.data(),
                f.data()+static_cast<std::size_t>(c)*m+start,m,true,work.data()+static_cast<std::size_t>(c-right)*b);
        }
    }
}
}

void QRFactor::factorize(const GeneralMatrix& a,const QRSymbolic& plan,const QROptions& options){
    ready_=false;minimum_factor_.reset();minimum_plan_.reset();
    a.validate();
    if(a.rows()!=plan.m||a.n!=plan.n||a.ptr!=plan.input_ptr||a.row!=plan.input_row)
        throw std::runtime_error("QR factorization requires the analyzed CSC pattern");
    if(options.block_size<1||options.block_size>256||options.threads<1||!std::isfinite(options.rank_tolerance)||options.rank_tolerance<0)
        throw std::runtime_error("Invalid QR numerical options");
    symbolic_=&plan;options_=options;
    const int nf=static_cast<int>(plan.fronts.size());
    // Reuse capacity without copying uninitialized rows of skipped pivots.
    r_values_.clear();r_values_.resize(plan.r_ptr.back());
    records_.resize(nf);pivot_slot_.assign(a.n,-1);pivot_columns_.clear();output_slots_.clear();
    std::vector<Contribution> contributions(nf);
    WorkspaceCounter memory;
    if(options.profile)options.profile->prepare(options.threads);
    std::atomic<bool> failed{false};std::exception_ptr failure;
    auto process=[&](const int* ids,int count){
        for(int ii=0;ii<count;++ii){
            if(failed.load(std::memory_order_relaxed))return;
            int id=ids?ids[ii]:ii;const auto& fp=plan.fronts[id];const int n=static_cast<int>(fp.columns.size());
            auto& record=records_[id];record.reflectors.clear();
            Stopwatch watch(options.profile);
            // Counting-sort row slots by leftmost possible nonzero. Each
            // child compressed row retains its structural leading column.
            std::vector<int> counts(n,0),end(n),original_map(fp.original_rows.size());
            for(int j:fp.original_first)++counts[j];
            for(const auto& child:fp.children){
                const auto& c=contributions[child.id];
                for(int j:c.first)++counts[child.map[j]];
            }
            int m=0;for(int j=0;j<n;++j){int k=counts[j];counts[j]=m;m+=k;end[j]=m;}
            record.slots.resize(m);
            for(std::size_t i=0;i<fp.original_rows.size();++i){
                int dest=counts[fp.original_first[i]]++;original_map[i]=dest;record.slots[dest]=fp.original_rows[i];
            }
            watch.lap(Phase::FrontRows);
            // Only the structural staircase can ever be read or written.
            // Avoid zeroing inactive dense storage below that staircase.
            memory::UninitializedValues f(static_cast<std::size_t>(m)*n);
            const auto f_bytes=f.size()*sizeof(double);memory.add(f_bytes);
            if(m)for(int j=0;j<n;++j)std::fill_n(f.data()+static_cast<std::size_t>(j)*m,end[j],0.);
            watch.lap(Phase::FrontZero);
            for(const auto& e:fp.entries)f[static_cast<std::size_t>(e.column)*m+original_map[e.row]]=a.value[e.source];
            watch.lap(Phase::OriginalEntries);
            for(const auto& child:fp.children){
                auto& c=contributions[child.id];std::vector<int> dest(c.slots.size());
                for(std::size_t i=0;i<c.slots.size();++i){dest[i]=counts[child.map[c.first[i]]]++;record.slots[dest[i]]=c.slots[i];}
                // Row destinations are monotonic. Contiguous runs can be
                // copied directly; fall back to scatter on highly interleaved rows.
                struct Run {std::size_t begin,end;};
                std::vector<Run> runs;
                for(std::size_t i=0;i<dest.size();){
                    std::size_t k=i+1;while(k<dest.size()&&dest[k]==dest[k-1]+1)++k;
                    runs.push_back({i,k});i=k;
                }
                const bool contiguous=runs.size()*4<=dest.size();
                for(std::size_t j=0;j<child.map.size();++j){
                    auto* target=m?f.data()+static_cast<std::size_t>(child.map[j])*m:nullptr;
                    const auto len=c.ptr[j+1]-c.ptr[j];if(!len)continue;
                    const auto* source=c.values.data()+c.ptr[j];
                    if(contiguous){
                        for(auto run:runs){
                            if(run.begin>=len)break;
                            std::copy_n(source+run.begin,std::min(run.end,len)-run.begin,target+dest[run.begin]);
                        }
                    }else for(std::size_t i=0;i<len;++i)target[dest[i]]=source[i];
                }
                memory.remove(c.bytes());c=Contribution{};
            }
            watch.lap(Phase::ExtendAdd);
            std::vector<ActiveHouseholder> all;std::vector<int> accepted;int row=0;
            all.reserve(std::min(m,n));accepted.reserve(std::min(m,n));PanelScratch scratch;
            factor_range(f,m,n,end,0,fp.pivots,options.block_size,row,all,accepted,options.threads,scratch);
            watch.lap(Phase::Panel);
            int pivots=row;
            for(int r=0;r<pivots;++r){
                int j=accepted[r],col=fp.columns[j];pivot_slot_[col]=record.slots[r];
                auto* target=r_values_.data()+plan.r_ptr[col];
                for(int c=j;c<n;++c)target[c-j]=f[static_cast<std::size_t>(c)*m+r];
            }
            watch.lap(Phase::Export);
            // Only compress when the remaining row count exceeds the
            // separator width. Otherwise forward the existing staircase.
            // Re-triangularizing a square dense update at every ancestor
            // would introduce supercubic work on long supernode chains.
            auto& c=contributions[id];const int s=n-fp.pivots;
            c.ptr.assign(static_cast<std::size_t>(s)+1,0);
            if(s && m-pivots>s){
                factor_range(f,m,n,end,fp.pivots,n,options.block_size,row,all,accepted,options.threads,scratch);
                for(int r=pivots;r<row;++r){c.slots.push_back(record.slots[r]);c.first.push_back(accepted[r]-fp.pivots);}
            }else if(s){
                int first=fp.pivots;
                for(int r=pivots;r<m;++r){
                    while(end[first]<=r)++first;
                    c.slots.push_back(record.slots[r]);c.first.push_back(first-fp.pivots);
                }
            }
            watch.lap(Phase::Compression);
            std::size_t live=0;
            for(int j=0;j<s;++j){
                while(live<c.first.size()&&c.first[live]<=j)++live;
                c.ptr[j+1]=c.ptr[j]+live;
            }
            c.values.resize(c.ptr.back());
            for(int j=0;j<s;++j){
                const auto len=c.ptr[j+1]-c.ptr[j];if(len)
                    std::copy_n(f.data()+static_cast<std::size_t>(fp.pivots+j)*m+pivots,len,c.values.data()+c.ptr[j]);
            }
            if(plan.parent[id]>=0)memory.add(c.bytes());else c=Contribution{};
            watch.lap(Phase::Contribution);
            std::size_t tails=0;
            for(auto h:all)tails+=h.end-h.first-1;
            record.tails.resize(tails);record.reflectors.reserve(all.size());std::size_t offset=0;
            for(auto h:all){
                record.reflectors.push_back({h.first,h.end,offset,h.tau});
                const auto* src=f.data()+static_cast<std::size_t>(h.column)*m+h.first+1;
                std::copy(src,src+(h.end-h.first-1),record.tails.data()+offset);offset+=h.end-h.first-1;
            }
            for(int j=0;j<n;++j)for(int i=0;i<end[j];++i)
                if(!std::isfinite(f[static_cast<std::size_t>(j)*m+i]))throw std::runtime_error("Nonfinite QR update");
            memory.remove(f_bytes);watch.lap(Phase::Export);
        }
    };
    engine::traverse<2,2000000>(plan,options.threads,true,process,failed,failure,&threads_used_);
    peak_workspace_bytes_=memory.peak.load();
    std::vector<char> used(plan.m,0);
    double max_pivot=0;minimum_pivot_=std::numeric_limits<double>::infinity();
    for(int j=0;j<a.n;++j)if(pivot_slot_[j]>=0){
        pivot_columns_.push_back(j);output_slots_.push_back(pivot_slot_[j]);used[pivot_slot_[j]]=1;
        double d=std::abs(r_row(j)[0]);minimum_pivot_=std::min(minimum_pivot_,d);max_pivot=std::max(max_pivot,d);
    }
    if(pivot_columns_.empty())minimum_pivot_=0;
    estimated_rank_=0;for(int j:pivot_columns_)if(std::abs(r_row(j)[0])>options.rank_tolerance*max_pivot)++estimated_rank_;
    for(int r=0;r<plan.m;++r)if(!used[r])output_slots_.push_back(r);
    ready_=true;
}
void QRFactor::require_ready()const{if(!ready_)throw std::runtime_error("QR factor not ready");}
const double* QRFactor::r_row(int col)const{return r_values_.data()+symbolic_->r_ptr[col];}
std::size_t QRFactor::reflector_entries()const{std::size_t count=0;for(const auto& r:records_)count+=r.tails.size()+r.reflectors.size();return count;}
std::size_t QRFactor::r_entries()const{if(!ready_)return 0;std::size_t count=0;for(int j:pivot_columns_)count+=symbolic_->r_ptr[j+1]-symbolic_->r_ptr[j];return count;}

void QRFactor::apply_front(const Record& record,double* w,int nrhs,bool transpose,memory::UninitializedValues& local) const {
    int m=static_cast<int>(record.slots.size());if(record.reflectors.empty())return;
    local.resize(static_cast<std::size_t>(m)*nrhs);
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
        auto process=[&](const int* ids,int count){memory::UninitializedValues local;for(int i=0;i<count;++i)apply_front(records_[ids?ids[i]:i],w.data(),nrhs,true,local);};
        engine::traverse<16,20000000>(*symbolic_,options_.threads,true,process,failed,failure);
        for(int c=0;c<nrhs;++c)for(int r=0;r<m;++r)out[static_cast<std::size_t>(c)*m+r]=w[static_cast<std::size_t>(c)*m+output_slots_[r]];
    }else{
        for(int c=0;c<nrhs;++c)for(int r=0;r<m;++r)w[static_cast<std::size_t>(c)*m+output_slots_[r]]=x[static_cast<std::size_t>(c)*m+r];
        // Reverse traversal: parent transforms precede independent children.
        std::atomic<bool> failed{false};std::exception_ptr failure;
        auto process=[&](const int* ids,int count){memory::UninitializedValues local;for(int i=count;i-->0;)apply_front(records_[ids?ids[i]:i],w.data(),nrhs,false,local);};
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
    for(int j:pivot_columns_){const auto& f=symbolic_->fronts[symbolic_->owner[j]];int local=j-f.first;
        for(int k=local;k<static_cast<int>(f.columns.size());++k)if(r_row(j)[k-local]!=0)++out.ptr[f.columns[k]+1];}
    std::partial_sum(out.ptr.begin(),out.ptr.end(),out.ptr.begin());out.row.resize(out.ptr.back());out.value.resize(out.ptr.back());auto next=out.ptr;
    for(int r=0;r<rank();++r){int j=pivot_columns_[r];const auto& f=symbolic_->fronts[symbolic_->owner[j]];int local=j-f.first;
        for(int k=local;k<static_cast<int>(f.columns.size());++k){double v=r_row(j)[k-local];if(v!=0){auto p=next[f.columns[k]]++;out.row[p]=r;out.value[p]=v;}}}
    return out;
}
std::vector<double> QRFactor::solve(const std::vector<double>& b)const{
    require_ready();std::vector<double> x(symbolic_->n);SolveWorkspace workspace;solve(b,x,workspace);return x;
}
void QRFactor::reserve(SolveWorkspace& workspace)const{
    require_ready();std::size_t rows=0;
    for(const auto& r:records_)rows=std::max(rows,r.slots.size());
    workspace.y.reserve(symbolic_->m);workspace.x.reserve(symbolic_->n);
    if(workspace.fronts.size()<static_cast<std::size_t>(options_.threads))workspace.fronts.resize(options_.threads);
    for(auto& front:workspace.fronts)front.reserve(rows);
}
void QRFactor::solve(std::span<const double> b,std::span<double> x,SolveWorkspace& workspace)const{
    require_ready();
    if(b.size()!=static_cast<std::size_t>(symbolic_->m)||x.size()!=static_cast<std::size_t>(symbolic_->n))throw std::runtime_error("QR RHS dimension mismatch");
    reserve(workspace);
    // Q^T b in the row slots of the fronts. A front has no scheduling point, so
    // every thread can keep its own buffer.
    auto& w=workspace.y;w.assign(b.begin(),b.end());
    std::atomic<bool> failed{false};std::exception_ptr failure;
    auto process=[&](const int* ids,int count){
        auto& local=workspace.fronts[options_.threads>1?omp_get_thread_num():0];
        for(int i=0;i<count;++i)apply_front(records_[ids?ids[i]:i],w.data(),1,true,local);
    };
    engine::traverse<16,20000000>(*symbolic_,options_.threads,true,process,failed,failure);
    auto& y=workspace.x;y.assign(symbolic_->n,0.);
    for(int r=rank();r-->0;){int j=pivot_columns_[r];const auto& f=symbolic_->fronts[symbolic_->owner[j]];int local=j-f.first;
        double v=w[output_slots_[r]];const auto* values=r_row(j);for(int k=local+1;k<static_cast<int>(f.columns.size());++k)v-=values[k-local]*y[f.columns[k]];
        y[j]=v/values[0];if(!std::isfinite(y[j]))throw std::runtime_error("Nonfinite QR solution");}
    for(int j=0;j<symbolic_->n;++j)x[symbolic_->order[j]]=y[j];
}
void QRFactor::prepare_minimum_norm(){
    require_ready();if(rank()==symbolic_->n||rank()==0){minimum_factor_.reset();minimum_plan_.reset();return;}
    // B = R_active^T, of shape n by rank and full column rank in the
    // computed factor. Its triangular transpose solves the constraint.
    GeneralMatrix b;b.m=symbolic_->n;b.n=rank();b.ptr.push_back(0);
    for(int j:pivot_columns_){const auto& f=symbolic_->fronts[symbolic_->owner[j]];int local=j-f.first;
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
