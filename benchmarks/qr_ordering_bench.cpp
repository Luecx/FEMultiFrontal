// Isolate ordering from the numerical QR implementation.
// CHOLMOD is used for ordering only; FEMF always factors the original
// operator (with columns permuted), never the normal equations.
#include "qr_factor.h"
#include <SuiteSparseQR_C.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
struct Cholmod {
    cholmod_common cc{};
    cholmod_sparse *a=nullptr,*at=nullptr;
    SuiteSparseQR_C_factorization* qr=nullptr;
    cholmod_dense *b=nullptr,*y=nullptr,*x=nullptr;
    Cholmod(){if(!cholmod_l_start(&cc))throw std::runtime_error("CHOLMOD start failed");cc.print=0;cc.useGPU=0;cc.SPQR_grain=1;cc.SPQR_nthreads=1;}
    ~Cholmod(){clear_solve();cholmod_l_free_dense(&b,&cc);SuiteSparseQR_C_free(&qr,&cc);cholmod_l_free_sparse(&at,&cc);cholmod_l_free_sparse(&a,&cc);cholmod_l_finish(&cc);}
    void clear_solve(){cholmod_l_free_dense(&x,&cc);cholmod_l_free_dense(&y,&cc);}
    Cholmod(const Cholmod&)=delete;
    void import(const mf::GeneralMatrix& a){
        cholmod_l_free_sparse(&at,&cc);cholmod_l_free_sparse(&this->a,&cc);
        this->a=cholmod_l_allocate_sparse(a.rows(),a.n,a.row.size(),1,1,0,CHOLMOD_REAL,&cc);
        if(!this->a||this->a->itype!=CHOLMOD_LONG)throw std::runtime_error("CHOLMOD allocation failed");
        std::copy(a.ptr.begin(),a.ptr.end(),static_cast<std::int64_t*>(this->a->p));
        std::copy(a.row.begin(),a.row.end(),static_cast<std::int64_t*>(this->a->i));
        std::copy(a.value.begin(),a.value.end(),static_cast<double*>(this->a->x));
    }
};
std::vector<int> ordering(const mf::GeneralMatrix& a,const std::string& mode){
    Cholmod w;w.import(a);
    // CHOLMOD orders rows of A*A^T, so supply A^T to order columns
    // of the original unsymmetric rectangular operator.
    w.at=cholmod_l_transpose(w.a,0,&w.cc);
    if(!w.at)throw std::runtime_error("Pattern transpose failed");
    std::vector<std::int64_t> p(a.n);
    int ok=0;
    if(mode=="colamd")ok=cholmod_l_colamd(w.at,nullptr,0,1,p.data(),&w.cc);
    else if(mode=="amd")ok=cholmod_l_amd(w.at,nullptr,0,p.data(),&w.cc);
    else if(mode=="metis")ok=cholmod_l_metis(w.at,nullptr,0,1,p.data(),&w.cc);
    else throw std::runtime_error("Unknown ordering: "+mode);
    if(!ok)throw std::runtime_error("Ordering unavailable or failed: "+mode);
    std::vector<int> out(a.n),seen(a.n);
    for(int j=0;j<a.n;++j){
        if(p[j]<0||p[j]>=a.n||seen[p[j]]++)throw std::runtime_error("Invalid permutation");
        out[j]=static_cast<int>(p[j]);
    }
    return out;
}
double norm(const std::vector<double>& x){double s=0;for(double v:x)s=std::hypot(s,v);return s;}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
}
int main(int argc,char** argv){
    try{
        if(argc<2)throw std::runtime_error("Usage: qr_ordering_bench matrix [--ordering nd|colamd|amd|metis] [--threads N] [--repeat N] [--numeric]");
        std::string mode="nd";int threads=1,repeat=3;bool numeric=false;
        for(int i=2;i<argc;++i){
            std::string arg=argv[i];
            if(arg=="--numeric"){numeric=true;continue;}
            if(i+1==argc)throw std::runtime_error("Missing option value");
            std::string v=argv[++i];
            if(arg=="--ordering")mode=v;
            else if(arg=="--threads")threads=std::stoi(v);
            else if(arg=="--repeat")repeat=std::stoi(v);
            else throw std::runtime_error("Unknown option: "+arg);
        }
        if(threads<1||repeat<1)throw std::runtime_error("Invalid threads/repeat");
        auto a=mf::GeneralMatrix::read(argv[1]);
        std::vector<int> rows(a.rows());std::iota(rows.begin(),rows.end(),0);
        mf::QROptions opt;opt.threads=threads;
        mf::QRSymbolic plan;
        mf::GeneralMatrix permuted;
        double order_s=0,analysis_s=0;
        if(mode=="nd"){
            auto t=Clock::now();plan=mf::QRSymbolic::analyze(a,opt);analysis_s=elapsed(t);
            permuted=a.permute(rows,plan.order);
        }else{
            auto t=Clock::now();auto p=ordering(a,mode);order_s=elapsed(t);
            permuted=a.permute(rows,p);
            opt.ordering=mf::QROrdering::Natural;
            t=Clock::now();plan=mf::QRSymbolic::analyze(permuted,opt);analysis_s=elapsed(t);
        }
        // Both symbolic implementations see exactly the same column order.
        // Fixed SPQR expert analysis has no singleton preprocessing.
        Cholmod w;w.import(permuted);
        auto t=Clock::now();w.qr=SuiteSparseQR_C_symbolic(SPQR_ORDERING_FIXED,0,w.a,&w.cc);
        const double spqr_analysis=elapsed(t);
        if(!w.qr)throw std::runtime_error("SPQR fixed symbolic failed");
        std::cout<<std::setprecision(9)<<"ordering="<<mode<<" matrix_m="<<a.rows()<<" matrix_n="<<a.n
            <<" nnz="<<a.row.size()<<" threads="<<threads<<" external_order_s="<<order_s
            <<" femf_symbolic_s="<<analysis_s<<" femf_order_symbolic_s="<<order_s+analysis_s
            <<" femf_fronts="<<plan.fronts.size()<<" femf_max_rows="<<plan.max_rows
            <<" femf_max_cols="<<plan.max_columns<<" femf_r_bound="<<plan.r_ptr.back()
            <<" femf_structural_flops="<<plan.factor_flops
            <<" spqr_fixed_symbolic_s="<<spqr_analysis<<" spqr_fronts="<<w.cc.SPQR_istat[2]
            <<" spqr_ordering_used="<<w.cc.SPQR_istat[7]<<" spqr_r_storage_stat="<<w.cc.SPQR_istat[0]<<" spqr_flops_bound="<<w.cc.SPQR_flopcount_bound
            <<" spqr_version="<<SPQR_MAIN_VERSION<<'.'<<SPQR_SUB_VERSION<<'.'<<SPQR_SUBSUB_VERSION<<'\n';
        if(!numeric)return 0;
        const auto& input=mode=="nd"?a:permuted;
        std::vector<double> x0(input.n);
        for(int j=0;j<input.n;++j)x0[j]=std::sin(.17*j)+.5*std::cos(.031*j);
        // RHS is identical in original physical row coordinates in both paths.
        auto rhs=a.multiply(x0);
        w.b=cholmod_l_allocate_dense(a.rows(),1,a.rows(),CHOLMOD_REAL,&w.cc);
        if(!w.b)throw std::runtime_error("SPQR RHS allocation failed");
        std::copy(rhs.begin(),rhs.end(),static_cast<double*>(w.b->x));
        mf::QRFactor f;
        std::vector<double> femf_times,spqr_times;
        for(int i=0;i<repeat;++i){
            t=Clock::now();f.factorize(input,plan,opt);double fs=elapsed(t);
            auto res=input.multiply(f.solve(rhs));for(int j=0;j<input.rows();++j)res[j]-=rhs[j];
            double rel=norm(res)/std::max(norm(rhs),1e-300);
            if(!std::isfinite(rel)||rel>1e-8||f.rank()!=std::min(input.rows(),input.n))throw std::runtime_error("FEMF residual/rank check failed");
            t=Clock::now();
            if(!SuiteSparseQR_C_numeric(SPQR_NO_TOL,w.a,w.qr,&w.cc))throw std::runtime_error("SPQR fixed numeric failed");
            double ss=elapsed(t);
            if(w.cc.SPQR_istat[4]!=f.rank())throw std::runtime_error("SPQR rank mismatch");
            double spqr_flops=w.cc.SPQR_flopcount;
            w.y=SuiteSparseQR_C_qmult(SPQR_QTX,w.qr,w.b,&w.cc);
            if(!w.y)throw std::runtime_error("SPQR Q application failed");
            w.x=SuiteSparseQR_C_solve(SPQR_RETX_EQUALS_B,w.qr,w.y,&w.cc);
            if(!w.x||w.x->nrow!=static_cast<std::size_t>(a.n))throw std::runtime_error("SPQR solve failed");
            auto* values=static_cast<double*>(w.x->x);
            auto spqr_res=permuted.multiply(std::vector<double>(values,values+a.n));
            for(int j=0;j<a.rows();++j)spqr_res[j]-=rhs[j];
            double spqr_rel=norm(spqr_res)/std::max(norm(rhs),1e-300);
            if(!std::isfinite(spqr_rel)||spqr_rel>1e-8)throw std::runtime_error("SPQR residual check failed");
            w.clear_solve();
            femf_times.push_back(fs);spqr_times.push_back(ss);
            std::cout<<"trial="<<i+1<<" femf_factor_s="<<fs<<" spqr_fixed_factor_s="<<ss
                <<" femf_residual="<<rel<<" spqr_residual="<<spqr_rel<<" rank="<<f.rank()<<" spqr_flops="<<spqr_flops<<'\n';
        }
        std::cout<<"median_femf_factor_s="<<median(femf_times)<<" median_spqr_fixed_factor_s="<<median(spqr_times)<<'\n';
    }catch(const std::exception& e){std::cerr<<"Ordering benchmark: "<<e.what()<<'\n';return 1;}
}
