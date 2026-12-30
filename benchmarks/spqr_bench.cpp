// Independent SuiteSparseQR benchmark; not linked into the FEMF solver.
#include "general_matrix.h"
#include <SuiteSparseQR_C.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b){
    return std::chrono::duration<double>(b-a).count();
}
double norm(const std::vector<double>& x){
    double d=0.;for(double v:x)d=std::hypot(d,v);return d;
}
double median(std::vector<double> x){
    std::sort(x.begin(),x.end());const auto k=x.size()/2;return x.size()%2?x[k]:.5*(x[k-1]+x[k]);
}
const char* env(const char* name){const char* x=std::getenv(name);return x?x:"unset";}

// Own all library allocations even when a numerical operation fails.
struct Workspace {
    cholmod_common cc{};
    cholmod_sparse* a=nullptr;
    cholmod_dense *b=nullptr,*y=nullptr,*x=nullptr;
    SuiteSparseQR_C_factorization* qr=nullptr;
    Workspace(){
        if(!cholmod_l_start(&cc))throw std::runtime_error("CHOLMOD initialization failed");
        cc.print=0;cc.useGPU=0;
        // Current SPQR releases use threaded BLAS, not parallel tree tasks.
        // Explicitly disable the historical task split to avoid oversubscription.
        cc.SPQR_grain=1;cc.SPQR_nthreads=1;
    }
    ~Workspace(){
        clear_solve();SuiteSparseQR_C_free(&qr,&cc);
        cholmod_l_free_sparse(&a,&cc);cholmod_l_free_dense(&b,&cc);
        cholmod_l_finish(&cc);
    }
    void clear_solve(){cholmod_l_free_dense(&x,&cc);cholmod_l_free_dense(&y,&cc);}
    Workspace(const Workspace&)=delete;
    Workspace& operator=(const Workspace&)=delete;
};
}

int main(int argc,char** argv){
    try{
        if(argc<2)throw std::runtime_error("Usage: spqr_bench matrix.mtx [--mode reuse|cold] [--ordering default|metis|colamd|amd|best] [--repeat N] [--threads N] [--tol none|default|ABSOLUTE]");
        int repeat=3,threads=1,ordering=SPQR_ORDERING_DEFAULT;
        std::string mode="reuse",ordering_name="default",tol_name="none";
        double tol=SPQR_NO_TOL;bool allow_tol=false;
        for(int i=2;i<argc;++i){
            const std::string key=argv[i];
            if(i+1==argc)throw std::runtime_error("Missing option value: "+key);
            const std::string val=argv[++i];
            if(key=="--repeat")repeat=std::stoi(val);
            else if(key=="--threads")threads=std::stoi(val);
            else if(key=="--mode")mode=val;
            else if(key=="--ordering"){
                ordering_name=val;
                if(val=="default")ordering=SPQR_ORDERING_DEFAULT;
                else if(val=="metis")ordering=SPQR_ORDERING_METIS;
                else if(val=="colamd")ordering=SPQR_ORDERING_COLAMD;
                else if(val=="amd")ordering=SPQR_ORDERING_AMD;
                else if(val=="best")ordering=SPQR_ORDERING_BEST;
                else throw std::runtime_error("Unknown ordering: "+val);
            }else if(key=="--tol"){
                tol_name=val;
                if(val=="default"){tol=SPQR_DEFAULT_TOL;allow_tol=true;}
                else if(val=="none"){tol=SPQR_NO_TOL;allow_tol=false;}
                else {
                    std::size_t parsed=0;
                    tol=std::stod(val,&parsed);
                    if(parsed!=val.size()||!std::isfinite(tol)||tol<0.)
                        throw std::runtime_error("Absolute tolerance must be finite and nonnegative: "+val);
                    allow_tol=true;
                    tol_name="absolute";
                }
            }else throw std::runtime_error("Unknown option: "+key);
        }
        if(repeat<1||threads<1||(mode!="reuse"&&mode!="cold"))
            throw std::runtime_error("Invalid repeat, threads or mode");
        const auto start=Clock::now();
        auto a=mf::GeneralMatrix::read(argv[1]);const auto loaded=Clock::now();
        // Exactly the same manufactured RHS as src/qr_driver.cpp.
        std::vector<double> exact(a.n);
        for(int j=0;j<a.n;++j)exact[j]=std::sin(.17*j)+.5*std::cos(.031*j);
        const auto rhs=a.multiply(exact);
        const double rhs_norm=std::max(norm(rhs),1e-300);
        Workspace w;
        const auto converted_start=Clock::now();
        w.a=cholmod_l_allocate_sparse(a.rows(),a.n,a.row.size(),1,1,0,CHOLMOD_REAL,&w.cc);
        w.b=cholmod_l_allocate_dense(a.rows(),1,a.rows(),CHOLMOD_REAL,&w.cc);
        if(!w.a||!w.b)throw std::runtime_error("CHOLMOD matrix allocation failed");
        if(w.a->itype!=CHOLMOD_LONG)throw std::runtime_error("Expected 64-bit CHOLMOD indices");
        auto* p=static_cast<std::int64_t*>(w.a->p);
        auto* r=static_cast<std::int64_t*>(w.a->i);
        std::copy(a.ptr.begin(),a.ptr.end(),p);
        std::copy(a.row.begin(),a.row.end(),r);
        std::copy(a.value.begin(),a.value.end(),static_cast<double*>(w.a->x));
        std::copy(rhs.begin(),rhs.end(),static_cast<double*>(w.b->x));
        const auto converted=Clock::now();
        double symbolic=0.;
        if(mode=="reuse"){
            const auto t=Clock::now();
            w.qr=SuiteSparseQR_C_symbolic(ordering,allow_tol,w.a,&w.cc);
            symbolic=seconds(t,Clock::now());
            if(!w.qr)throw std::runtime_error("SuiteSparseQR symbolic failed");
        }
        std::cout<<std::setprecision(9)<<"solver=suitesparseqr mode="<<mode
            <<" version="<<SPQR_MAIN_VERSION<<'.'<<SPQR_SUB_VERSION<<'.'<<SPQR_SUBSUB_VERSION
            <<" matrix_m="<<a.rows()<<" matrix_n="<<a.n<<" nnz="<<a.row.size()
            <<" ordering="<<ordering_name<<" tol="<<tol_name
            <<" threads_requested="<<threads<<" spqr_grain="<<w.cc.SPQR_grain
            <<" openblas_threads="<<env("OPENBLAS_NUM_THREADS")
            <<" mkl_threads="<<env("MKL_NUM_THREADS")
            <<" omp_threads="<<env("OMP_NUM_THREADS")
            <<" load_s="<<seconds(start,loaded)<<" convert_s="<<seconds(converted_start,converted)
            <<" symbolic_s="<<symbolic<<'\n';
        std::vector<double> factor_times,solve_times,total_times,analysis_times;
        for(int trial=0;trial<repeat;++trial){
            if(mode=="cold")SuiteSparseQR_C_free(&w.qr,&w.cc);
            const auto t=Clock::now();
            if(mode=="reuse"){
                if(!SuiteSparseQR_C_numeric(tol,w.a,w.qr,&w.cc))
                    throw std::runtime_error("SuiteSparseQR numeric failed");
            }else{
                w.qr=SuiteSparseQR_C_factorize(ordering,tol,w.a,&w.cc);
                if(!w.qr)throw std::runtime_error("SuiteSparseQR full factorization failed");
            }
            const auto factored=Clock::now();
            // Statistics captured before solve calls overwrite workspace stats.
            const auto rank=w.cc.SPQR_istat[4];
            const auto r_stat=w.cc.SPQR_istat[0],h_stat=w.cc.SPQR_istat[1];
            const auto fronts=w.cc.SPQR_istat[2],tasks=w.cc.SPQR_istat[3];
            const auto actual_ordering=w.cc.SPQR_istat[7];
            const double library_analyze=w.cc.SPQR_analyze_time,library_numeric=w.cc.SPQR_factorize_time;
            const double flops=w.cc.SPQR_flopcount,flops_bound=w.cc.SPQR_flopcount_bound;
            if(rank<0||rank>std::min(a.rows(),a.n))throw std::runtime_error("Invalid reported SPQR rank");
            w.y=SuiteSparseQR_C_qmult(SPQR_QTX,w.qr,w.b,&w.cc);
            if(!w.y)throw std::runtime_error("SuiteSparseQR Q^T application failed");
            w.x=SuiteSparseQR_C_solve(SPQR_RETX_EQUALS_B,w.qr,w.y,&w.cc);
            if(!w.x||w.x->nrow!=static_cast<std::size_t>(a.n))
                throw std::runtime_error("SuiteSparseQR triangular solve failed");
            const auto solved=Clock::now();
            const auto* x=static_cast<const double*>(w.x->x);
            auto residual=a.multiply(std::vector<double>(x,x+a.n));
            for(int i=0;i<a.rows();++i)residual[i]-=rhs[i];
            const double relative=norm(residual)/rhs_norm;
            const double factor=mode=="reuse"?seconds(t,factored):library_numeric;
            const double analyze=mode=="reuse"?symbolic:library_analyze;
            const double total=mode=="reuse"?symbolic+factor:seconds(t,factored);
            const double solve=seconds(factored,solved);
            std::cout<<"trial="<<trial+1<<" rank="<<rank<<" factor_s="<<factor
                <<" symbolic_s="<<analyze<<" analyze_factor_s="<<total<<" solve_s="<<solve
                <<" relative_residual="<<relative;
            if(tol_name=="absolute")
                std::cout<<" absolute_rank_tolerance="<<std::setprecision(17)<<tol<<std::setprecision(9);
            std::cout<<" spqr_r_storage_stat="<<r_stat
                <<" spqr_h_storage_stat="<<h_stat<<" fronts="<<fronts<<" spqr_tasks="<<tasks
                <<" spqr_ordering_used="<<actual_ordering<<" spqr_flops="<<flops
                <<" spqr_flops_bound="<<flops_bound
                <<" cholmod_peak_mib="<<w.cc.memory_usage/1048576.<<"\n";
            if(!std::isfinite(relative)||relative>1e-8)
                throw std::runtime_error("SPQR manufactured-solution residual check failed");
            // Timing scope excludes input preparation, residual and cleanup.
            factor_times.push_back(factor);analysis_times.push_back(analyze);
            total_times.push_back(total);solve_times.push_back(solve);
            w.clear_solve();
        }
        std::cout<<"median_factor_s="<<median(factor_times)
            <<" median_symbolic_s="<<median(analysis_times)
            <<" median_analyze_factor_s="<<median(total_times)
            <<" median_solve_s="<<median(solve_times)<<'\n';
        return 0;
    }catch(const std::exception& e){std::cerr<<"SPQR benchmark error: "<<e.what()<<'\n';return 1;}
}

