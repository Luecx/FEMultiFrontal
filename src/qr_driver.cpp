#include "qr_driver.h"
#include "qr_factor.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace mf {
namespace {
double norm(const std::vector<double>& x){double d=0;for(double v:x)d=std::hypot(d,v);return d;}
}
int run_qr_driver(int argc,char** argv){
    QROptions opt;int repeat=1;bool analyze_only=false,minimum=false;
    for(int i=2;i<argc;++i){
        std::string arg=argv[i];
        if(arg=="--matrix-type"||arg=="--factorization"){
            if(i+1>=argc)throw std::runtime_error("Missing solver mode");
            ++i;
        }else if(arg=="--ordering"&&i+1<argc){
            std::string val=argv[++i];if(val=="nd")opt.ordering=QROrdering::NestedDissection;
            else if(val=="natural")opt.ordering=QROrdering::Natural;else throw std::runtime_error("QR accepts nd or natural ordering");
        }else if(arg=="--repeat"&&i+1<argc)repeat=std::stoi(argv[++i]);
        else if(arg=="--threads"&&i+1<argc)opt.threads=std::stoi(argv[++i]);
        else if(arg=="--block-size"&&i+1<argc)opt.block_size=std::stoi(argv[++i]);
        else if(arg=="--supernode-size"&&i+1<argc)opt.supernode_size=std::stoi(argv[++i]);
        else if(arg=="--rank-tolerance"&&i+1<argc)opt.rank_tolerance=std::stod(argv[++i]);
        else if(arg=="--analyze-only")analyze_only=true;
        else if(arg=="--minimum-norm")minimum=true;
        else if(arg=="--fixed-panel-size")opt.adaptive_panels=false;
        else if(arg=="--profile-qr")opt.profile=true;
        else if(arg=="--profile-compression"){opt.profile_compression=true;opt.profile=true;}
        else if(arg=="--no-relaxed-amalgamation")opt.relaxed_amalgamation=false;
        else throw std::runtime_error("Unknown QR option: "+arg);
    }
    if(repeat<1)throw std::runtime_error("Invalid repeat");
#ifndef _OPENMP
    if(opt.threads>1)throw std::runtime_error("Build with WITH_OPENMP=1 for multiple threads");
#endif
    using Clock=std::chrono::steady_clock;
    auto sec=[](auto begin,auto end){return std::chrono::duration<double>(end-begin).count();};
    auto start=Clock::now();auto a=GeneralMatrix::read(argv[1]);auto loaded=Clock::now();
    auto plan=QRSymbolic::analyze(a,opt);auto analyzed=Clock::now();
    std::cout<<std::setprecision(9)<<"solver=multifrontal_qr matrix_m="<<a.rows()<<" matrix_n="<<a.n<<" nnz="<<a.row.size()
        <<" fronts="<<plan.fronts.size()<<" max_front_rows_bound="<<plan.max_rows<<" max_front_cols="<<plan.max_columns
        <<" r_nnz_bound="<<plan.r_ptr.back()<<" factor_flops_structural="<<plan.factor_flops
        <<" load_s="<<sec(start,loaded)<<" symbolic_s="<<sec(loaded,analyzed)<<'\n';
    if(analyze_only)return 0;
    std::vector<double> exact(a.n);for(int j=0;j<a.n;++j)exact[j]=std::sin(.17*j)+.5*std::cos(.031*j);
    const auto rhs=a.multiply(exact);
    QRFactor factor;std::vector<double> times;
    for(int trial=0;trial<repeat;++trial){
        auto t=Clock::now();factor.factorize(a,plan,opt);auto factored=Clock::now();
        if(minimum)factor.prepare_minimum_norm();
        auto prepared=Clock::now();auto x=minimum?factor.solve_minimum_norm(rhs):factor.solve(rhs);auto solved=Clock::now();
        auto residual=a.multiply(x);for(int r=0;r<a.rows();++r)residual[r]-=rhs[r];
        double relative=norm(residual)/std::max(norm(rhs),1e-300);
        std::cout<<"trial="<<trial+1<<" rank="<<factor.rank()<<" estimated_rank="<<factor.estimated_rank()
            <<" r_entries="<<factor.r_entries()<<" reflector_entries="<<factor.reflector_entries()
            <<" peak_front_contribution_mib="<<factor.peak_workspace_bytes()/1048576.
            <<" inherited_fronts="<<factor.inherited_fronts()<<" threads_used="<<factor.threads_used()<<" factor_s="<<sec(t,factored)<<" minimum_norm_setup_s="<<sec(factored,prepared)
            <<" solve_s="<<sec(prepared,solved)<<" relative_residual="<<relative<<'\n';
        if(opt.profile){
            const auto& p=factor.profile_seconds();
            std::cout<<"profile_front_sum_s assembly="<<p[QRFactor::Assembly]
                <<" pivot_panel="<<p[QRFactor::PivotPanel]<<" compression="<<p[QRFactor::Compression]
                <<" export="<<p[QRFactor::Export]<<'\n';
        }
        if(opt.profile_compression){
            const auto& d=factor.compression_profile();
            const char* names[]={"larfg","larf","scratch","build_v","larft","pack_v","larfb"};
            static_assert(sizeof(names)/sizeof(names[0])==QRCompressionProfile::Count);
            double measured=0.;
            std::cout<<"profile_compression_detail_s";
            for(int i=0;i<QRCompressionProfile::Count;++i){std::cout<<' '<<names[i]<<'='<<d.seconds[i];measured+=d.seconds[i];}
            std::cout<<" measured="<<measured<<" other="<<factor.profile_seconds()[QRFactor::Compression]-measured<<'\n';
            std::cout<<"profile_compression_calls";
            for(int i=0;i<QRCompressionProfile::Count;++i)std::cout<<' '<<names[i]<<'='<<d.calls[i];
            std::cout<<" fronts="<<d.fronts<<" panels="<<d.panels
                <<" rows_sum="<<d.rows_sum<<" columns_sum="<<d.columns_sum
                <<" max_rows="<<d.max_rows<<" max_columns="<<d.max_columns<<'\n';
        }
        if(!std::isfinite(relative)||relative>1e-8)throw std::runtime_error("QR manufactured-solution residual check failed");
        times.push_back(sec(t,factored));
    }
    std::sort(times.begin(),times.end());std::cout<<"median_factor_s="<<times[times.size()/2]<<'\n';return 0;
}
} // namespace mf
