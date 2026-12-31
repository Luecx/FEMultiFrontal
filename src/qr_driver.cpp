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
int run_qr_driver(int argc,char** argv,OutputFormat output){
    const bool text=output==OutputFormat::Text;
    Report report(std::cout);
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
        else if(arg=="--profile-qr")opt.profile=true;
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
    if(text){
        report.title("FEMultiFrontal: QR factorization");
        report.section("Matrix");
        report.field("File",argv[1]);
        report.field("Size",Report::dimensions(a.rows(),a.n));
        report.field("Nonzeros",Report::count(a.row.size()));
        report.section("Analysis");
        report.field("Ordering",opt.ordering==QROrdering::NestedDissection?"nested dissection":"natural");
        report.field("Nonzeros in R",Report::count(plan.r_ptr.back()),"upper bound");
        report.field("Largest front",Report::dimensions(plan.max_rows,plan.max_columns),"upper bound");
        report.field("Operations",Report::operations(plan.factor_flops));
        report.field("Time",Report::seconds(sec(loaded,analyzed)),"reading the file "+Report::seconds(sec(start,loaded)));
    }else std::cout<<std::setprecision(9)<<"solver=multifrontal_qr matrix_m="<<a.rows()<<" matrix_n="<<a.n<<" nnz="<<a.row.size()
        <<" fronts="<<plan.fronts.size()<<" max_front_rows_bound="<<plan.max_rows<<" max_front_cols="<<plan.max_columns
        <<" r_nnz_bound="<<plan.r_ptr.back()<<" factor_flops_structural="<<plan.factor_flops
        <<" load_s="<<sec(start,loaded)<<" symbolic_s="<<sec(loaded,analyzed)<<'\n';
    if(analyze_only)return 0;
    std::vector<double> exact(a.n);for(int j=0;j<a.n;++j)exact[j]=std::sin(.17*j)+.5*std::cos(.031*j);
    const auto rhs=a.multiply(exact);
    QRFactor factor;std::vector<double> times;
    if(text){
        report.section("Factorization and solve, "+std::to_string(opt.threads)+(opt.threads==1?" thread":" threads"));
        if(repeat>1)report.header({"Run","Factor","Solve","Residual"});
    }
    for(int trial=0;trial<repeat;++trial){
        auto t=Clock::now();factor.factorize(a,plan,opt);auto factored=Clock::now();
        if(minimum)factor.prepare_minimum_norm();
        auto prepared=Clock::now();auto x=minimum?factor.solve_minimum_norm(rhs):factor.solve(rhs);auto solved=Clock::now();
        auto residual=a.multiply(x);for(int r=0;r<a.rows();++r)residual[r]-=rhs[r];
        double relative=norm(residual)/std::max(norm(rhs),1e-300);
        if(text&&repeat==1){
            report.field("Factor",Report::seconds(sec(t,factored)));
            report.field("Solve",Report::seconds(sec(factored,solved)));
            report.field("Residual",Report::scientific(relative),"relative");
        }else if(text)report.row({std::to_string(trial+1),Report::seconds(sec(t,factored)),
            Report::seconds(sec(factored,solved)),Report::scientific(relative)});
        else std::cout<<"trial="<<trial+1<<" rank="<<factor.rank()<<" estimated_rank="<<factor.estimated_rank()
            <<" r_entries="<<factor.r_entries()<<" reflector_entries="<<factor.reflector_entries()
            <<" peak_front_contribution_mib="<<factor.peak_workspace_bytes()/1048576.
            <<" threads_used="<<factor.threads_used()<<" factor_s="<<sec(t,factored)<<" minimum_norm_setup_s="<<sec(factored,prepared)
            <<" solve_s="<<sec(prepared,solved)<<" relative_residual="<<relative<<'\n';
        if(opt.profile){
            const auto& p=factor.profile_seconds();
            if(text)report.field("Front time","assembly "+Report::seconds(p[QRFactor::Assembly])
                +", pivot panel "+Report::seconds(p[QRFactor::PivotPanel])+", compression "+Report::seconds(p[QRFactor::Compression])
                +", export "+Report::seconds(p[QRFactor::Export]));
            else std::cout<<"profile_front_sum_s assembly="<<p[QRFactor::Assembly]
                <<" pivot_panel="<<p[QRFactor::PivotPanel]<<" compression="<<p[QRFactor::Compression]
                <<" export="<<p[QRFactor::Export]<<'\n';
        }
        if(!std::isfinite(relative)||relative>1e-8)throw std::runtime_error("QR manufactured-solution residual check failed");
        times.push_back(sec(t,factored));
    }
    std::sort(times.begin(),times.end());
    if(text){
        if(repeat>1)report.row({"Median",Report::seconds(times[times.size()/2])});
        report.section("Rank");
        report.field("Rank",Report::count(factor.rank())+" of "+Report::count(std::min(a.rows(),a.n)));
        report.field("Estimated rank",Report::count(factor.estimated_rank()),"with the rank tolerance");
        report.section("Factor");
        report.field("Nonzeros in R",Report::count(factor.r_entries()));
        report.field("Reflectors",Report::count(factor.reflector_entries()),"stored entries");
        report.field("Front memory",Report::bytes(factor.peak_workspace_bytes()));
        return 0;
    }
    std::cout<<"median_factor_s="<<times[times.size()/2]<<'\n';return 0;
}
} // namespace mf
