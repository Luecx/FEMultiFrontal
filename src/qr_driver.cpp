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

// Work/span model treats each front as one serial task. It diagnoses the
// tree's available inter-front parallelism; actual numeric scheduling can
// also parallelize the dense work inside a single front.
void front_diagnostics(const QRSymbolic& plan) {
    const auto nf=plan.fronts.size();
    std::vector<double> span(nf,0.);
    std::vector<int> depth(nf,0),level_count(nf+1,0);
    double max_work=0.,critical_work=0.;
    int leaves=0,max_depth=0,max_level_width=0;
    for(int f:plan.postorder) {
        double predecessor=0.;
        int level=0;
        for(int c=plan.first_child[f];c>=0;c=plan.next_child[c]){
            predecessor=std::max(predecessor,span[c]);
            level=std::max(level,depth[c]);
        }
        if(plan.first_child[f]<0)++leaves;
        depth[f]=level+1;
        span[f]=predecessor+plan.fronts[f].work;
        max_work=std::max(max_work,plan.fronts[f].work);
        critical_work=std::max(critical_work,span[f]);
        max_depth=std::max(max_depth,depth[f]);
        max_level_width=std::max(max_level_width,++level_count[depth[f]]);
    }
    std::cout<<"front_diagnostics roots="<<plan.roots.size()<<" leaves="<<leaves
        <<" tree_depth="<<max_depth<<" max_level_width="<<max_level_width
        <<" critical_path_flops="<<critical_work<<" max_front_flops="<<max_work
        <<" tree_work_span_ratio="<<(critical_work>0.?plan.factor_flops/critical_work:0.)
        <<" max_front_work_fraction="<<(plan.factor_flops>0.?max_work/plan.factor_flops:0.)<<'\n';
}
}
int run_qr_driver(int argc,char** argv){
    QROptions opt;int repeat=1;bool analyze_only=false,minimum=false,diagnostics=false,verify=false,quality_set=false;
    for(int i=2;i<argc;++i){
        std::string arg=argv[i];
        if(arg=="--matrix-type"||arg=="--factorization"){
            if(i+1>=argc)throw std::runtime_error("Missing solver mode");
            ++i;
        }else if(arg=="--ordering"&&i+1<argc){
            std::string val=argv[++i];if(val=="nd")opt.ordering=QROrdering::NestedDissection;
            else if(val=="natural")opt.ordering=QROrdering::Natural;
            else if(val=="colamd")opt.ordering=QROrdering::COLAMD;
            else if(val=="nd-ccolamd")opt.ordering=QROrdering::NDCCOLAMD;
            else if(val=="nd-ccolamd-refined")opt.ordering=QROrdering::RefinedNDCCOLAMD;else throw std::runtime_error("QR accepts colamd, nd-ccolamd, nd-ccolamd-refined, nd or natural ordering");
        }else if(arg=="--repeat"&&i+1<argc)repeat=std::stoi(argv[++i]);
        else if(arg=="--threads"&&i+1<argc)opt.threads=std::stoi(argv[++i]);
        else if(arg=="--block-size"&&i+1<argc)opt.block_size=std::stoi(argv[++i]);
        else if(arg=="--supernode-size"&&i+1<argc)opt.supernode_size=std::stoi(argv[++i]);
        else if(arg=="--relaxed-min-extra"&&i+1<argc)opt.relaxed_min_extra=std::stoi(argv[++i]);
        else if(arg=="--relaxed-divisor"&&i+1<argc)opt.relaxed_divisor=std::stoi(argv[++i]);
        else if(arg=="--hybrid-leaf-size"&&i+1<argc)opt.hybrid_leaf_size=std::stoi(argv[++i]);
        else if(arg=="--front-diagnostics")diagnostics=true;
        else if(arg=="--rank-tolerance"&&i+1<argc)opt.rank_tolerance=std::stod(argv[++i]);
        else if(arg=="--local-pivot-quality"&&i+1<argc){
            const std::string value=argv[++i];std::size_t parsed=0;
            opt.local_pivot_quality=std::stod(value,&parsed);quality_set=true;
            if(parsed!=value.size()||!std::isfinite(opt.local_pivot_quality)||opt.local_pivot_quality<0.||opt.local_pivot_quality>1.)
                throw std::runtime_error("QR local pivot quality must be in [0,1]");
        }
        else if(arg=="--analyze-only")analyze_only=true;
        else if(arg=="--qr-static-pivots")opt.rank_revealing=false;
        else if(arg=="--verify-qr")verify=true;
        else if(arg=="--minimum-norm")minimum=true;
        else if(arg=="--fixed-panel-size")opt.adaptive_panels=false;
        else if(arg=="--profile-qr")opt.profile=true;
        else if(arg=="--no-relaxed-amalgamation")opt.relaxed_amalgamation=false;
        else throw std::runtime_error("Unknown QR option: "+arg);
    }
    if(quality_set&&!opt.rank_revealing)throw std::runtime_error("Local pivot quality requires rank-revealing QR");
    if(repeat<1)throw std::runtime_error("Invalid repeat");
#ifndef _OPENMP
    if(opt.threads>1)throw std::runtime_error("Build with WITH_OPENMP=1 for multiple threads");
#endif
    using Clock=std::chrono::steady_clock;
    auto sec=[](auto begin,auto end){return std::chrono::duration<double>(end-begin).count();};
    auto start=Clock::now();auto a=GeneralMatrix::read(argv[1]);auto loaded=Clock::now();
    auto plan=QRSymbolic::analyze(a,opt);auto analyzed=Clock::now();
    std::cout<<std::setprecision(9)<<"solver=multifrontal_qr ordering="<<(opt.ordering==QROrdering::COLAMD?"colamd":opt.ordering==QROrdering::NDCCOLAMD?"nd-ccolamd":opt.ordering==QROrdering::RefinedNDCCOLAMD?"nd-ccolamd-refined":opt.ordering==QROrdering::Natural?"natural":"nd")<<" matrix_m="<<a.rows()<<" matrix_n="<<a.n<<" nnz="<<a.row.size()
        <<" fronts="<<plan.fronts.size()<<" max_front_rows_bound="<<plan.max_rows<<" max_front_cols="<<plan.max_columns
        <<" r_nnz_bound="<<plan.r_ptr.back()<<" factor_flops_structural="<<plan.factor_flops
        <<" rank_revealing="<<opt.rank_revealing<<" local_pivot_quality="<<std::setprecision(17)<<opt.local_pivot_quality<<std::setprecision(9)<<" load_s="<<sec(start,loaded)<<" symbolic_s="<<sec(loaded,analyzed)<<'\n';
    if(diagnostics) {
        std::cout<<"front_options supernode_size="<<opt.supernode_size
            <<" relaxed="<<opt.relaxed_amalgamation<<" relaxed_min_extra="<<opt.relaxed_min_extra
            <<" relaxed_divisor="<<opt.relaxed_divisor<<" hybrid_leaf_size="<<opt.hybrid_leaf_size<<'\n';
        front_diagnostics(plan);
    }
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
            <<" factorization_rank="<<factor.factorization_rank()<<" delayed_pivots="<<factor.delayed_pivots()<<" numeric_max_front_rows="<<factor.numeric_max_rows()<<" numeric_max_front_cols="<<factor.numeric_max_columns()<<" absolute_rank_tolerance="<<std::setprecision(17)<<factor.absolute_rank_tolerance()<<std::setprecision(9)<<" minimum_pivot="<<factor.minimum_pivot()<<" r_entries="<<factor.r_entries()<<" reflector_entries="<<factor.reflector_entries()
            <<" peak_front_contribution_mib="<<factor.peak_workspace_bytes()/1048576.
            <<" inherited_fronts="<<factor.inherited_fronts()<<" threads_used="<<factor.threads_used()<<" factor_s="<<sec(t,factored)<<" minimum_norm_setup_s="<<sec(factored,prepared)
            <<" solve_s="<<sec(prepared,solved)<<" relative_residual="<<relative<<'\n';
        if(verify){
            // Two independent deterministic probe vectors, outside timings;
            // verify A*P*z=Q*R*z, and Q^T*Q*w=w without forming dense Q.
            auto r=factor.R();double fact_error=0.,orth_error=0.;
            for(double freq:{.137,.317}){
                std::vector<double> z(a.n),original(a.n),w(a.rows());
                for(int j=0;j<a.n;++j){z[j]=std::sin(freq*(j+1));original[factor.column_order()[j]]=z[j];}
                for(int i=0;i<a.rows();++i)w[i]=std::cos(freq*(i+1));
                auto lhs=a.multiply(original),rhs2=factor.apply_Q(r.multiply(z));
                for(int i=0;i<a.rows();++i)rhs2[i]-=lhs[i];
                fact_error=std::max(fact_error,norm(rhs2)/std::max(norm(lhs),1e-300));
                auto q=factor.apply_QT(factor.apply_Q(w));
                for(int i=0;i<a.rows();++i)q[i]-=w[i];
                orth_error=std::max(orth_error,norm(q)/std::max(norm(w),1e-300));
            }
            std::cout<<"verification="<<trial+1<<" factorization_error="<<fact_error<<" orthogonality_error="<<orth_error<<'\n';
            if(!std::isfinite(fact_error)||!std::isfinite(orth_error)||fact_error>1e-8||orth_error>1e-8)
                throw std::runtime_error("QR factor verification failed");
        }
        if(opt.profile){
            const auto& p=factor.profile_seconds();
            std::cout<<"profile_front_sum_s assembly="<<p[QRFactor::Assembly]
                <<" pivot_panel="<<p[QRFactor::PivotPanel]<<" compression="<<p[QRFactor::Compression]
                <<" export="<<p[QRFactor::Export]<<'\n';
        }
        if(!std::isfinite(relative)||relative>1e-8)throw std::runtime_error("QR manufactured-solution residual check failed");
        times.push_back(sec(t,factored));
    }
    std::sort(times.begin(),times.end());std::cout<<"median_factor_s="<<times[times.size()/2]<<'\n';return 0;
}
} // namespace mf
