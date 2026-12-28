// Standalone, single-thread microbenchmark of the merged BLAS1/2 kernels.
#include "blas12_variants.h"
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdlib>
#include <cstdint>

using namespace mf;
namespace ex=mf::experiment;
using Vec=std::vector<double>;
using Clock=std::chrono::steady_clock;
static int repeats=5;
static double sample_ms=0.5;
static bool validate_only=false;
static std::string filter;
static std::size_t cases=0, failures=0;

// Deterministic nonzero values: independent seeded noise rather than correlated
// sine waves. The initial result is restored outside the measured interval.
static Vec values(std::size_t n,unsigned seed,double scale=1.) {
    std::mt19937 rng(seed);std::uniform_real_distribution<double> d(-scale,scale);Vec v(n);for(auto& x:v)x=d(rng);return v;
}
static std::vector<int> indices(int n,int layout) {
    std::vector<int> ids;std::mt19937 gen(781);
    for(int i=0;i<n;++i){if(layout==1 && i%13==2)continue;if(layout==2 && i%3==1)continue;if(layout==3 && gen()%5!=0)continue;ids.push_back(i);}
    return ids;
}
static const char* layouts[]={"dense","few_holes","many_holes","random20"};
static double error(const Vec& out,const Vec& ref) {
    double e=0;for(std::size_t i=0;i<ref.size();++i){if(!std::isfinite(out[i])||!std::isfinite(ref[i]))return INFINITY;e=std::max(e,std::abs(out[i]-ref[i])/std::max(1.,std::abs(ref[i])));}return e;
}
// All alternatives use the identical indirect call site. A pool of up to 128
// output arrays (bounded to ~32 KiB, at least one array) is reset outside each
// timed block. Each invocation sees fresh data, including TRSV; no underflow
// or steadily accumulating updates. The barrier prevents dead-code elimination.
template<class Fn,class Invoke> static double sample(Fn fn,const Vec& start,Invoke invoke) {
    const std::size_t count=std::clamp(std::size_t(32768)/(sizeof(double)*std::max<std::size_t>(1,start.size())),std::size_t(1),std::size_t(128));
    const std::size_t stride=std::max<std::size_t>(1,start.size());
    Vec pool(count*stride); double ns=0;std::size_t calls=0;
    do {
        for(std::size_t i=0;i<count;++i)if(!start.empty())std::memcpy(pool.data()+i*stride,start.data(),start.size()*sizeof(double));
        const auto t=Clock::now();
        for(std::size_t i=0;i<count;++i) {
            double* out=pool.data()+i*stride;
            if(!invoke(fn,out))throw std::runtime_error("unexpected nonfinite benchmark output");
            asm volatile("" : : "g"(out) : "memory");
        }
        ns+=std::chrono::duration<double,std::nano>(Clock::now()-t).count();calls+=count;
    }while(ns<sample_ms*1e6);
    return ns/calls;
}

template<class Fn,std::size_t N,class Invoke> static void run_case(const char* op,int n,int k,const char* layout,int active,int stride,
            const std::array<Fn,N>& f,const std::array<const char*,N>& names,const Vec& start,const Vec& ref,Invoke invoke,
            bool check_nonfinite=false,std::size_t bad=0) {
    if(!filter.empty() && std::string(op).find(filter)==std::string::npos)return;
    ++cases;std::array<double,N> errors{};std::array<bool,N> valid{};std::array<std::vector<double>,N> times;
    for(std::size_t v=0;v<N;++v){Vec out=start;bool ok=invoke(f[v],out.data());errors[v]=error(out,ref);valid[v]=ok && errors[v]<=1e-10;
        if(check_nonfinite){for(double invalid:{std::numeric_limits<double>::quiet_NaN(),INFINITY*1.0}){out=start;out[bad]=invalid;valid[v] &= !invoke(f[v],out.data());}}
        if(!valid[v]){++failures;std::cerr<<"FAIL "<<op<<' '<<names[v]<<" n="<<n<<" k="<<k<<" layout="<<layout<<" err="<<errors[v]<<'\n';}
    }
    if(validate_only || n==0)return;
    // Rotate order per repetition to reduce systematic CPU frequency bias.
    for(int r=0;r<repeats;++r)for(std::size_t j=0;j<N;++j){std::size_t v=(j+std::size_t(r))%N;if(valid[v])times[v].push_back(sample(f[v],start,invoke));}
    std::array<double,N> median{},minimum{};
    for(std::size_t v=0;v<N;++v)if(valid[v]){auto& t=times[v];std::sort(t.begin(),t.end());median[v]=t[t.size()/2];minimum[v]=t.front();}
    for(std::size_t v=0;v<N;++v)std::cout<<op<<','<<n<<','<<k<<','<<layout<<','<<active<<','<<stride<<','<<names[v]<<','<<median[v]<<','<<minimum[v]<<','<<(median[v]>0?median[0]/median[v]:0)<<','<<errors[v]<<','<<(valid[v]?"PASS":"FAIL")<<'\n';
}

#define FUNCS8(op) std::array{&ex::op<0>,&ex::op<1>,&ex::op<2>,&ex::op<3>,&ex::op<4>,&ex::op<5>,&ex::op<6>,&ex::op<7>}
#define FUNCS9(op) std::array{&ex::op<0>,&ex::op<1>,&ex::op<2>,&ex::op<3>,&ex::op<4>,&ex::op<5>,&ex::op<6>,&ex::op<7>,&ex::op<8>}
#define FUNCS10(op) std::array{&ex::op<0>,&ex::op<1>,&ex::op<2>,&ex::op<3>,&ex::op<4>,&ex::op<5>,&ex::op<6>,&ex::op<7>,&ex::op<8>,&ex::op<9>}
static void blas1(int n,int layout){
    auto ids=indices(n,layout);int count=int(ids.size());auto x=values(n,34),y=values(n,932);Vec ref=y;const double alpha=-0.37;
    if(layout==0){for(int i=0;i<n;++i)ref[i]+=alpha*x[i];
        run_case("axpy",n,0,layouts[layout],n,0,FUNCS9(axpy),std::array{"baseline","restrict","unroll2","unroll4","unroll8","avx4","avx8","avx16","avx32"},y,ref,[&](auto f,double* out){f(n,alpha,x.data(),out);return true;});}
    ref=y;for(int i=0;i<count;++i)ref[ids[i]]+=alpha*x[i];
    run_case("axpy_indexed",n,0,layouts[layout],count,0,FUNCS9(axpy_indexed),std::array{"baseline","unroll2","unroll4","unroll8","runs_auto","runs_avx8","gather_scatter4","contiguous8","contiguous16"},y,ref,[&](auto f,double* out){f(count,alpha,x.data(),ids.data(),out);return true;});
    ref=y;for(int i:ids)ref[i]+=alpha*x[i];
    run_case("axpy_active",n,0,layouts[layout],count,0,FUNCS9(axpy_active),std::array{"baseline","scalar_checked","two_pass","runs_auto_checked","avx4","avx8","avx16","gather_scatter","scalarload_scatter"},y,ref,[&](auto f,double* out){return f(ids,alpha,x.data(),out);},count>0,count?ids[count/2]:0);
    long double sum=0;for(int i=0;i<count;++i)sum+=(long double)x[i]*y[ids[i]];
    run_case("dot_indexed",n,0,layouts[layout],count,0,FUNCS10(dot_indexed),std::array{"baseline","scalar1","scalar2","scalar4","gather4","gather8","gather16","scalarload8","scalarload16","contiguous_or_gather16"},Vec{0},Vec{double(sum)},[&](auto f,double* out){out[0]=f(count,x.data(),ids.data(),y.data());return true;});
    double max=0;for(int i:ids)max=std::max(max,std::abs(x[i]));
    run_case("amax",n,0,layouts[layout],count,0,FUNCS9(amax),std::array{"baseline","unroll2","unroll4","unroll8","gather4","gather8","scalarload8","scalarload4","contiguous_or_gather8"},Vec{0},Vec{max},[&](auto f,double* out){out[0]=f(ids,x.data());return true;});
    // NaN must not mask a later or earlier finite maximum; infinity wins.
    if(count>1 && n<=65 && (filter.empty() || filter=="amax")){
        auto a=x;a[ids.front()]=INFINITY;a[ids.back()]=std::numeric_limits<double>::quiet_NaN();for(auto f:FUNCS9(amax))if(f(ids,a.data())!=INFINITY){++failures;std::cerr<<"FAIL amax nonfinite semantics\n";}}
}
static void gemv_case(int n,int k,int layout,int xs){
    auto ids=indices(n,layout);int stride=n+3;auto a=values(std::size_t(stride)*std::max(k,1),328);auto x=values(std::size_t(std::max(1,k))*xs,777);auto y=values(n,348);Vec ref=y;
    for(int r:ids)for(int p=0;p<k;++p)ref[r]-=a[std::size_t(p)*stride+r]*x[p*xs];
    Panel<const double> panel{a.data(),n,k,stride};
    run_case("gemv",n,k,layouts[layout],int(ids.size()),xs,FUNCS10(gemv),std::array{"baseline","row_scalar","column_scalar","column_runs_checked","tile4","tile8","tile16","tile32","hole_gather","hole_scalarload"},y,ref,[&](auto f,double* out){return f(panel,x.data(),xs,ids,out);},!ids.empty(),ids.empty()?0:ids[ids.size()/2]);
}
static void ger_case(int n,int layout,int row_limit=0){
    auto rows=indices(n,layout==0?0:1),cols=indices(n,layout);if(row_limit>0 && int(rows.size())>row_limit)rows.resize(row_limit);int stride=n+3;auto x=values(rows.size(),89),y=values(n,234),a=values(std::size_t(n)*stride,89);Vec ref=a;
    for(std::size_t i=0;i<rows.size();++i)for(int c:cols)ref[std::size_t(rows[i])*stride+c]-=x[i]*y[c];
    run_case("ger",n,int(rows.size()),layouts[layout],int(cols.size()),stride,FUNCS9(ger),std::array{"baseline","scalar_checked","two_pass","row_runs","row_avx4","row_avx8","tile_rows2","tile_rows4","tile_rows2_gather"},a,ref,[&](auto f,double* out){return f(rows,x.data(),cols,y.data(),out,stride);},!rows.empty()&&!cols.empty(),rows.empty()||cols.empty()?0:std::size_t(rows[rows.size()/2])*stride+cols[cols.size()/2]);
}
static void spr_case(int n,int origin){
    auto a=values(packed_size(n+origin),99),x=values(n,83);Vec ref=a;PackedLower lower{ref.data(),origin};
    for(int i=0;i<n;++i)for(int j=0;j<=i;++j)lower(i,j)-=x[i]*x[j];
    run_case("spr",n,0,origin?"origin7":"origin0",n,origin,FUNCS9(spr),std::array{"baseline","row_restrict","row_unroll2","row_avx4","row_avx8","row_avx16","tile_rows2","tile_rows4","tile_rows8"},a,ref,[&](auto f,double* out){f(n,x.data(),PackedLower{out,origin});return true;});
}
template<bool Separate> static void trsv_case(int n,int k,int layout){
    auto ids=indices(12*n+128,layout);if(int(ids.size())<n)throw std::runtime_error("not enough ids");ids.resize(n);int size=ids.back()+1;
    auto start=values(size,321),rhs=values(size,78,0.2);Vec ref=start,diag(k);std::vector<Vec> cols(k);std::vector<const double*> ptr(k);
    for(int j=0;j<k;++j){cols[j]=values(n-j,23+j,0.1);cols[j][0]=diag[j]=1.5+0.1*j;ptr[j]=cols[j].data()+(Separate?1:0);}
    for(int j=0;j<k;++j){int r=ids[j];if constexpr(!Separate)ref[r]+=rhs[r];ref[r]/=diag[j];for(int i=j+1;i<n;++i)ref[ids[i]]-=cols[j][i-j]*ref[r];}
    const ColumnPanel<const double> p{ptr.data(),n,k};
    const auto fs=std::array{&ex::trsv<0,Separate>,&ex::trsv<1,Separate>,&ex::trsv<2,Separate>,&ex::trsv<3,Separate>,&ex::trsv<4,Separate>,&ex::trsv<5,Separate>,&ex::trsv<6,Separate>,&ex::trsv<7,Separate>,&ex::trsv<8,Separate>};
    run_case(Separate?"trsv_panel_separate":"trsv_panel_rhs",n,k,layouts[layout],n,0,fs,std::array{"baseline","column_stream","row_scalar","gather4","gather8","gather16","scalarload8","scalarload16","contiguous8_scalar_holes"},start,ref,[&](auto f,double* out){f(p,diag.data(),ids[0],ids.data()+(Separate?1:0),out,rhs.data());return true;});
}
int main(int argc,char** argv){
    try{
        bool quick=false;
        for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--quick")quick=true;else if(a=="--validate-only")validate_only=true;else if(a=="--op"&&i+1<argc)filter=argv[++i];else if(a=="--repeats"&&i+1<argc)repeats=std::stoi(argv[++i]);else if(a=="--ms"&&i+1<argc)sample_ms=std::stod(argv[++i]);else throw std::runtime_error("Usage: blas12_bench [--quick] [--validate-only] [--op substring] [--repeats N] [--ms N]");}
        if(repeats<1||repeats>100||!(sample_ms>0&&sample_ms<=1000))throw std::runtime_error("invalid timing parameters");
        std::cout<<"# compiler="<<__VERSION__<<" AVX2_FMA="<<ex::simd<<" repeats="<<repeats<<" sample_ms="<<sample_ms<<" pool_bytes=32768\n";
        std::cout<<"operation,n,k,layout,active,stride,variant,median_ns,min_ns,speedup,max_scaled_error,status\n"<<std::setprecision(9);
        const std::vector<int> small=quick?std::vector<int>{0,1,7,33,129}:std::vector<int>{0,1,3,4,7,8,15,16,17,31,32,33,65,129,257};
        for(int l=0;l<4;++l){gemv_case(33,7,l,5);for(int n:small){blas1(n,l);ger_case(n,l);for(int k:{0,1,2,7,16,32})gemv_case(n,k,l,n+3);if(n>0)for(int k:{1,2,4,8})if(k<=n){trsv_case<false>(n,k,l);trsv_case<true>(n,k,l);}}
            for(int n:quick?std::vector<int>{1024}:std::vector<int>{512,1024,4096,16384,65536,262144})blas1(n,l);
            for(int n:quick?std::vector<int>{512}:std::vector<int>{512,1024,4096}){for(int k:{4,16,32,64}){gemv_case(n,k,l,1);gemv_case(n,k,l,n+3);}for(int k:{2,4,8}){trsv_case<false>(n,k,l);trsv_case<true>(n,k,l);}}
            if(!quick)for(int n:{512,1024}){ger_case(n,l);ger_case(n,l,8);}
        }
        for(int n:small)for(int origin:{0,7})spr_case(n,origin);
        for(int n:quick?std::vector<int>{512}:std::vector<int>{512,1024,2048})for(int origin:{0,7})spr_case(n,origin);
        std::cout<<"# cases="<<cases<<" failures="<<failures<<'\n';if(!cases)throw std::runtime_error("no matching operations");return failures?1:0;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 2;}
}
