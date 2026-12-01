// Standalone single-thread FP64 throughput benchmark (Linux x86-64).
#include "dense.h"
#include "ldlt_indexed_schur.h"
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

#if !defined(__x86_64__) || !defined(__AVX2__) || !defined(__FMA__)
#error "Build this benchmark on x86-64 with AVX2 and FMA enabled"
#endif

struct Counter {
    int fd=-1;
    struct Reading { uint64_t value, enabled, running; };
    Counter(uint32_t type,uint64_t config) {
        perf_event_attr a{};
        a.size=sizeof(a); a.type=type; a.config=config;
        a.disabled=1; a.exclude_kernel=1; a.exclude_hv=1;
        a.read_format=PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
        fd=static_cast<int>(syscall(SYS_perf_event_open,&a,0,-1,-1,0));
    }
    ~Counter() { if(fd>=0) close(fd); }
    Counter(const Counter&)=delete;
    Counter& operator=(const Counter&)=delete;
    void start() {
        if(fd<0) return;
        if(ioctl(fd,PERF_EVENT_IOC_RESET,0)<0 || ioctl(fd,PERF_EVENT_IOC_ENABLE,0)<0)
            throw std::runtime_error("PMU enable failed");
    }
    double stop() {
        if(fd<0) return NAN;
        if(ioctl(fd,PERF_EVENT_IOC_DISABLE,0)<0) throw std::runtime_error("PMU disable failed");
        Reading r{};
        if(read(fd,&r,sizeof(r))!=sizeof(r)||!r.running||!r.enabled) return NAN;
        // Reject heavily multiplexed measurements rather than silently trusting them.
        if(double(r.running)/r.enabled<0.98) return NAN;
        return double(r.value)*double(r.enabled)/double(r.running);
    }
};
using Clock=std::chrono::steady_clock;
struct Sample { double seconds,cycles,hardware; };
template<class F> Sample measure(Counter& cycles,Counter& fp,F&& f) {
    fp.start();
    cycles.start();
    auto begin=Clock::now();
    f();
    auto end=Clock::now();
    const double c=cycles.stop(), h=fp.stop();
    return {std::chrono::duration<double>(end-begin).count(),c,h};
}

// Explicitly 12 vector FMA instructions per iteration, 8 FP64 FLOPs each.
// Independent accumulator chains, no loads/stores in the loop.
// AT&T syntax: c <- a*b+c. All lanes remain finite and non-denormal.
__attribute__((noinline)) void register_fma(uint64_t iterations) {
    const double one=1.0, delta=0.00000001;
    asm volatile(
        "vbroadcastsd %[one], %%ymm12\n\t"
        "vbroadcastsd %[delta], %%ymm13\n\t"
        "vxorpd %%ymm0, %%ymm0, %%ymm0\n\t"
        "vxorpd %%ymm1, %%ymm1, %%ymm1\n\t"
        "vxorpd %%ymm2, %%ymm2, %%ymm2\n\t"
        "vxorpd %%ymm3, %%ymm3, %%ymm3\n\t"
        "vxorpd %%ymm4, %%ymm4, %%ymm4\n\t"
        "vxorpd %%ymm5, %%ymm5, %%ymm5\n\t"
        "vxorpd %%ymm6, %%ymm6, %%ymm6\n\t"
        "vxorpd %%ymm7, %%ymm7, %%ymm7\n\t"
        "vxorpd %%ymm8, %%ymm8, %%ymm8\n\t"
        "vxorpd %%ymm9, %%ymm9, %%ymm9\n\t"
        "vxorpd %%ymm10, %%ymm10, %%ymm10\n\t"
        "vxorpd %%ymm11, %%ymm11, %%ymm11\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm0\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm1\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm2\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm3\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm4\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm5\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm6\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm7\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm8\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm9\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm10\n\t"
        "vfmadd231pd %%ymm12, %%ymm13, %%ymm11\n\t"
        "dec %[count]\n\t"
        "jnz 1b\n\t"
        "vzeroupper\n\t"
        : [count] "+r"(iterations)
        : [one] "m"(one), [delta] "m"(delta)
        : "cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6",
          "ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13");
}

double median(std::vector<double> x) {
    x.erase(std::remove_if(x.begin(),x.end(),[](double v){return !std::isfinite(v);}),x.end());
    if(x.empty()) return NAN;
    std::sort(x.begin(),x.end());
    return (x[(x.size()-1)/2]+x[x.size()/2])*0.5;
}
double peak=16.0, empirical=NAN;
double report(const std::string& name,int n,int k,uint64_t calls,double flops,
              const std::vector<Sample>& s) {
    std::vector<double> time,cyc,hw,throughput,ipc,ghz,ratio;
    for(auto x:s) {
        time.push_back(x.seconds); cyc.push_back(x.cycles); hw.push_back(x.hardware);
        throughput.push_back(flops/x.seconds/1e9);
        ipc.push_back(flops/x.cycles);
        ghz.push_back(x.cycles/x.seconds/1e9);
        ratio.push_back(x.hardware/flops);
    }
    const double fpc=median(ipc), t=median(time);
    std::cout<<name<<','<<n<<','<<k<<','<<calls<<','<<flops<<','<<t<<','
        <<median(cyc)<<','<<median(hw)<<','<<median(ratio)<<','<<median(ghz)<<','
        <<median(throughput)<<','<<fpc<<','<<100*fpc/peak<<','
        <<100*fpc/empirical<<'\n';
    return fpc;
}

std::vector<int> parse_list(const std::string& str) {
    std::vector<int> result;
    std::istringstream input(str);
    std::string token;
    while(std::getline(input,token,',')) {
        size_t used=0;
        int n=std::stoi(token,&used);
        if(used!=token.size() || n<1 || n>16384) throw std::runtime_error("Invalid list entry: "+token);
        result.push_back(n);
    }
    if(result.empty()) throw std::runtime_error("Empty size/rank list");
    return result;
}

#include "microkernel.h"

int main(int argc,char** argv) try {
    int repeats=5;
    bool quick=false, micro=false;
    std::vector<int> custom_sizes, custom_ranks;
    int pitch_pad=0;
    uint64_t raw=0; bool raw_enabled=false;
    for(int i=1;i<argc;++i) {
        std::string opt=argv[i];
        if(opt=="--quick") quick=true;
        else if(opt=="--micro") micro=true;
        else if(opt=="--repeat"&&i+1<argc) repeats=std::stoi(argv[++i]);
        else if(opt=="--sizes"&&i+1<argc) custom_sizes=parse_list(argv[++i]);
        else if(opt=="--ranks"&&i+1<argc) custom_ranks=parse_list(argv[++i]);
        else if(opt=="--pitch-pad"&&i+1<argc) pitch_pad=std::stoi(argv[++i]);
        else if(opt=="--peak"&&i+1<argc) peak=std::stod(argv[++i]);
        else if(opt=="--raw-fp"&&i+1<argc) { raw=std::stoull(argv[++i],nullptr,0); raw_enabled=true; }
        else throw std::runtime_error("Usage: flops [--micro] [--quick] [--repeat N] [--sizes N,...] [--ranks K,...] [--pitch-pad N] [--peak FLOP/cycle] [--raw-fp CONFIG]");
    }
    if(repeats<1||pitch_pad<0||pitch_pad>1024||!(peak>0)||!std::isfinite(peak)) throw std::runtime_error("Invalid settings");
    Counter cycles(PERF_TYPE_HARDWARE,PERF_COUNT_HW_CPU_CYCLES);
    if(cycles.fd<0) std::cerr<<"Core cycle counter unavailable: "<<std::strerror(errno)
        <<"; reporting wall-time GFLOP/s only (no guessed clock).\n";
    Counter fp(raw_enabled?PERF_TYPE_RAW:~uint32_t(0),raw);
    if(raw_enabled&&fp.fd<0) std::cerr<<"Raw FP counter unavailable: "<<std::strerror(errno)<<'\n';
    std::cerr<<"factor_pitch_pad="<<pitch_pad<<'\n';
    std::cout<<std::setprecision(10)<<std::unitbuf;
    std::cout<<"kernel,n,k,calls,useful_flops,seconds,cycles,hardware_fp_events,hw_events_per_flop,effective_ghz,gflops,flops_per_cycle,percent_theoretical,percent_register_peak\n";
    const uint64_t iterations=quick?2000000:20000000;
    register_fma(1000000);
    std::vector<Sample> samples;
    for(int r=0;r<repeats;++r) samples.push_back(measure(cycles,fp,[&]{register_fma(iterations);}));
    empirical=report("register_fma",0,12,iterations,96.0*iterations,samples);
    if(micro) {
        if(pitch_pad!=0) throw std::runtime_error("--micro does not support --pitch-pad");
        const auto sizes=custom_sizes.empty()?std::vector<int>{512,1024,1537,2048,3405}:custom_sizes;
        const auto ranks=custom_ranks.empty()?std::vector<int>{16,33,63,128}:custom_ranks;
        run_micro<4,8>(cycles,fp,repeats,quick,sizes,ranks);
        run_micro<6,8>(cycles,fp,repeats,quick,sizes,ranks);
        run_micro<4,12>(cycles,fp,repeats,quick,sizes,ranks);
        return 0;
    }
    // Matrix initialization, warm-up, reference verification and resets outside timing.
    const std::vector<int> sizes=!custom_sizes.empty()?custom_sizes:quick?std::vector<int>{128,512,1024}:std::vector<int>{128,256,512,1024,2048,3405,4096};
    const std::vector<int> ranks=!custom_ranks.empty()?custom_ranks:quick?std::vector<int>{8,32,63}:std::vector<int>{8,16,32,48,63,64,96,128};
    for(int n:sizes) for(int k:ranks) {
        const int pitch=n+pitch_pad;
        std::vector<double> w(size_t(pitch)*k),signed_w(w.size()),sign(k),scratch;
        std::vector<const double*> columns(k);
        std::vector<int> active(n);
        std::iota(active.begin(),active.end(),0);
        for(int p=0;p<k;++p) {
            sign[p]=(p%5==0?-1.0:1.0);
            columns[p]=w.data()+size_t(p)*pitch;
            for(int i=0;i<n;++i) {
                w[size_t(p)*pitch+i]=0.001*std::sin(0.13*i+0.17*p);
                signed_w[size_t(p)*pitch+i]=sign[p]*w[size_t(p)*pitch+i];
            }
        }
        const int origin=7;
        std::vector<double> c(size_t(n+origin)*(n+origin+1)/2,1.0);
        const double work=double(n)*(n+1)*k;
        const uint64_t calls=std::max<uint64_t>(1,uint64_t(std::ceil((quick?2e7:2e8)/work)));
        for(int variant=0;variant<5;++variant) {
            if(variant==4) {
                active.erase(std::remove_if(active.begin(),active.end(),[](int i){return i%13==2;}),active.end());
            }
            const double per_call=double(active.size())*(active.size()+1)*k;
            const char* names[]={"llt_direct","llt_packed6","ldlt_positive","ldlt_signed","ldlt_indexed_holes"};
            auto kernel=[&] {
                switch(variant) {
                case 0: mf::dense::rank_k_subtract(n,k,columns.data(),c.data(),origin); break;
                case 1: mf::dense::rank_k_subtract_packed6(n,k,columns.data(),c.data(),origin,scratch); break;
                case 2: mf::dense::rank_k_subtract_normalized(n,k,columns.data(),c.data(),origin,scratch,nullptr); break;
                case 3: mf::dense::rank_k_subtract_normalized(n,k,columns.data(),c.data(),origin,scratch,sign.data()); break;
                case 4: mf::dense::rank_k_ldlt_indexed_packed(origin,pitch,active,k,w.data(),signed_w.data(),c.data(),&scratch); break;
                }
            };
            std::fill(c.begin(),c.end(),1.0); kernel();
            // Independent scalar reference at representative diagonal/off-diagonal points.
            for(size_t ir: {size_t(0),active.size()/2,active.size()-1}) {
                int row=active[ir],col=active[ir/2];
                double expected=1.0;
                for(int p=0;p<k;++p) expected-=w[size_t(p)*pitch+row]*w[size_t(p)*pitch+col]*(variant>=3?sign[p]:1.0);
                size_t rr=origin+row;
                if(std::abs(c[rr*(rr+1)/2+origin+col]-expected)>1e-11)
                    throw std::runtime_error("Kernel reference mismatch");
            }
            samples.clear();
            for(int r=0;r<repeats;++r) {
                std::fill(c.begin(),c.end(),1.0);
                samples.push_back(measure(cycles,fp,[&]{for(uint64_t j=0;j<calls;++j) kernel();}));
            }
            report(names[variant],n,k,calls,per_call*calls,samples);
        }
    }
    return 0;
} catch(const std::exception& e) {std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
