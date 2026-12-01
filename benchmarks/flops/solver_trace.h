#pragma once
// Experimental serial-only Linux instrumentation, injected into both revisions.
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>
#include <algorithm>
namespace mf::flop_trace {
using Clock=std::chrono::steady_clock;
struct Snapshot { uint64_t nr,enabled,running,cycles,fp; };
struct Result { double cycles=NAN,fp=NAN; };
struct Row {
    const char* kernel;
    int n,k,origin;
    long long pitch_min,pitch_max;
    double useful,seconds,cycles,fp;
};
struct Session;
inline thread_local Session* active=nullptr;
inline long long stride(const double* a,const double* b) {
    auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
    return y>=x ? static_cast<long long>((y-x)/sizeof(double)) : -static_cast<long long>((x-y)/sizeof(double));
}
struct Session {
    int leader=-1,fpfd=-1;
    const char* path=std::getenv("FEMF_FLOP_TRACE");
    bool detail=std::getenv("FEMF_FLOP_DETAIL")!=nullptr;
    uint64_t min_flops=1000000;
    Snapshot begin{},end{};
    Clock::time_point t0{},t1{};
    std::vector<Row> rows;
    explicit Session(int threads) {
        if(!path) return;
        if(threads!=1) throw std::runtime_error("FLOP trace requires threads=1");
        if(const char* x=std::getenv("FEMF_FLOP_MIN")) min_flops=std::strtoull(x,nullptr,10);
        if(detail) rows.reserve(100000);
        perf_event_attr a{};
        a.size=sizeof(a); a.type=PERF_TYPE_HARDWARE; a.config=PERF_COUNT_HW_CPU_CYCLES;
        a.disabled=1; a.exclude_kernel=1; a.exclude_hv=1;
        a.read_format=PERF_FORMAT_GROUP|PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
        leader=static_cast<int>(syscall(SYS_perf_event_open,&a,0,-1,-1,0));
        if(leader<0) throw std::runtime_error("Cannot open core cycle counter");
        a.type=PERF_TYPE_RAW; a.config=0x0f03; a.disabled=0;
        fpfd=static_cast<int>(syscall(SYS_perf_event_open,&a,0,-1,leader,0));
        if(fpfd<0) {close(leader); leader=-1; throw std::runtime_error("Cannot open Zen 3 FLOP counter");}
    }
    ~Session() {
        if(active==this) active=nullptr;
        if(fpfd>=0) close(fpfd);
        if(leader>=0) close(leader);
    }
    Session(const Session&)=delete;
    Session& operator=(const Session&)=delete;
    Snapshot snap() const {
        Snapshot s{};
        if(read(leader,&s,sizeof(s))!=sizeof(s)||s.nr!=2)
            throw std::runtime_error("PMU group read failed");
        return s;
    }
    static Result delta(Snapshot a,Snapshot b) {
        const auto enabled=b.enabled-a.enabled,running=b.running-a.running;
        if(!running||!enabled||double(running)/enabled<0.98) return {};
        const double scale=double(enabled)/running;
        return {double(b.cycles-a.cycles)*scale,double(b.fp-a.fp)*scale};
    }
    void start() {
        if(!path) return;
        if(ioctl(leader,PERF_EVENT_IOC_RESET,PERF_IOC_FLAG_GROUP)<0 ||
           ioctl(leader,PERF_EVENT_IOC_ENABLE,PERF_IOC_FLAG_GROUP)<0)
            throw std::runtime_error("Cannot enable PMU group");
        begin=snap(); t0=Clock::now();
        if(detail) active=this;
    }
    void stop() {
        if(!path) return;
        active=nullptr; t1=Clock::now(); end=snap();
        if(ioctl(leader,PERF_EVENT_IOC_DISABLE,PERF_IOC_FLAG_GROUP)<0)
            throw std::runtime_error("Cannot disable PMU group");
    }
    void emit(int trial) const {
        if(!path) return;
        const auto r=delta(begin,end);
        std::ofstream out(path,std::ios::app);
        if(!out) throw std::runtime_error("Cannot write FLOP trace");
        if(out.tellp()==0) out<<"trial,kernel,n,k,origin,pitch_min,pitch_max,useful_flops,seconds,cycles,hardware_flops,useful_fpc,hardware_fpc\n";
        out<<std::setprecision(17);
        auto write=[&](const Row& x) {
            out<<trial<<','<<x.kernel<<','<<x.n<<','<<x.k<<','<<x.origin<<','
               <<x.pitch_min<<','<<x.pitch_max<<','<<x.useful<<','<<x.seconds<<','
               <<x.cycles<<','<<x.fp<<','<<x.useful/x.cycles<<','<<x.fp/x.cycles<<'\n';
        };
        write({"factor",0,0,0,0,0,NAN,std::chrono::duration<double>(t1-t0).count(),r.cycles,r.fp});
        for(const auto& row:rows) write(row);
    }
};
struct Scope {
    Session* session=nullptr;
    Row row{};
    Snapshot start{};
    Clock::time_point t{};
    // Only outermost measured kernel is recorded; no double counting fallbacks.
    Scope(const char* name,int n,int k,int origin,long long pitch=0,const double* const* columns=nullptr) {
        auto* s=active;
        if(!s||n<=0||k<=0) return;
        const double useful=double(n)*(double(n)+1)*k;
        long long lo=pitch,hi=pitch;
        if(columns&&k>1) {
            lo=hi=stride(columns[0],columns[1]);
            for(int j=2;j<k;++j) {
                auto p=stride(columns[j-1],columns[j]);
                lo=std::min(lo,p); hi=std::max(hi,p);
            }
        }
        // Keep small calls in workload histogram, but avoid two syscalls per tiny update.
        row={name,n,k,origin,lo,hi,useful,NAN,NAN,NAN};
        session=s; active=nullptr;
        if(useful>=s->min_flops) {start=s->snap();t=Clock::now();}
    }
    ~Scope() noexcept {
        if(!session) return;
        try {
            if(row.useful>=session->min_flops) {
                auto endtime=Clock::now();
                auto r=Session::delta(start,session->snap());
                row.seconds=std::chrono::duration<double>(endtime-t).count();
                row.cycles=r.cycles;row.fp=r.fp;
            }
            session->rows.push_back(row);
        } catch(...) { std::terminate(); }
        active=session;
    }
};
}
