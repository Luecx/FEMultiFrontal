#pragma once
// Diagnostic Linux serial phase profiler; no solver arithmetic changes.
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <array>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace mf::phase_trace {
enum Phase { Other, FrontPrepare, RowUnion, FrontZero, PositionMap, OriginalAssembly,
    ExtendAdd, FrontSetup, TrialAllocate, PanelExtract, PanelFactor, Threshold,
    FactorStore, ScalarPanel, PivotSearch, CacheRefresh, CacheApply, Bookkeeping,
    Schur, Contribution, ContributionCopy, ContributionMove, Finalize,
    Memory, Assembly, Elimination, TRSM, Count };
inline constexpr const char* names[] = {"other","front_prepare","row_union","front_zero",
    "position_map","original_assembly","extend_add","front_setup","panel_prepare",
    "panel_extract","panel_factor","threshold","factor_store","scalar_panel",
    "pivot_search","cache_refresh","cache_apply","bookkeeping","schur","contribution",
    "contribution_copy","contribution_move","finalize","memory","assembly","elimination","trsm"};
static_assert(sizeof(names)/sizeof(*names)==Count);
using Clock=std::chrono::steady_clock;
struct Event { uint32_t type; uint64_t config; const char* name; };
inline uint64_t cache(int id,int result) {
    return uint64_t(id)|(uint64_t(PERF_COUNT_HW_CACHE_OP_READ)<<8)|(uint64_t(result)<<16);
}
struct Snapshot { uint64_t nr,enabled,running,cycles,a,b; };
struct Bin { uint64_t intervals=0,cycles=0,a=0,b=0,enabled=0,running=0; };
struct Session;
inline thread_local Session* current=nullptr;
struct Session {
    const char* path=std::getenv("FEMF_PHASE_TRACE");
    bool detail=std::getenv("FEMF_PHASE_DETAIL")!=nullptr;
    const char* mode=std::getenv("FEMF_PHASE_EVENTS");
    int fd[3]={-1,-1,-1};
    Event events[3]{};
    Snapshot first{},last{},final{};
    Clock::time_point t0{},t1{};
    std::array<Bin,Count> bins{};
    explicit Session(int threads) {
        if(!path) return;
        if(threads!=1) throw std::runtime_error("Phase profiler requires threads=1");
        if(!mode) mode="compute";
        events[0]={PERF_TYPE_HARDWARE,PERF_COUNT_HW_CPU_CYCLES,"cycles"};
        if(std::strcmp(mode,"compute")==0) {
            events[1]={PERF_TYPE_HARDWARE,PERF_COUNT_HW_INSTRUCTIONS,"instructions"};
            events[2]={PERF_TYPE_RAW,0x0f03,"hardware_flops"};
        } else if(std::strcmp(mode,"cache")==0) {
            events[1]={PERF_TYPE_HARDWARE,PERF_COUNT_HW_CACHE_REFERENCES,"cache_references"};
            events[2]={PERF_TYPE_HARDWARE,PERF_COUNT_HW_CACHE_MISSES,"cache_misses"};
        } else if(std::strcmp(mode,"dtlb")==0) {
            events[1]={PERF_TYPE_HW_CACHE,cache(PERF_COUNT_HW_CACHE_DTLB,PERF_COUNT_HW_CACHE_RESULT_ACCESS),"dtlb_read_accesses"};
            events[2]={PERF_TYPE_HW_CACHE,cache(PERF_COUNT_HW_CACHE_DTLB,PERF_COUNT_HW_CACHE_RESULT_MISS),"dtlb_read_misses"};
        } else throw std::runtime_error("Unknown PMU event set");
        for(int i=0;i<3;++i) {
            perf_event_attr a{};
            a.size=sizeof(a); a.type=events[i].type; a.config=events[i].config;
            a.disabled=i==0; a.exclude_kernel=1; a.exclude_hv=1;
            a.read_format=PERF_FORMAT_GROUP|PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
            fd[i]=static_cast<int>(syscall(SYS_perf_event_open,&a,0,-1,i?fd[0]:-1,0));
            if(fd[i]<0) {
                std::string message=std::string("PMU_UNAVAILABLE ")+events[i].name+": "+std::strerror(errno);
                for(int f:fd) if(f>=0) close(f);
                throw std::runtime_error(message);
            }
        }
    }
    ~Session() {
        if(current==this) current=nullptr;
        for(int f:fd) if(f>=0) close(f);
    }
    Session(const Session&)=delete;
    Session& operator=(const Session&)=delete;
    Snapshot snap() const {
        Snapshot s{};
        if(read(fd[0],&s,sizeof(s))!=sizeof(s)||s.nr!=3)
            throw std::runtime_error("PMU group read failed");
        return s;
    }
    static void add(Bin& dst,Snapshot a,Snapshot b) {
        ++dst.intervals;
        dst.cycles+=b.cycles-a.cycles;
        dst.a+=b.a-a.a; dst.b+=b.b-a.b;
        dst.enabled+=b.enabled-a.enabled; dst.running+=b.running-a.running;
    }
    void start() {
        if(!path) return;
        if(ioctl(fd[0],PERF_EVENT_IOC_RESET,PERF_IOC_FLAG_GROUP)<0 ||
           ioctl(fd[0],PERF_EVENT_IOC_ENABLE,PERF_IOC_FLAG_GROUP)<0)
            throw std::runtime_error("PMU group enable failed");
        first=last=snap(); t0=Clock::now();
        if(detail) current=this;
    }
    void boundary(Phase p) {
        auto next=snap(); add(bins[p],last,next); last=next;
    }
    void stop() {
        if(!path) return;
        current=nullptr; t1=Clock::now(); final=snap();
        if(detail) add(bins[Other],last,final);
        if(ioctl(fd[0],PERF_EVENT_IOC_DISABLE,PERF_IOC_FLAG_GROUP)<0)
            throw std::runtime_error("PMU group disable failed");
    }
    void emit(int trial) const {
        if(!path) return;
        std::ofstream out(path,std::ios::app);
        if(!out) throw std::runtime_error("Cannot write phase profile");
        if(out.tellp()==0) out<<"trial,event_set,phase,intervals,cycles,"<<events[1].name<<','<<events[2].name<<",enabled_ns,running_ns,coverage,seconds\n";
        out<<std::setprecision(17);
        auto write=[&](const char* name,const Bin& b,double seconds) {
            // Keep raw counts and coverage. Do not mix scaled phase counts.
            out<<trial<<','<<mode<<','<<name<<','<<b.intervals<<','<<b.cycles<<','<<b.a<<','<<b.b<<','
               <<b.enabled<<','<<b.running<<','<<(b.enabled?double(b.running)/b.enabled:0.0)<<','<<seconds<<'\n';
        };
        Bin total{}; add(total,first,final);
        write("total",total,std::chrono::duration<double>(t1-t0).count());
        if(detail) for(int i=0;i<Count;++i) if(bins[i].intervals)
            write(names[i],bins[i],NAN);
    }
};
// Attribute work since the previous boundary to p. Intervals are disjoint.
// The cost of the boundary itself remains in the measurements.
inline void finish(Phase p) { if(current) current->boundary(p); }
}
