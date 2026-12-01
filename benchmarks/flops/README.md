# FP64 throughput benchmark

On Linux x86-64 with AVX2/FMA, build with:

```sh
make -j8 WITH_OPENMP=0 flops CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20"
taskset -c 0 build/native/benchmarks/flops --quick --repeat 5 > flops_quick.csv
taskset -c 0 build/native/benchmarks/flops --repeat 5 > flops_full.csv
```

The default theoretical limit is 16 FP64 FLOP/core-cycle (two 256-bit FMA operations per cycle on Zen 3); override with --peak for other CPUs. The register loop has exactly twelve independent 256-bit FMA instructions per iteration. The useful work of a lower triangular rank-k update on m active indices is k*m*(m+1). This convention excludes extra arithmetic in checks, sign handling and packing. Indexed holes use the actual active dimension rather than the physical dimension.

Each reported rate is the median of per-sample rates; each count and time is also reported as a median independently. Timing includes production packing and checks but not initialization, validation or warm-up. It measures repeated warm-workspace updates, not cold whole-solver assembly. No BLAS dependency.

Core cycles are measured per thread with perf_event_open, excluding kernel and hypervisor time. Effective GHz is user core cycles divided by elapsed wall time, so preemption can reduce it. Counts with less than 98% PMU running/enabled coverage are discarded. If permissions prevent access, cycle-derived columns are NaN; wall-time GFLOP/s remains available. No estimated frequency or invariant TSC is substituted.

Optional --raw-fp CONFIG accepts a Linux raw PMU event encoding (verify with perf list and the processor documentation). The hardware_fp_events field is the raw event count, NOT assumed to be FP64 FLOPs. Compare hw_events_per_flop against the register loop before interpreting any hardware counts. Different events may count instructions, lanes or operations, and include other floating point work. Do not select an arbitrary event encoding.

To inspect access:

```sh
cat /proc/sys/kernel/perf_event_paranoid
perf list | grep -Ei 'flop|fp_ret|cycles|aperf|mperf'
taskset -c 0 perf stat -e cycles,instructions -- build/native/benchmarks/flops --quick --repeat 1
```

External perf stat measures the whole process, including setup; the CSV uses scoped counters. The benchmark changes no production code.
