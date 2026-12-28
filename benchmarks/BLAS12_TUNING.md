# BLAS 1/2 tuning experiment

Baseline: merged PR #67 (a9752662). This branch adds only benchmark files;
the solver and its dispatch are unchanged. Each `baseline` calls the actual
production kernel. Alternatives are templates in `blas12_variants.h`.

| Kernel | Alternatives (excluding baseline) |
| --- | ---: |
| axpy | 8 |
| axpy_indexed | 8 |
| axpy_active | 8 |
| dot_indexed | 9 |
| amax | 8 |
| gemv | 9 |
| ger | 8 |
| spr | 8 |
| trsv_panel | 8 (same variants for separate diagonal and RHS overload) |

## Run on warp9

From the repository root, with the normal compiler environment active:

```bash
mkdir -p build/bench
g++ -O3 -march=native -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -Isrc \
    benchmarks/blas12_bench.cpp src/kernel/blas2/trsv_panel.cpp \
    -o build/bench/blas12_bench

# Pick one of the CPUs permitted by the current job. Change it if busy.
cpu=$(awk '/Cpus_allowed_list/ {split($2,a,/[,-]/); print a[1]}' /proc/self/status)
set -o pipefail
{
    lscpu | sed 's/^/# /'
    echo "# pinned_cpu=$cpu"
    echo "# git=$(git rev-parse HEAD)"
    taskset -c "$cpu" build/bench/blas12_bench --repeats 7 --ms 1
} | tee blas12-warp9.csv
```

Upload the entire CSV, including the comment lines. `--quick` selects a
smaller sweep; `--op gemv` selects operations by substring; `--validate-only`
does only the correctness sweep. All are optional. A full run may take a few
minutes depending on CPU load. Avoid running multiple benchmarks on the same
physical core at once. The compile command intentionally matches the normal
native build flags and does **not** enable fast-math (would invalidate finite
checks). If AVX2/FMA is unavailable, the SIMD candidates fall back to scalar
code and should not be interpreted as SIMD measurements.

## What is measured

- FP64, single-thread, deterministic inputs, distinct nonaliasing arrays.
- Sizes include tiny fronts and odd tails, through 262144 for BLAS1,
  4096 for GEMV/TRSV, 1024 for GER and 2048 for SPR.
- Sorted unique IDs: dense, a hole every 13 entries, an omitted entry every
  three, and randomly retained ~20% of the index space.
- GEMV with variable rank and both contiguous and genuinely strided x
  (front-width stride, as in blocked LDLT); GER includes narrow row panels;
  SPR tests packed origins 0 and 7; both TRSV overloads with widths up to 8.
- Fresh output for every invocation: a small pool is restored outside the
  timed region. The same indirect call site and compiler barrier are used
  for all candidates. Timing is warm-cache oriented, not a cold DRAM test.
- Each sample accumulates measured blocks until the requested duration;
  alternatives are measured in rotated order. Median and minimum ns/call
  are printed, with speedup = baseline median / candidate median.
- Correctness is checked before timing against plain reference loops
  (long-double reduction for DOT), including inactive entries, tails and
  NaN/Inf rejection for AXPy-active, GEMV and GER; AMAX preserves NaN-ignore
  behavior. The maximum absolute error scaled by max(1, abs(reference))
  must be <= 1e-10. No failing candidate is timed. Process exits nonzero
  on any failure. A passing check is not a bit-identical guarantee: FMA and
  reductions may change rounding. Failure-path partial writes may differ.

CSV columns: operation, n, k, layout, active, stride, variant, median_ns,
min_ns, speedup, max_scaled_error, status. For GER k is row count and active
is column count; for GEMV stride is x stride; for SPR stride is packed origin;
for TRSV n is the active row count and k the panel width. Other n values
describe the full physical index range, not necessarily the active count.

Use these results for screening, not to choose one universal winner:
small kernels may be dominated by call/timer overhead; larger matrices
show different cache behavior; real solver call distributions matter.
After selecting candidates, port them into the production kernel, run
the solver regression suite and benchmark full factorization/solve workloads.
