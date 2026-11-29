# Synthetic LDLT kernel lab

Branch-only experiment. No input matrix, ordering, factorization, or memory
arena is required. The executable verifies every candidate before timing;
Schur and rectangular updates use a scalar numerical tolerance and all
transfers/gathers require exact equality, including untouched guards.

```sh
make -j8 WITH_OPENMP=0 microbench \
  CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic"
taskset -c 0 build/native/ldlt_kernels --op all --dim 512 --rank 32 --tile 32
```

20 experimental configurations per operation, plus reference paths:

- schur: five AVX2 register shapes (2x8, 4x4, 4x8, 6x8, 4x12), direct
  or packed input panels, tile row/column order; production packed and
  tiled Schur kernels are timed directly.
- copy and extend-add: five maximum logical group widths (4,8,16,32,64),
  row/column group ordering, scalar or contiguous-run transfer. Production
  tile transfer is timed directly. Packed reference models the actual
  packed bulk-copy or segmented extend-add path.
- panel-gather: five blocking sizes, row/column traversal, precomputed or
  direct offsets; packed/tiled reference loops model signed-batch import.
- cache-update and batch-update: five register shapes, row/column traversal
  and direct vs row-block-packed A. These are isolated rectangular update
  models, not the complete production cache or signed-batch routines.
  Cache has 8 rows; batch has up to 63 columns. Rank capped at 64 or 16
  respectively, regardless of requested rank.

The benchmark uses randomized interleaved candidate order, CPU time,
median/MAD, and warm destination buffers (reset outside timed region).
Packing and transfer planning inside the candidate are timed. Allocation
and whole-buffer reset for the destination are outside timing. Reported
logical GB/s counts read/write payload rather than physical memory traffic.
CSV output ranks each operation separately and reports speedup vs its first
reference. Do not compare speedups between different operations. All
experimental implementations live in this executable; nothing switches
the solver to a winner automatically.

Suggested first sweep: 128/512/1536 dimensions; tiles 16/32/64; ranks 8/32/63;
contiguous and holes layouts, inherited origin 19 plus origin 0. Start with
a smaller sweep before measuring the full Cartesian product. The synthetic
rectangular tests do not model holes. Allocation, front zeroing, original
sparse assembly, pivot acceptance, and the complete solver remain covered by
end-to-end profiling; no artificial 20-way variants of those are included.

## Hole-tolerant Schur sweep

Use --op schur-holes to compare the packed and tiled production references
with six new kernels only: mask-4x4, mask-4x8, blend-4x8, dense-scratch,
compact-scratch, adaptive-75. Masked variants zero-fill missing input
coefficients and preserve inactive output entries through masked stores or
blends. Scratch variants either compute the whole physical tile or compact
the active indices. The adaptive variant chooses compact scratch below 75%
occupancy in either tile (packing overhead is included). The new tail layout
models a long eliminated prefix and some holes near the pivot region.
These experiments are not wired into the production solver.

FEMF_LDLT_TRACE_SCHUR=1 on a serial mfsolve run writes one SCHUR_TRACE row
per nonempty flush to stderr: owner,width,origin,rank,active,first,last,runs,
internal_holes,tile,wall_s. Trace I/O is outside the individual Schur timer,
but the total factorization time is not comparable to an untraced run.

## Compiler-isolation experiment

The production tiled Schur implementation in src/ldlt_tiled_front.cpp is
restored byte-for-byte to c5c6ad7. Tile transfers are compiled separately in
src/ldlt_tile_transfer.cpp. The six experimental hole kernels are moved to
benchmarks/ldlt_holes.cpp and linked only into ldlt_kernels, not mfsolve.
No mathematical changes or dispatch changes are made. This isolates possible
compiler inlining/register-allocation changes caused by adding unrelated
instantiations. Compare clean builds with identical flags; link layout and
runtime CPU effects are still possible confounders. The microbenchmark
still times both production references and all six experimental variants.

## Real shape replay

FEMF_LDLT_TRACE_PATTERN=1 adds SCHUR_PATTERN records for each serial nonempty
flush: owner,width,origin,allocated_stride,rank,active_count,wall_s, and
semicolon-separated inclusive active-index runs. The existing summary
records remain unchanged. benchmarks/schur_replay.py selects the three
most expensive distinct eligible shapes in each of six strata (active
size <=1024, <=2048, >2048, crossed with internal holes or contiguous).
It reproduces physical origin, allocated extent, panel pitch, rank and
exact active IDs. The values of C/L/R are synthetic, buffers warm, not
captured numerical coefficients or full solver cache state. Replay times
four variants (packed, tiled, mask-4x4, blend-4x8), all validated. Selection
is deliberately biased toward expensive calls, not a weighted sample.
Neither production Schur source file nor solver dispatch is modified.

## Full off-diagonal tile experiment

Use `python3 benchmarks/schur_replay.py schur_patterns.csv --family full --tiles 16`.
Six isolated variants specialize complete off-diagonal 16x16 tiles using
explicit AVX2 accumulators: 4x8, 4x8 unroll 2/4, 4x8 fixed rank 63/48,
8x4 and 2x16. Each variant is a separate translation unit with a shared
benchmark-only copy of the original production algorithm as its fallback.
Incomplete and diagonal tiles retain the original indexed kernel. The
full path keeps original rank order and checks all output lanes for
nonfinite results. The fixed-rank variant falls back to runtime rank for
other ranks. GCC unroll pragmas are conditional. The original solver
and production kernel object are unchanged. Compare against both production
references, with packing and plan overhead included. The benchmark uses
synthetic coefficients and warm destinations, not full factorization timing.
