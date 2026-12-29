# BLAS 1/2 kernel selection (warp9)

The experimental implementations live on [benchmark/blas12-warp9](https://github.com/Luecx/FEMultiFrontal/tree/benchmark/blas12-warp9) (based on PR #67). This production change keeps the selected kernels small and does not add runtime ISA detection or an external BLAS dependency.

## Measurement

AMD EPYC 7713 (Zen 3), GCC 14.4.0, FP64, `-O3 -march=native`, AVX2/FMA, pinned CPU 0. Seven repetitions of at least 1 ms measured time per variant, with fresh output buffers outside the timed interval. The completed CSV contained 12,630 timing rows, 1,393 validation cases, zero failures, and maximum scaled error 6.17e-14.

The following geometric mean speedups refer to the **experimental alternatives**, calculated over the specified subsets of the CSV. Cases with zero active entries and GEMV rank zero are excluded from these comparisons. The integrated kernels have different dispatch and are not yet benchmarked on warp9.

| Kernel | Experimental candidate | Subset | Cases | Geomean | Worst |
| --- | --- | --- | ---: | ---: | ---: |
| DOT indexed | scalarload8 | active >= 16 | 46 | 1.59x | 1.13x |
| AMAX | scalarload4 | active >= 8 | 58 | 1.19x | 1.02x |
| GER | tile_rows4 | rows >= 4, columns >= 4 | 59 | 1.36x | 1.04x |
| GEMV | hole_scalarload | many/random holes, active >= 8, rank > 0 | 125 | 1.64x | 1.34x |
| AXPY active | scalar_checked | many/random holes, active >= 8 | 27 | 1.65x | 1.24x |
| SPR | tile_rows8 | n >= 1024 | 4 | 1.13x | 1.09x |

The same conclusions follow from minimum-time comparisons. The experiment is single-threaded and mostly warm-cache. The measured kernel speedups are not whole-solver speedups.

## Production choices

- DOT indexed: scalar for short columns, two independent scalar accumulators for 8–15 entries, and eight entries per iteration using scalar indexed loads into two AVX2 accumulators from 16 entries.
- AMAX: two scalar accumulators for short lists and four scalar indexed loads followed by SIMD maximum for larger lists. NaN remains ignored and infinity remains a valid maximum.
- GER: reuse the source vector across four rows when there are at least four columns and four rows; check every result.
- GEMV: retain the existing contiguous register tiles (32/16/8/4 entries), use a four-entry indexed tile for holes in sparse active lists, preserve the per-entry pivot order and final finite check.
- AXPY active: four consecutive vector updates at a time for entirely contiguous lists and a scalar checked path for sparse lists.
- Sparse selection for GEMV / AXPY active uses a constant-time endpoint density heuristic: approximately below 75% occupancy and at least eight indices. Clustered holes may behave differently, so this dispatch requires end-to-end validation on representative fronts.
- AXPY: annotate nonoverlap, as required by the production SPR caller; no extra hand-written SIMD.
- SPR: retain simple row updates below 1024 rows, reuse x across eight rows for larger packed triangles. The threshold is provisional (only four measured cases at and above it).
- AXPY indexed and TRSV panel: unchanged; no robust universal winner justified adding complexity.
- AVX2/FMA guards retain the portable build. FMA and reduction order may change rounding; a bitwise-identical factorization is not promised.

## Follow-up measurement

Benchmark the production branch on warp9 using representative whole-solver models, including LU, LLT and blocked LDLT, with the same compiler flags and thread counts as main. Rerun the microbenchmarks if needed by taking the unchanged benchmark source/header from the experimental branch and compiling it against the current production `src/`: its `baseline` rows will then measure these integrated kernels. Compare those rows against the original CSV baseline for each matching case. The experimental candidates themselves need not be shipped in production.
