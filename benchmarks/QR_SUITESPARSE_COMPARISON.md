# FEMF vs SuiteSparseQR

This is an isolated benchmark; the normal FEMF build and its LLT/LDLT/QR
algorithms are unchanged. The experimental branch starts at QR V3
(`75432d5`), not the slower TPQRT experiment.

## Build on Warp9

Use the active Conda GCC and native optimization flags. The SuiteSparse
package is an optional dependency of the benchmark only. If its headers or
libraries are not present, install them in the chosen Conda environment
(e.g. `conda install -c conda-forge suitesparse`). No changes to the main
Makefile or solver link dependencies are needed.

```bash
make -f benchmarks/Makefile.spqr -B -j48 WITH_OPENMP=1 all spqr-bench \
    CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++" \
    CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -fopenmp"
ldd build/native-omp/spqr_bench
python benchmarks/compare_qr_spqr.py --threads 1 4 16 --repeat 3 \
    --csv qr-spqr-comparison.csv | tee qr-spqr-comparison.log
```

By default, the script tests the two existing constraints, tall least
squares, grid3d and random_general. Reuse the exact existing matrix files;
do not change their seed or scale. Use `--matrices ...` to select cases and
`--spqr-orderings default metis` for alternative fill-reducing orderings.
Specify `--spqr-modes reuse` for a shorter refactorization-only run.

## Timing contract

- Identical general CSC matrix, real FP64, and deterministic manufactured
  RHS as FEMF's QR driver. Input conversion and residual validation are
  outside factorization and solve timing. The default cases have full
  mathematical column rank. The runner verifies the reported rank and
  both binaries check the relative residual. Rank-deficient and wide
  minimum-norm problems require a separate benchmark.
- FEMF uses its own default nested dissection. SPQR uses its default
  ordering, with other choices exposed. These are end-to-end solver
  comparisons, not identical-fill dense-kernel experiments.
- SPQR `reuse`: use the expert symbolic/numeric interface, reusing one
  symbolic plan for all numeric trials, retaining implicit Q. It cannot
  exploit the singleton preprocessing available in its combined pathway.
  Measure symbolic and numeric wall time separately, plus solve
  (apply Q^T and triangular solve), corresponding to FEMF.
- SPQR `cold`: use the native combined factorization with singleton
  preprocessing allowed; free previous factors first. Measure combined
  wall time, plus library-reported symbolic/numeric subphase times.
  The combined wall time is authoritative for this mode, rather than
  adding the subphase medians. Reuse mode's combined metric is symbolic
  wall time plus median numeric wall time; it is an estimate of first
  factorization cost, not a fully cold FEMF trial.
- SPQR is called with `SPQR_NO_TOL`, and expert symbolic rank tolerance
  disabled, to match FEMF's policy of not dropping nonzero numerical
  directions. `spqr_bench --tol default` enables SPQR's normal tolerance
  for separate numerical-rank investigations.
- FEMF runs on one OpenMP team; SPQR uses the requested BLAS thread budget
  (OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, OMP_NUM_THREADS).
  Modern SuiteSparseQR removed TBB numerical tree tasks, so the benchmark
  leaves the historical task split disabled. Actual BLAS implementation
  and available hardware determine realized parallelism; the requested
  thread count is not proof of actual active threads. Record ldd output.
- SPQR reports its own work/front/storage statistics and CHOLMOD peak
  allocation. The latter is not directly comparable to FEMF's
  front/contribution-only workspace metric. R/H storage statistics may
  include structural padding and should not be confused with exact nnz.
- One CSV row per solver/matrix/thread/mode/ordering. The comparison ratio
  is SPQR divided by FEMF symbolic+factor time, so >1 means FEMF faster.
  The raw log contains all trials, structural metrics and residuals.
  Solve time is a separate median.

Reference interfaces: [SuiteSparseQR C API](https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/stable/SPQR/Include/SuiteSparseQR_C.h),
[expert factorization](https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/stable/SPQR/Source/SuiteSparseQR_expert.cpp),
[numeric task implementation](https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/stable/SPQR/Source/spqr_factorize.cpp).

## Isolate ordering

Optional `qr-ordering-bench` target. It builds the same FEMF symbolic
structure for the current ND ordering and for permutations obtained by
CHOLMOD's COLAMD, AMD and METIS on the column-intersection graph.
No changes to FEMF numerical factorization or the production solver.
For external orders, column permutation/copy is outside symbolic timing;
the ordering time includes constructing the CHOLMOD pattern. The ND
analysis includes its own ordering. All orders use FEMF's same
supernode and staircase rules. SPQR expert symbolic analysis with
`SPQR_ORDERING_FIXED`, no singleton preprocessing and no rank tolerance
sees exactly the same ordered columns, distinguishing ordering from
front construction and representation. Its reported work/storage
statistics and FEMF's structural bounds have different counting
conventions; compare as diagnostics, not exact operation counts.

```bash
make -f benchmarks/Makefile.spqr WITH_OPENMP=1 qr-ordering-bench
for matrix in constraints_local constraints_distributed least_squares_tall grid3d_block random_general; do
    for order in nd colamd amd metis; do
        echo "MATRIX=$matrix ORDER=$order"
        ./build/native-omp/qr_ordering_bench "benchmark/qr_matrices/$matrix.mtx" --ordering "$order"
    done
done
```

By default this is symbolic only. `--numeric --repeat 3` additionally
factors the ordered matrix with both implementations and checks the
same manufactured RHS, computed rank and residual. Use one thread
(BLAS thread budget set to 1) to isolate numerical costs. An unavailable
METIS implementation reports an error instead of silently substituting
another ordering. External ordering is a benchmark dependency only.
