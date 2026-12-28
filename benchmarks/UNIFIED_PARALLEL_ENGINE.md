# Shared parallel symmetric solver

This branch consolidates MT-02 (shared normalized-panel row indices), MT-03
(parallel factor packing) and MT-04 (move contiguous contribution tails and
inherit matching child buffers). MT-05 and MT-06 are deliberately excluded.

## Architecture

- `multifrontal_engine.h` owns the shared symbolic front grouping, subtree
  traversal, OpenMP team and packed contribution storage. LLT preserves static
  CSC columns; LDLT preserves dynamic pivot blocks and delayed variables.
- `solve_plan.h` partitions the forest into independent subtrees and a common
  separator. Work is weighted by stored factor coefficients rather than DOF
  count. Multiple roots and high-degree branch points are bucketed into at
  most the requested number of workers.
- `solve_engine.h` executes the plan using private forward accumulators,
  deterministic separator reduction and independent backward gathers.
- LLT uses the symbolic postorder and existing grouped forward kernels.
  LDLT records the actual consuming front for each complete pivot block,
  then verifies that every stored dependency targets a later pivot in the
  same bucket or the separator. Overlapping row suffixes are checked once.
  A deflated variable has no pivot and remains zero in backward substitution.
  An invalid or unprofitable cut falls back to the existing serial kernels.
- The plan is prepared once per numerical factorization and reused for all
  RHSs. Changing the thread count after factorization falls back to serial
  substitution until a new plan is prepared. LDLT's independent original
  operator residual gate remains in place for singular/incompatible loads.
- LU is unchanged; its distinct row/column dependency plan is future work.

Both numerical factorization policies continue using the shared traversal,
but their assembly layouts and pivot mathematics deliberately remain distinct.

## Validation

`make -j8 all check` and `make -j8 WITH_OPENMP=1 all check` build and run the
existing suites plus tests/parallel_solve.cpp. The latter constructs four dense
branches (with and without a shared separator), a delayed 2x2 saddle pivot
at the separator and a rank-deficient Laplacian. It requires the parallel plan
to activate, compares repeated RHS solutions with serial substitution of the
same factors, checks independent residuals, and rejects incompatible loads.

The CLI reports `solve_tasks` (0 means serial path). The paired benchmark
`benchmarks/compare_parallel_engine.py` compares exact OpenMP builds on the
existing FEMaster binary cache, logs every trial and checks rank/inertia and
residual. Its default matrix set is the A/K exports; request SPD mode only on
known positive definite matrices. CPU pinning is not an exclusive reservation.
LLT solve timing excludes the outer CLI residual check, LDLT includes its
internal residual gate, so compare like modes for measured speedups.

No new production runtime tuning flags are needed. Performance results from
the MT experiments do not establish the performance of this refactoring;
re-run paired tests before merge.
