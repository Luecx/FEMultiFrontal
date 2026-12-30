# SuiteSparse Matrix Collection benchmark

Benchmark-only infrastructure based on QR experiment `32db39c`; no
changes to any solver, ordering implementation, numerical tolerance or
normal build dependencies. Python 3 standard library only. Linux runner.

The CSV manifests are **versioned** and cumulative:
 
| Set | QR | LLT | LDLT |
| --- | ---: | ---: | ---: |
| quick | 5 | 5 | 5 |
| dev | 20 | 20 | 20 |
| extended | 100 | 80 | 100 |
| full | 1167 | 80 | 422 |

The source is the [SuiteSparse Matrix Collection](https://sparse.tamu.edu/),
`https://sparse.tamu.edu/files/ssstats.csv` (2904 records, index date
31-Oct-2023 18:12:37, retrieved 2026-12-30, SHA256
9bc797ab989331afbc9e0e51236d9145c2ac7f76c0913e9677ae07c4913a2aad). Eligibility: real (including
integer/binary), 500–100000 rows, 500–20000 columns, 5000–1000000 catalog
nonzeros. LLT additionally requires exact numerical symmetry and positive
definite metadata; LDLT requires numerical symmetry and not positive
definite (this also includes singular/semidefinite matrices, not proof
of indefiniteness). QR accepts all eligible shapes. Quick/dev QR matrices
were chosen from LP constraints, tall least squares, rank-deficient
matrices, simulation and structural cases. Remaining cases are
deterministically round-robin sampled across shape, application and
logarithmic nnz bins, with within-bin SHA256 of group/name as the ordering.
All selection results are committed, so later runs never resample. The
full manifest contains all metadata-eligible candidates, not a promise
that all will pass runtime, rank, format and memory checks.
 
## Warp9

From the repository root:

```bash
git fetch origin
git checkout benchmark/suitesparse
git pull --ff-only
make -B -j48 WITH_OPENMP=1 all check \
    CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++" \
    CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -fopenmp"
python benchmarks/benchmark_suitesparse.py --solver qr --set quick \
    --threads 1 16 --repeat 3 --output benchmark/results/qr-quick
python benchmarks/analyze_suitesparse.py benchmark/results/qr-quick/results.csv
```

Change `--set dev` for 20 cases, `--solver llt` or `--solver ldlt` for
the symmetric solvers. `--matrix HB/well1850` selects individual cases
from the chosen solver's complete manifest (repeatable); `--list` lists
the resolved cases without I/O. Use a new `--output` directory per run
(existing directories are rejected to protect previous results).
Defaults for QR: ND, COLAMD, ND-CCOLAMD and refined ND-CCOLAMD; supernode
96, hybrid leaf 128. LLT and LDLT keep their normal ND solver defaults.

Download one time only (shared among all solvers):
```bash
python benchmarks/benchmark_suitesparse.py --solver qr --set dev --download-only
```
Cache defaults to `benchmark/suitesparse/<group>/<name>.mtx`, override
with `--cache /path/to/cache`. `--offline` prohibits downloads.
Official Matrix Market archives are requested sequentially, following
redirects from the collection; only the named regular matrix member
is copied, atomically. No archive extraction of arbitrary paths.
Real decimal values are preserved verbatim; integer/pattern representations
are converted to exact FP64 integer/unit values. Complex, array, skew
or other unsupported formats produce explicit errors, not silently
modified matrices. Data are never added to Git. Record source matrix
checksums in results. Cite Davis and Hu, ACM TOMS 38(1), DOI
10.1145/2049662.2049663 when publishing.

## Optional SuiteSparseQR reference

The reference executable is taken from the previous `bench/qr-suitesparse`
experiment. It links matrix I/O only, not the vendored ordering functions.
If SuiteSparse headers/libraries are already installed in Conda:

```bash
make -f benchmarks/Makefile.spqr -j48 WITH_OPENMP=1 spqr-bench \
    CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++" \
    CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -fopenmp"
ldd build/native-omp/spqr_bench
python benchmarks/benchmark_suitesparse.py --solver qr --set quick \
    --threads 1 16 --repeat 3 --spqr build/native-omp/spqr_bench \
    --output benchmark/results/qr-quick-spqr
python benchmarks/analyze_suitesparse.py benchmark/results/qr-quick-spqr/results.csv
```

SPQR uses default ordering and symbolic reuse, default numerical rank
tolerance (override `--spqr-tol none` for the no-dropping experiment).
FEMF's rank policy is unchanged. Rank estimates and residuals are
recorded; a timing on different ranks is not an equivalent numerical
comparison. Both use a manufactured consistent RHS, a basic solution
(not necessarily minimum norm for wide/rank-deficient problems).
The test checks residual, not independent numerical rank or orthogonality.
Actual Q/R storage and allocation statistics use solver-specific definitions.

## Numerical QR verification

On the rank-revealing QR experiment, add `--verify-qr` to record
decomposition and orthogonality probe errors, actual numerical front sizes,
delayed columns and the full computed factorization rank separately from
solve rank. See [QR_NUMERICAL_ROBUSTNESS.md](QR_NUMERICAL_ROBUSTNESS.md).
The symbolic bounds do not include delayed numeric columns.

## Limits and outputs

Each FEMF ordering is first screened with `--analyze-only` for estimated
structural FLOPs (max 150 GFLOP, adjustable). This is an upper/work proxy,
not actual numeric time or a global size guarantee. SPQR runs only when
at least one FEMF ordering is eligible, and is bounded by the same
time/memory policy but not a SPQR-specific flop estimate. Default
timeout is 30 s for analysis, 30 s times repeat for the entire numeric
process (not a hard per-trial timeout); default process virtual address
space limit 12 GiB. Exceptions, skips, timeouts, failures, and nonfinite
or excessive residuals are recorded rather than abort the entire suite.
The runner is sequential and does not compete multiple tests.
 
Outputs: resolved manifest, configuration (including git commit), a
flushed CSV and JSONL row for each configuration, and raw per-case logs.
Symbolic/ordering preparation, median factor and solve times, first-use
estimate (symbolic/ordering + median factor + median solve), structural
flops, residual, ranks, R/H counts and work/span where available.
Preflight and data download do not count toward measured solver phases.

The analyzer uses matched successful cases and reports failure/skip
coverage and rank differences alongside geometric mean speedups relative
to ND. Ratios exclude unequal reported ranks and known catalog rank
mismatches (catalog ranks use a numerical criterion; they are not proofs
of exact rank). Comparing geometric means across different coverage is not valid;
review skipped cases and rank disagreements or restrict to the same set.

### Matched rank-tolerance experiment (QR only)

On the rank-revealing branch, use the same normalized Matrix Market input,
manufactured RHS, and **identical absolute FP64 threshold** for FEMF and
SPQR:

```bash
python benchmarks/benchmark_suitesparse.py --solver qr --set quick \
  --orderings colamd nd-ccolamd-refined --threads 1 16 --repeat 3 \
  --verify-qr --spqr build/native-omp/spqr_bench \
  --spqr-orderings colamd default --spqr-tol same default \
  --output benchmark/results/qr-matched-rank
python benchmarks/analyze_suitesparse.py benchmark/results/qr-matched-rank/results.csv \
  --baseline spqr-colamd-same --require-same-tolerance --allow-catalog-mismatch --rank-report
```

The runner obtains the actual FEMF cutoff from its numeric diagnostics
(17 significant digits), checks consistency across repetitions/orderings,
and passes that binary64 value to the reference via `--tol ABSOLUTE`.
It never substitutes a default for a missing or inconsistent cutoff.
`same` and `default` reference policies have distinct result labels.
SPQR's native default policy does not report an explicit matched cutoff.
Ordering names describe algorithms, not guaranteed identical permutations.
For sensitivity tests, rerun with e.g. `--rank-tolerance 1e-12` and
`--rank-tolerance 1e-10` in different output directories. These are relative
FEMF thresholds; SPQR receives the corresponding absolute value.
No per-matrix fitting to the catalog rank is intended.

Equal cutoffs need not produce equal ranks: the pivot sequences and rank
criteria differ. Equal ranks also do not certify the same numerical
subspace. SPQR can discard tiny directions at its tolerance while FEMF
retains a complete residual factor; timing comparisons reflect these
different factorization semantics. The benchmark is diagnostic, not a
proof of equivalent rank-revealing quality. Residual failures remain
marked as failures and excluded from timing ratios.
