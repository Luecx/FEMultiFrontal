# Rectangular multifrontal QR

FEMF now supports real, general sparse matrices of shape m × n with
independent row and column dimensions. Its new numerical path is direct
Householder QR, not Cholesky of the normal equations. No numerical values
are dropped because of magnitude, and no diagonal shifts are introduced.

## C++ interface

```cpp
#include "factor.h"

auto a = mf::GeneralMatrix::read("rectangular.mtx");
mf::QROptions options;
options.threads = 4;
options.ordering = mf::QROrdering::NestedDissection;
const auto symbolic = mf::QRSymbolic::analyze(a, options);
mf::Factor factor;
factor.factorize(a, symbolic, options);

// b has a.rows() entries. x has a.n entries, in original column order.
auto x = factor.solve(b);
auto r = factor.qr().R();        // m × n, in permuted columns
auto qtb = factor.qr().apply_QT(b);
auto b_again = factor.qr().apply_Q(qtb);

// Optional preparation, reused for any number of minimum-norm solves:
factor.qr().prepare_minimum_norm();
auto x_min = factor.qr().solve_minimum_norm(b);
```

The same symbolic plan can be reused with changed values and exactly the
same CSC pattern. The plan must outlive the factor. `symbolic.order[j]`
is the original column index of ordered column j. The invariant is
`A P = Q R`; Q is a full m × m implicit orthogonal operator.
`apply_Q` and `apply_QT` also accept a column-major array of m × nrhs
entries and an explicit `nrhs`.

For full column rank, the basic solve returns the unique least-squares
solution. For underdetermined or structurally/exactly rank-deficient
systems it sets free ordered coordinates to zero. The minimum-norm path
performs a second sparse QR of the transpose of the active R rows, not
normal equations, then reuses that factor for subsequent RHS.

### Rank semantics

Column order is fixed structurally; this is not global column-pivoted QR
or an SVD. All computed nonzero pivots are retained, including tiny
pivots. Exact zero active columns consume no pivot row. `rank()` reports
the computed number of pivots; `estimated_rank()` reports the number
whose magnitude is greater than `rank_tolerance * max_pivot`.
The tolerance never changes the actual factorization or solve.
A mathematically dependent column may have a nonzero FP64 residual;
therefore the computed rank is not a guaranteed numerical rank, and the
minimum-norm result is with respect to the retained computed rank.
Ill-conditioned systems can require a rank-revealing method; no
regularized or truncated solution is silently returned.

## Implementation

- Column CSC input and row incidence CSR; implicit column-intersection
  nested dissection (BFS separators, degree ordering of leaves).
- Elimination tree computed from incidence and ancestor links; no
  explicit column-intersection graph or A^T A matrix is constructed.
- Symbolic row ownership, structural R suffix unions, exact and relaxed
  supernodes, separator maps, staircase simulation and work estimates.
  Suffixes are consumed online; pure unary scalar links move the sorted
  suffix and advance its start instead of copying the same fill repeatedly.
- Each front stacks original rows and child contribution rows. It
  processes the pivot prefix with scaled Householder reflectors;
  compact WY panels update trailing columns. Staircases restrict
  reflector lengths. Tall child updates are compressed exactly by
  additional Householder transformations; short updates are forwarded
  unchanged, avoiding repeated factorization of already short updates.
- R rows are allocated in an aligned arena. Contributions store
  ragged columns and release their storage as soon as the parent
  consumes them. All nontrivial Householder tails and row-slot
  permutations needed to apply full Q are retained.
- One OpenMP team runs independent subtrees and large WY column tiles;
  forward and reverse Q applications use the same tree scheduler.

The symmetry-based LLT/LDLT and square LU paths keep their existing API.
Square FEMF binary files remain v1; rectangular files use v2 with
separate row/column counts. Use `--matrix-type general` for conversion.

## Warp9: build, test and benchmark

```bash
make -j48 WITH_OPENMP=1 all check

export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
MATRIX=/absolute/path/to/stiffness.mtx
./build/native-omp/mfsolve "$MATRIX" --convert /tmp/femf-qr-matrix.femf --matrix-type general
MATRIX=/tmp/femf-qr-matrix.femf

# Analyze fill and work without numerical factorization.
./build/native-omp/mfsolve "$MATRIX" --factorization qr --analyze-only

for t in 1 4 8 16 32 48; do
    /usr/bin/time -v ./build/native-omp/mfsolve "$MATRIX" \
      --factorization qr --threads "$t" --repeat 3 \
      --ordering nd --block-size 32 --supernode-size 96
done 2>&1 | tee qr-warp9.log
```

For a symmetric positive-definite stiffness matrix, run LLT on the
*original* Matrix Market file (or a symmetric-format binary) separately:

```bash
./build/native-omp/mfsolve /absolute/path/to/stiffness.mtx \
  --matrix-type spd --threads 48 --repeat 3
```

The QR output includes load/symbolic/factor/solve time, structural work
estimate, computed rank, stored R/reflector entries, residual and peak
simultaneously live dense-front/contribution memory (not total RSS or
all kernel scratch space). The manufactured RHS is consistent; the
regression test also checks inconsistent least squares and full Q.
Use `--minimum-norm` for the extra setup and solve measurements.

These commands establish actual performance on Warp9; no speedup over
LLT, LDLT or another sparse QR solver is asserted without those results.

## QR tuning round 1 (after Warp9 baseline V1)

Reproduce the matrix suite with NumPy and SciPy (default seed and scale):

```bash
python benchmarks/generate_qr_matrices.py --out benchmark/qr_matrices
```

The generated manifest contains known mathematical rank and SHA-256 checksums.
Do not regenerate or change the scale/seed for a comparison against V1.

Warp9 baseline V1 medians (seconds; commit 04db657, 3 repeats):

| Matrix | 1 thread | 4 threads | 16 threads |
|---|---:|---:|---:|
| grid3d_block | 7.63345929 | 2.43731601 | 1.54933547 |
| random_general | 9.69358386 | 4.29491505 | 2.76958208 |
| disconnected | 1.86258130 | 0.509973112 | 0.216062392 |
| grid2d_block | 0.249864899 | 0.086089189 | 0.058461462 |
| least_squares_tall | 1.13736915 | 0.410529589 | 0.255762505 |
| constraints_local | 0.194843730 | 0.068592013 | 0.042197291 |
| constraints_distributed | 0.185926036 | 0.169017874 | 0.163983873 |

The optimization batch preserves the existing ordering and symbolic factor
patterns. It includes QR-only scheduler thresholds, adaptive column tiles,
four-RHS / two-reflector dot-product tiles and eight-row WY updates, scaled
Householder reciprocal fast path with extreme-value fallback, front-owned
panel scratch reuse, staircase-only initialization/checking, contiguous
contribution transfers, and linear-time symbolic entry assembly. LLT/LDLT/LU
continue to instantiate the original scheduler limits (256 fronts / 20 million
work estimate); none of their numerical kernels or grouping choices is changed.

Rerun the same suite with the same compiler, thread placement, block and
supernode sizes as V1:

```bash
make -B -j48 WITH_OPENMP=1 all check \
    CXX=x86_64-conda-linux-gnu-c++ \
    CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -fopenmp"
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
for matrix in grid3d_block random_general disconnected grid2d_block \
              least_squares_tall constraints_local constraints_distributed; do
    for t in 1 4 16; do
        echo "MATRIX=$matrix THREADS=$t"
        ./build/native-omp/mfsolve "benchmark/qr_matrices/$matrix.mtx" \
            --factorization qr --threads "$t" --repeat 3
    done
done | tee qr-baseline-v2.log
```

For separate diagnostic runs add `--profile-qr`. The output is a **sum of
front-local elapsed times**, not a partition of wall time for parallel runs:
assembly, pivot panels (including WY), contribution compression, and export.
Use only unprofiled runs to compare performance against V1.

The fixed-order basic solve and rank semantics are unchanged. The wide case
should use `--minimum-norm`; the dependent case's mathematically known rank
is included for diagnostics, not the primary timing suite.

## QR tuning round 2 (V3)

Changes confined to QR: column-tiled parallel initialization/assembly,
cache-blocked parallel R export, parallel contribution/reflector export
and finite-value checks, exact support-aware triangular/staircase WY
contractions, packed eight-row AVX2 update panels, bounded dense-buffer
inheritance across compatible unary fronts, streaming symbolic suffixes,
and adaptive panel widths (8/16/requested upper bound). The staircase
compression remains orthogonal Householder QR, not an approximate or
rank-truncated compression. This is a support-aware WY specialization,
not a separate LAPACK TPQRT implementation.

The inherited storage retains its leading dimension and offset; transfers
are limited to exact separator matches with no original parent rows and
a bounded backing allocation. The `inherited_fronts` counter indicates
how often the path runs. Peak workspace accounts for the retained backing
storage, not just its active submatrix. `--fixed-panel-size` disables the
adaptive width only; the other V3 optimizations remain on.

Warp9 baseline V2 medians (seconds, 3 repeats; same generated matrices):

| Matrix | 1 thread | 4 threads | 16 threads |
|---|---:|---:|---:|
| grid3d_block | 4.84399842 | 1.78088509 | 1.21792070 |
| random_general | 5.72544618 | 3.33188719 | 2.10119167 |
| disconnected | 1.17432750 | 0.34193731 | 0.169723834 |
| grid2d_block | 0.162732487 | 0.074769349 | 0.04391378 |
| least_squares_tall | 0.731154763 | 0.249440429 | 0.127960794 |
| constraints_local | 0.146069789 | 0.037777643 | 0.015896316 |
| constraints_distributed | 0.131440242 | 0.043392734 | 0.020430721 |

Build and run the same loop above, writing `qr-baseline-v3.log`.
Run separate `--profile-qr --repeat 1` diagnostics on the two large
square matrices and the two constraint matrices for 1 and 16 threads.
The unchanged baseline and the fixed-width option allow us to identify
whether an optimization regresses a particular shape. A comparison
with SuiteSparseQR requires a separate matched benchmark.

## Isolated compression experiment (V4)

`--qr-compression classic` (default) retains V3 compression.
`--qr-compression tpqrt` first QR-factorizes the leading square of a tall
separator contribution, then merges the remaining pentagonal rows with
that upper triangular R using blocked triangular-pentagonal QR. Each
merge reflector has one implicit unit in R and a contiguous lower tail;
the zero gap is not stored or used in the WY products. The leading-square
factorization is attempted in scratch so an exact missing pivot can
fall back to the original rank-safe path without modifying the front.
The full Q includes both stages. No numerical threshold or approximation
is used, and the column ordering and pivot-panel path are unchanged.
The different floating-point operation order may change rounding and
computed rank for nearly/exactly dependent input.

The output includes `tpqrt_fronts` (successful specialized compressions)
and `tpqrt_fallbacks` (requested compressions handled classically).
Both use the same panel-size option, scheduler, and input. Compare
compression phase times as well as overall factor and solve times;
the profile is a sum of front-local elapsed times, not parallel wall
time. Scratch for the square QR and packed kernels is not included in
the existing front/contribution workspace metric.

Suggested Warp9 experiment on the existing generated matrices:

```bash
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
for matrix in constraints_local constraints_distributed least_squares_tall; do
    for t in 1 4 16; do
        for mode in classic tpqrt; do
            echo "MATRIX=$matrix THREADS=$t COMPRESSION=$mode"
            ./build/native-omp/mfsolve "benchmark/qr_matrices/$matrix.mtx" \
                --factorization qr --threads "$t" --repeat 7 \
                --qr-compression "$mode" --profile-qr
        done
    done
done | tee qr-compression-v4.log
```

This experiment does not change LLT/LDLT, the symbolic analysis, main
pivot panels, assembly or contribution export layout. The only necessary
change outside compression is retaining and replaying split-support Q
reflectors. The classic mode remains the default until benchmarked.
