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
  The intermediate symbolic suffix storage is proportional to the
  scalar structural fill, before supernode grouping.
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
