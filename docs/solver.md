# Using the library

`mf::Solver` in `femf/solver.h` runs ordering, symbolic analysis, factorization
and solve. All vectors are in the coordinates of your matrix.

```cpp
#include <femf/solver.h>

mf::SolverOptions options;
options.type    = mf::Factorization::LDLT; // LLT, LDLT, LU or QR
options.threads = 8;

mf::Solver solver;
solver.set_options(options);
solver.analyze(matrix);
solver.factorize(matrix); // repeat this for new values in the same pattern
auto x = solver.solve(b);
if (solver.info() != mf::SolverStatus::Success) { std::cerr << solver.message(); }
```

`mf::Factor`, `mf::Symbolic` and `mf::nested_dissection` are still there if you
want to control the steps yourself.

## Matrices

| Input | LLT, LDLT | LU, QR |
|---|---|---|
| `mf::Matrix` | symmetric matrix, lower triangle | the same matrix, both halves |
| `mf::GeneralMatrix` | must be exactly symmetric | all entries |
| `mf::CSCView` | only `options.triangle` is read | all entries |

`mf::CSCView<Scalar, StorageIndex>` points to arrays of another library. It needs
sorted rows without duplicates and indices from zero. The solver copies what it
needs during the call and calculates with `double`.

LLT and LDLT do not look at the other triangle of a view, like the solvers of
Eigen. An unsymmetric matrix is therefore not noticed there.

## Status and rank

| `info()` | Meaning |
|---|---|
| `Success` | The last call worked. The matrix can still be singular. |
| `NumericalIssue` | The factorization failed (`factorized()` is false), or a right-hand side does not fit a singular matrix (`factorized()` is true). |
| `InvalidInput` | Options, matrix or vectors did not pass the checks. |
| `NotInitialized` | `analyze` or `factorize` is missing. |

A singular matrix is factorized successfully by LDLT, LU and QR, with
`rank() < cols()`. LLT needs a positive definite matrix and fails. `inertia()`
has a value for LLT and LDLT. The rank is an estimate at `rank_tolerance`.
QR keeps small pivots, so its solve can use more columns than `rank()`.

## Solving without allocations

```cpp
solver.solve(std::span<const double>(b), std::span<double>(x));
solver.solve(rhs, result, nrhs, ldb, ldx);
```

Several right-hand sides are stored column by column. Entry `i` of system `j` is
`rhs[i + j * ldb]` and `result[i + j * ldx]`, with `ldb >= rows()` and
`ldx >= cols()`. Zero, the default, means no gap. The systems are solved one
after the other. Both arrays may be the same if `ldb` and `ldx` are equal. Only
QR with several threads still allocates, in its scheduler.

One `Solver` must not be used by several threads at the same time, because the
solves share their memory and status.

## CMake

```sh
cmake -B build && cmake --build build -j
cmake --install build --prefix <folder>
```

```cmake
find_package(FEMultiFrontal REQUIRED)
target_link_libraries(app PRIVATE FEMultiFrontal::femultifrontal)
```

| Option | Default | Effect |
|---|---|---|
| `FEMULTIFRONTAL_OPENMP` | ON | several threads |
| `FEMULTIFRONTAL_LINK_OPENMP` | ON | link the OpenMP runtime of the compiler |
| `FEMULTIFRONTAL_NATIVE` | ON | code only for this type of CPU; switch off to install for other computers |
| `FEMULTIFRONTAL_EIGEN` | OFF | target `FEMultiFrontal::eigen` |

## Eigen

```cpp
#include <femf/eigen.h>

mf::eigen::DirectSolver<> solver;
solver.solver().set_options(options); // optional
solver.compute(a);                    // Eigen::SparseMatrix<double>
x = solver.solve(b);
```

`mf::eigen::view(a)` gives the `CSCView` of a compressed matrix for `mf::Solver`.
