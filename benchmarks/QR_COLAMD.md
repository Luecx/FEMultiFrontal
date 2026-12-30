# Dependency-free QR COLAMD baseline

Based on QR V3 (75432d5). Only the QR default ordering changes; use
`--ordering nd` to reproduce the former QR baseline or `--ordering natural`
for a given input permutation. There is no automatic ordering selection.
The symmetric solver defaults and paths are unchanged.

Build on Warp9 using the active Conda GCC:

```bash
make -B -j48 WITH_OPENMP=1 all check \
    CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++" \
    CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic -fopenmp"

export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
for matrix in constraints_local constraints_distributed least_squares_tall grid3d_block random_general; do
    for t in 1 4 16; do
        echo "MATRIX=$matrix THREADS=$t ORDER=colamd"
        OMP_NUM_THREADS="$t" ./build/native-omp/mfsolve \
            "benchmark/qr_matrices/$matrix.mtx" \
            --factorization qr --ordering colamd --threads "$t" --repeat 3
    done
done 2>&1 | tee qr-colamd.log
```

Reuse the already generated matrices. For the five original benchmark
patterns the reference CHOLMOD COLAMD + unweighted postorder structural
results are:

| Matrix | Fronts | Structural factor FLOPs |
|---|---:|---:|
| constraints_local | 2724 | 493955034 |
| constraints_distributed | 34 | 1185655170 |
| least_squares_tall | 1259 | 7266248360 |
| grid3d_block | 302 | 32951062600 |
| random_general | 503 | 110961890000 |

Values above are from the prior output (rounded as printed). The native
implementation was checked locally against CHOLMOD on regenerated versions
of all five patterns: exact same column permutation, same symbolic
R capacity and structural work. CHOLMOD was linked only into a local
verification harness; the production binary does not link it.
