#include "usage.h"

namespace mf {

const char* const usage =
R"(Usage: mfsolve MATRIX [options]
       mfsolve MATRIX --convert OUTPUT.femf [--matrix-type symmetric|general]

MATRIX is a Matrix Market file (.mtx) or a binary matrix (.femf).

Method
  --matrix-type spd         Cholesky (LLT), the default
  --matrix-type symmetric   LDLT for indefinite and singular matrices
  --matrix-type psd         LDLT, fails if a pivot is negative
  --matrix-type general     LU
  --factorization qr        QR, also for rectangular matrices

All methods
  --threads N               number of threads (1)
  --ordering nd|natural     fill-reducing ordering (nd)
  --repeat N                factorize and solve N times and report
                            the median, for benchmarks (1)
  --block-size N            columns per dense panel
  --supernode-size N        largest number of merged columns
  --analyze-only            stop after the symbolic analysis
  --help, -h                show this text
  --output text|raw         readable report or key=value lines
                            (text on a terminal, otherwise raw)

LDLT and LU
  --accurate-rank           LDLT: rank and nullspace by inverse iteration
  --rank-tolerance R        smaller values count as zero (1e-9), also for QR
  --pivot-tolerance R       threshold for stable pivots (0.01)

LLT
  --thread-sweep            repeat with 1, 2, 4, 8 and 16 threads
  --huge-pages              ask for huge pages
  --profile-factor off|on|alternate
  --reference-seconds T     compare with this time

QR
  --minimum-norm            minimum norm solution
  --no-relaxed-amalgamation
  --profile-qr
)";

} // namespace mf
