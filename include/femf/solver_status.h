#pragma once

namespace mf {

// Result of the last call of a Solver
enum class SolverStatus {
    // Done. The matrix may be singular: compare rank() with its size.
    Success,
    // The factorization failed, or a right-hand side does not fit a singular matrix
    NumericalIssue,
    // Options, matrix or vectors do not pass the checks
    InvalidInput,
    // analyze or factorize is missing
    NotInitialized
};

// Signs of the eigenvalues. zero counts the directions without a pivot.
struct Inertia {
    int positive = 0;
    int negative = 0;
    int zero     = 0;
};

} // namespace mf
