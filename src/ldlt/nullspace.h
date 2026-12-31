#pragma once

#include "memory.h"

#include <cstddef>

namespace mf {

struct PivotFactor;

// Null directions of a symmetric matrix A at a given tolerance.
//
// The eigenvalues are those of the scaled matrix S A S, the same matrix the
// pivots are compared with. An eigenvalue counts as zero if its magnitude is at
// most the rank tolerance of the factor.
struct Nullspace {
    int size      = 0; // rows of a vector
    int dimension = 0;

    // Orthonormal basis, one vector after the other, in the coordinates of the
    // matrix that was factorized
    memory::UninitializedValues basis;

    // Upper bounds of the largest eigenvalue counted as zero and of the next one,
    // both as magnitudes. A wide gap means that the dimension does not depend on the
    // tolerance. Zero if there is no such eigenvalue.
    double largest_zero     = 0.0;
    double smallest_nonzero = 0.0;

    int    iterations = 0;
    double seconds    = 0.0;

    const double* vector(int j) const { return basis.data() + static_cast<std::size_t>(j) * size; }
};

// Block inverse iteration with an existing LDLT factor. Rounding errors can hide
// a null direction in the last pivots of the factor, while the eigenvalues found
// here are computed with A itself. The block has a few vectors more than the
// factor has deflated variables, and grows if all of them are null directions.
// Needs a dense block of about 2 * size * dimension numbers.
Nullspace find_nullspace(const PivotFactor& factor);

} // namespace mf
