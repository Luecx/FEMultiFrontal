#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace mf {

// Eigenvalues of a pivot block, both divided by scale. large has the larger
// magnitude. A scalar block has only this one, and small repeats it.
struct PivotEigenvalues {
    double scale;
    double large;
    double small;

    // Smallest magnitude, without the scaling
    double min_abs() const { return std::min(std::abs(large), std::abs(small)) * scale; }
};

// Inverse of a pivot block. The entries are divided by scale, so that the
// determinant can neither overflow nor underflow. A scalar block is extended
// by a one on the diagonal, so that solve needs no case distinction.
struct PivotInverse {
    double scale;
    double d00, d11, d01;
    double det;

    // Solve D (x, y) = (a, b). A scalar block needs b = 0 and returns y = 0.
    std::array<double, 2> solve(double a, double b) const {
        a /= scale;
        b /= scale;
        return {(a * d11 - b * d01) / det, (b * d00 - a * d01) / det};
    }
};

// Diagonal block D of an LDLT factorization: a scalar or a symmetric 2x2
// matrix. Only the independent entries are stored, in the order 00, 11, 01.
struct PivotBlock {
    int    size = 1;
    double data[3]{};

    // Construction from the independent entries
    static PivotBlock scalar(double d) { return {1, {d, 0.0, 0.0}}; }
    static PivotBlock symmetric(double d00, double d11, double d01) { return {2, {d00, d11, d01}}; }

    // Access by row and column. (i, j) and (j, i) refer to the same entry.
    double  operator()(int i, int j) const { return data[i == j ? i : 2]; }
    double& operator()(int i, int j)       { return data[i == j ? i : 2]; }

    // Largest magnitude of all entries. The unused entries of a scalar are zero.
    double max_abs() const { return std::max({std::abs(data[0]), std::abs(data[2]), std::abs(data[1])}); }

    // Inverse, prepared for several right-hand sides
    PivotInverse inverse() const {
        const double scale = max_abs();
        const double d00   = data[0] / scale;
        if (size == 1) { return {scale, d00, 1.0, 0.0, d00}; }
        const double d11 = data[1] / scale;
        const double d01 = data[2] / scale;
        return {scale, d00, d11, d01, d00 * d11 - d01 * d01};
    }

    // Eigenvalues. The smaller one follows from the determinant, because
    // subtracting nearly equal numbers would lose its leading digits.
    PivotEigenvalues eigenvalues() const {
        const double scale = max_abs();
        const double d00   = data[0] / scale;
        if (size == 1) { return {scale, d00, d00}; }
        const double d11    = data[1] / scale;
        const double d01    = data[2] / scale;
        const double center = 0.5 * (d00 + d11);
        const double radius = std::hypot(0.5 * (d00 - d11), d01);
        const double large  = center >= 0.0 ? center + radius : center - radius;
        const double small  = large != 0.0 ? (d00 * d11 - d01 * d01) / large : 0.0;
        return {scale, large, small};
    }
};

} // namespace mf
