#pragma once

#include "femf/detail/pivot_block.h"
#include "math/finite.h"
#include "math/matrix2.h"

#include <array>
#include <cmath>
#include <optional>

namespace mf {

// Signed square root of a pivot block, D = B * J * B^T with J = diag(+-1).
// A scalar only uses the entry m00 of b and inv.
struct PivotRoot {
    Matrix2               b;
    Matrix2               inv; // B^-1
    std::array<double, 2> signs{};

    // (x, y) * B
    std::array<double, 2> times_b(double x, double y) const {
        return {x * b.m00 + y * b.m10,
                x * b.m01 + y * b.m11};
    }

    // B^-1 * (x, y)^T
    std::array<double, 2> solve(double x, double y) const {
        return {inv.m00 * x + inv.m01 * y,
                inv.m10 * x + inv.m11 * y};
    }

    // B^-T * (x, y)^T
    std::array<double, 2> solve_transposed(double x, double y) const {
        return {inv.m00 * x + inv.m10 * y,
                inv.m01 * x + inv.m11 * y};
    }
};

inline double sign(double x) { return x > 0.0 ? 1.0 : -1.0; }

// Whether x can be a divisor: positive and finite
inline bool usable(double x) { return x > 0.0 && all_finite(x); }

inline std::optional<PivotRoot> scalar_root(double d) {
    const double r = std::sqrt(std::abs(d));
    if (!usable(r) || !all_finite(1.0 / r)) { return std::nullopt; }
    return PivotRoot{{r}, {1.0 / r}, {sign(d)}};
}

// Eigenvector (c, s) of the symmetric matrix (d00, d01; d01, d11) for the
// eigenvalue lambda, with length one. Both rows of the matrix give a formula.
// The longer vector suffers less from cancellation.
inline std::array<double, 2> unit_eigenvector(double d00, double d11, double d01, double lambda) {
    const std::array<double, 2> u{d01, lambda - d00};
    const std::array<double, 2> v{lambda - d11, d01};
    const double length_u = std::hypot(u[0], u[1]);
    const double length_v = std::hypot(v[0], v[1]);
    const bool   use_v    = length_v > length_u;
    const auto&  longer   = use_v ? v : u;
    const double length   = use_v ? length_v : length_u;
    if (length == 0.0) { return {1.0, 0.0}; }
    return {longer[0] / length, longer[1] / length};
}

/**
 * Signed square root of a symmetric 2x2 pivot block: D = B * J * B^T
 *
 *        ┌       ┐ ┌       ┐
 *    B = │ c  -s │ │ r0    │     J = diag(+-1), signs of the eigenvalues
 *        │ s   c │ │    r1 │
 *        └       ┘ └       ┘
 *        eigenvectors  roots of the eigenvalue magnitudes
 *
 * Empty if D is singular or a value leaves the range of double.
 */
inline std::optional<PivotRoot> pivot_root(const PivotBlock& d) {
    if (d.size == 1) { return scalar_root(d(0, 0)); }

    const auto [scale, large, small] = d.eigenvalues();
    if (!usable(scale) || !usable(std::abs(small))) { return std::nullopt; }

    const auto [c, s] = unit_eigenvector(d(0, 0) / scale, d(1, 1) / scale, d(0, 1) / scale, large);
    const double r0   = std::sqrt(scale) * std::sqrt(std::abs(large));
    const double r1   = std::sqrt(scale) * std::sqrt(std::abs(small));
    if (!usable(r0) || !usable(r1)) { return std::nullopt; }

    const Matrix2 b{c * r0, -s * r1,
                    s * r0,  c * r1};
    const Matrix2 inv{ c / r0, s / r0,
                      -s / r1, c / r1};
    if (!inv.finite()) { return std::nullopt; }
    return PivotRoot{b, inv, {sign(large), sign(small)}};
}

} // namespace mf
