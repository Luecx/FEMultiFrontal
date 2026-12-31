#pragma once

#include "femf/detail/pivot_block.h"
#include "math/finite.h"

#include <array>
#include <cmath>
#include <optional>

namespace mf {

// Signed square root of a pivot block: D = B J B^T with J = diag(+-1).
// b and inv = B^-1 are stored row by row. A scalar uses only their first entry.
struct PivotRoot {
    std::array<double, 4> b{};
    std::array<double, 4> inv{};
    std::array<double, 2> signs{};

    // Row vector times B
    std::array<double, 2> times_b(double x, double y) const {
        return {x * b[0] + y * b[2], x * b[1] + y * b[3]};
    }

    // B^-1 times a vector
    std::array<double, 2> solve(double x, double y) const {
        return {inv[0] * x + inv[1] * y, inv[2] * x + inv[3] * y};
    }

    // B^-T times a vector
    std::array<double, 2> solve_transposed(double x, double y) const {
        return {inv[0] * x + inv[2] * y, inv[1] * x + inv[3] * y};
    }
};

// Compute the signed square root. Empty if D is singular or not finite, or if
// the root or its inverse leaves the range of double.
inline std::optional<PivotRoot> pivot_root(const PivotBlock& d) {
    PivotRoot out;
    if (d.size == 1) {
        const double r = std::sqrt(std::abs(d(0, 0)));
        if (!(r > 0.0) || !all_finite(r)) { return std::nullopt; }
        out.b[0]     = r;
        out.inv[0]   = 1.0 / r;
        out.signs[0] = d(0, 0) > 0.0 ? 1.0 : -1.0;
        if (!all_finite(out.inv[0])) { return std::nullopt; }
        return out;
    }

    const auto [scale, large, small] = d.eigenvalues();
    if (!(scale > 0.0) || !all_finite(scale) || small == 0.0 || !all_finite(small)) { return std::nullopt; }

    // Eigenvector of the large eigenvalue. Of the two equivalent formulas,
    // the longer vector suffers less from cancellation.
    const double d00 = d(0, 0) / scale;
    const double d11 = d(1, 1) / scale;
    const double d01 = d(0, 1) / scale;
    double q0 = d01;
    double q1 = large - d00;
    if (std::hypot(large - d11, d01) > std::hypot(q0, q1)) { q0 = large - d11; q1 = d01; }
    const double norm = std::hypot(q0, q1);
    if (norm == 0.0) { q0 = 1.0;   q1 = 0.0; }
    else             { q0 /= norm; q1 /= norm; }

    // Scale the orthonormal eigenvectors by the roots of the eigenvalues
    const double root = std::sqrt(scale);
    const double r0   = root * std::sqrt(std::abs(large));
    const double r1   = root * std::sqrt(std::abs(small));
    if (!(r0 > 0.0 && r1 > 0.0) || !all_finite(r0, r1)) { return std::nullopt; }
    out.b     = {q0 * r0, -q1 * r1, q1 * r0, q0 * r1};
    out.inv   = {q0 / r0, q1 / r0, -q1 / r1, q0 / r1};
    out.signs = {large > 0.0 ? 1.0 : -1.0, small > 0.0 ? 1.0 : -1.0};
    if (!all_finite(out.inv[0], out.inv[1], out.inv[2], out.inv[3])) { return std::nullopt; }
    return out;
}

} // namespace mf
