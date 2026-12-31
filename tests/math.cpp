/**
 * @file math.cpp
 * @brief Checks the packed triangle, the finite test and the pivot blocks.
 */
#include "math/finite.h"
#include "math/packed_lower.h"
#include "femf/detail/pivot_block.h"
#include "math/pivot_root.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

static void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

static void check_packed_lower() {
    // Number all entries of a stored triangle and look at its live part
    std::vector<double> values(mf::packed_size(7));
    std::iota(values.begin(), values.end(), 0.0);
    std::size_t position = 0;
    for (int r = 0; r < 7; ++r) {
        for (int c = 0; c <= r; ++c, ++position) {
            for (int origin = 0; origin <= c; ++origin) {
                const mf::PackedLower lower{values.data(), origin};
                require(lower(r - origin, c - origin) == values[position], "Packed triangle access mismatch");
                require(lower.row(r - origin) + (c - origin) == values.data() + position, "Packed row mismatch");
            }
        }
    }
    require(position == values.size(), "Packed triangle size mismatch");
}

static void check_finite() {
    const double max = std::numeric_limits<double>::max();
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    require(mf::all_finite(0.0, max, -max), "Finite scalars rejected");
    for (double bad : {inf, -inf, nan}) {
        require(!mf::all_finite(1.0, bad), "Nonfinite scalar accepted");
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d good = _mm256_setr_pd(0.0, -1.0, max, -max);
        require(mf::all_finite(good, good), "Finite vectors rejected");
        for (int lane = 0; lane < 4; ++lane) {
            std::array<double, 4> x{0.0, -1.0, max, -max};
            x[lane] = bad;
            require(!mf::all_finite(good, _mm256_loadu_pd(x.data())), "Nonfinite lane accepted");
        }
#endif
    }
}

static void check_pivot_blocks() {
    // Saddle blocks, diagonal blocks, both definite signs, repeated
    // eigenvalues, and very different absolute scales.
    for (const auto& base : {std::array<double, 3>{0, 0, 1},
                             std::array<double, 3>{3, -2, 1},
                             std::array<double, 3>{-3, -2, 1},
                             std::array<double, 3>{3, 2, 1},
                             std::array<double, 3>{2, -3, 0},
                             std::array<double, 3>{2, 2, 0}}) {
        const auto unit = mf::PivotBlock::symmetric(base[0], base[1], base[2]);
        for (double scale : {1e-150, 1.0, 1e150}) {
            const auto d = mf::PivotBlock::symmetric(scale * base[0], scale * base[1], scale * base[2]);

            // Trace and determinant, relative to the scale of the block
            const auto eigen = d.eigenvalues();
            const double size = unit.max_abs();
            require(std::abs((eigen.large + eigen.small) * size - (base[0] + base[1])) < 1e-12 &&
                    std::abs(eigen.large * eigen.small * size * size - (base[0] * base[1] - base[2] * base[2])) < 1e-12,
                    "Pivot eigenvalue mismatch");
            require(std::abs(eigen.large) >= std::abs(eigen.small), "Pivot eigenvalue order mismatch");

            // Solve for a known vector
            const auto x = d.inverse().solve(d(0, 0) * 2.0 - d(0, 1) * 3.0, d(1, 0) * 2.0 - d(1, 1) * 3.0);
            require(std::abs(x[0] - 2.0) < 1e-12 && std::abs(x[1] + 3.0) < 1e-12, "Pivot inverse mismatch");

            // D = B J B^T and inv = B^-1
            const auto root = mf::pivot_root(d);
            require(root.has_value(), "Pivot root rejected");
            for (int r = 0; r < 2; ++r) {
                const auto left = root->times_b(r == 0, r == 1);
                for (int c = 0; c < 2; ++c) {
                    const auto right = root->times_b(c == 0, c == 1);
                    double product = 0.0;
                    for (int p = 0; p < 2; ++p) {
                        product += (left[p] / std::sqrt(scale)) * root->signs[p] * (right[p] / std::sqrt(scale));
                    }
                    require(std::abs(product - unit(r, c)) < 1e-12, "Pivot root reconstruction mismatch");
                }
                const auto& b          = root->b;
                const auto  identity   = r == 0 ? root->solve(b.m00, b.m10) : root->solve(b.m01, b.m11);
                const auto  transposed = r == 0 ? root->solve_transposed(b.m00, b.m01) : root->solve_transposed(b.m10, b.m11);
                require(std::abs(identity[r] - 1.0) < 1e-12 && std::abs(identity[1 - r]) < 1e-12 &&
                        std::abs(transposed[r] - 1.0) < 1e-12 && std::abs(transposed[1 - r]) < 1e-12,
                        "Pivot root inverse mismatch");
            }
        }
    }

    // Scalar blocks of both signs
    for (double value : {4.0, -4.0}) {
        const auto d    = mf::PivotBlock::scalar(value);
        const auto root = mf::pivot_root(d);
        require(root && root->b.m00 == 2.0 && root->inv.m00 == 0.5 && root->signs[0] * 4.0 == value, "Scalar root mismatch");
        require(d.inverse().solve(8.0, 0.0)[0] == 8.0 / value, "Scalar inverse mismatch");
        require(d.eigenvalues().min_abs() == 4.0, "Scalar eigenvalue mismatch");
    }

    // Singular and nonfinite blocks have no root
    require(!mf::pivot_root(mf::PivotBlock::scalar(0.0)), "Zero scalar accepted");
    require(!mf::pivot_root(mf::PivotBlock::symmetric(1.0, 1.0, 1.0)), "Singular block accepted");
    require(!mf::pivot_root(mf::PivotBlock::symmetric(1.0, std::numeric_limits<double>::infinity(), 0.0)),
            "Nonfinite block accepted");
}

int main() {
    try {
        check_packed_lower();
        check_finite();
        check_pivot_blocks();
        std::cout << "PASS: packed lower triangle, finite check, pivot block inverse, eigenvalues and signed root\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
