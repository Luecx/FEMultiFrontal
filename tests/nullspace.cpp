/**
 * @file nullspace.cpp
 * @brief Tests the accurate LDLT rank and the dense kernels it uses.
 *
 * The main case is an elastic body without supports. Its stiffness matrix has
 * exactly six null directions, the rigid body motions, and is known to lose
 * some of them if only the pivots are counted.
 */
#include "factor.h"
#include "kernel/lapack/geqr.h"
#include "kernel/lapack/gesvj.h"
#include "kernel/lapack/orthonormalize.h"
#include "ldlt/solve_deflated.h"
#include "ordering.h"
#include "pivot_factor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int failures = 0;

void expect(bool ok, const std::string& name) {
    if (!ok) {
        std::cerr << "FAIL: " << name << '\n';
        ++failures;
    }
}

mf::Matrix from_dense(int n, const std::vector<double>& a) {
    mf::Matrix result;
    result.n = n;
    result.ptr.push_back(0);
    for (int c = 0; c < n; ++c) {
        for (int r = c; r < n; ++r) {
            if (r == c || a[static_cast<std::size_t>(r) * n + c] != 0.0) {
                result.row.push_back(r);
                result.value.push_back(a[static_cast<std::size_t>(r) * n + c]);
            }
        }
        result.ptr.push_back(result.row.size());
    }
    return result;
}

// Springs between all neighbours of a distorted grid, with displacements in
// three directions and no supports
mf::Matrix free_body(int size) {
    const int nodes = size * size * size;
    const int n = 3 * nodes;
    std::vector<std::array<double, 3>> x(nodes);
    for (int i = 0; i < nodes; ++i) {
        const int cell[3] = {i % size, i / size % size, i / size / size};
        for (int d = 0; d < 3; ++d) { x[i][d] = cell[d] + 0.2 * std::sin(1.7 * i + 2.3 * d); }
    }
    std::vector<double> a(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < nodes; ++i) {
        for (int j = 0; j < i; ++j) {
            if (std::abs(i % size - j % size) > 1 || std::abs(i / size % size - j / size % size) > 1 ||
                std::abs(i / size / size - j / size / size) > 1) { continue; }
            double d[3];
            double square = 0.0;
            for (int k = 0; k < 3; ++k) { d[k] = x[i][k] - x[j][k]; square += d[k] * d[k]; }
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    const double k = d[r] * d[c] / square;
                    a[static_cast<std::size_t>(3 * i + r) * n + 3 * i + c] += k;
                    a[static_cast<std::size_t>(3 * j + r) * n + 3 * j + c] += k;
                    a[static_cast<std::size_t>(3 * i + r) * n + 3 * j + c] -= k;
                    a[static_cast<std::size_t>(3 * j + r) * n + 3 * i + c] -= k;
                }
            }
        }
    }
    return from_dense(n, a);
}

void check(const std::string& name, const mf::Matrix& input, int nullity) {
    std::vector<int> threads{1};
#ifdef _OPENMP
    threads.push_back(4);
#endif
    const auto order  = mf::nested_dissection(input);
    const auto matrix = input.permute(order);
    const auto plan   = mf::Symbolic::analyze(matrix);
    const auto full   = mf::GeneralMatrix::from_symmetric(matrix);
    double largest = 0.0;
    for (double value : matrix.value) { largest = std::max(largest, std::abs(value)); }
    for (int count : threads) {
        const std::string label = name + ", " + std::to_string(count) + " threads";
        mf::FactorOptions options;
        options.threads = count;
        mf::Factor plain;
        plain.factorize(matrix, plan, options);
        options.accurate_rank = true;
        mf::Factor factor;
        factor.factorize(matrix, plan, options);
        const auto statistics = factor.statistics();
        const auto& nullspace = factor.nullspace();
        expect(statistics.rank == matrix.n - nullity, label + ": rank " + std::to_string(statistics.rank));
        expect(statistics.estimated_rank == plain.statistics().rank, label + ": first estimate");
        expect(nullspace.dimension == nullity && nullspace.size == matrix.n, label + ": dimension");
        for (int i = 0; i < nullspace.dimension; ++i) {
            const std::vector<double> v(nullspace.vector(i), nullspace.vector(i) + matrix.n);
            for (double r : full.multiply(v)) { expect(std::abs(r) <= 1e-8 * largest, label + ": A v = 0"); }
            for (int j = 0; j <= i; ++j) {
                double product = 0.0;
                for (int k = 0; k < matrix.n; ++k) { product += v[k] * nullspace.vector(j)[k]; }
                expect(std::abs(product - (i == j)) < 1e-12, label + ": orthonormal basis");
            }
        }

        // The option must not change the solution
        std::vector<double> x(matrix.n);
        for (int i = 0; i < matrix.n; ++i) { x[i] = std::sin(0.3 * i); }
        const auto rhs = full.multiply(x);
        expect(plain.solve(rhs) == factor.solve(rhs), label + ": same solution");
    }
}

// Tall matrices are factored in chunks of rows, and these again in chunks
void check_tall(int threads) {
    const int n = 60000;
    const int k = 40;
    std::vector<double> x(static_cast<std::size_t>(n) * k);
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < n; ++i) {
            x[static_cast<std::size_t>(j) * n + i] = std::sin(0.01 * (j + 1) * i + j) * std::pow(10.0, -0.3 * j);
        }
    }
    const auto product = [&](const double* a, const double* b, int rows) {
        double sum = 0.0;
        for (int i = 0; i < rows; ++i) { sum += a[i] * b[i]; }
        return sum;
    };
    std::vector<double> r(k * k);
    mf::kernel::geqr(n, k, x.data(), r.data(), threads);
    auto q = x;
    mf::kernel::orthonormalize(n, k, q.data(), threads);
    for (int i = 0; i < k; ++i) {
        const double* xi = x.data() + static_cast<std::size_t>(i) * n;
        const double* qi = q.data() + static_cast<std::size_t>(i) * n;
        double projection = 0.0;
        for (int j = 0; j < k; ++j) {
            const double* xj = x.data() + static_cast<std::size_t>(j) * n;
            const double* qj = q.data() + static_cast<std::size_t>(j) * n;
            const double size = std::sqrt(product(xi, xi, n) * product(xj, xj, n));
            expect(std::abs(product(&r[i * k], &r[j * k], k) - product(xi, xj, n)) < 1e-12 * size, "geqr: R^T R = X^T X");
            expect(std::abs(product(qi, qj, n) - (i == j)) < 1e-13, "tall orthonormalize: orthonormal columns");
            if (j <= i) { projection += std::pow(product(qj, xi, n), 2); }
            if (j > i) { expect(r[i * k + j] == 0.0, "geqr: upper triangle"); }
        }
        expect(std::abs(projection - product(xi, xi, n)) < 1e-11 * product(xi, xi, n), "tall orthonormalize: span");
    }
}

// The solve with several right-hand sides must agree with the ordinary one
void check_solve(const std::string& name, const mf::Matrix& input) {
    const auto matrix = input.permute(mf::nested_dissection(input));
    const auto full   = mf::GeneralMatrix::from_symmetric(matrix);
    const auto plan   = mf::Symbolic::analyze(matrix);
    for (int block : {2, 64}) {
        mf::PivotFactor factor;
        factor.block_size = block;
        factor.factorize(full, plan);
        expect(factor.rank == matrix.n, name + ": regular matrix");
        std::vector<double> work(static_cast<std::size_t>(matrix.n) * mf::solve_lanes);
        std::vector<std::vector<double>> expected;
        for (int l = 0; l < mf::solve_lanes; ++l) {
            std::vector<double> rhs(matrix.n);
            for (int i = 0; i < matrix.n; ++i) {
                rhs[i] = std::cos(0.4 * i * (l + 1));
                work[static_cast<std::size_t>(i) * mf::solve_lanes + l] = rhs[i] * factor.row_scale[i];
            }
            expected.push_back(factor.solve(rhs));
        }
        mf::solve_deflated(factor, {}, 1.0, work.data());
        for (int l = 0; l < mf::solve_lanes; ++l) {
            double largest = 0.0;
            double error = 0.0;
            for (int i = 0; i < matrix.n; ++i) {
                const double x = work[static_cast<std::size_t>(i) * mf::solve_lanes + l] * factor.column_scale[i];
                largest = std::max(largest, std::abs(expected[l][i]));
                error   = std::max(error, std::abs(x - expected[l][i]));
            }
            expect(error <= 1e-10 * largest, name + ": solve with several right-hand sides");
        }
    }
}

void check_kernels() {
    // Almost dependent columns
    const int n = 150;
    const int k = 70;
    std::vector<double> x(n * k);
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < n; ++i) { x[j * n + i] = std::cos(0.1 * i) + 1e-13 * std::sin(0.7 * i * (j + 1)); }
    }
    const std::vector<double> first(x.begin(), x.begin() + n);
    mf::kernel::orthonormalize(n, k, x.data(), 1);
    double error = 0.0;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            double product = 0.0;
            for (int r = 0; r < n; ++r) { product += x[i * n + r] * x[j * n + r]; }
            error = std::max(error, std::abs(product - (i == j)));
        }
    }
    expect(error < 1e-13, "orthonormalize: orthonormal columns");
    double projection = 0.0;
    double square = 0.0;
    for (int r = 0; r < n; ++r) { projection += first[r] * x[r]; square += first[r] * first[r]; }
    expect(std::abs(projection * projection - square) < 1e-12 * square, "orthonormalize: span of the first column");

    // Second difference matrix, singular values 2 - 2 cos(i pi / (m + 1))
    const int m = 20;
    std::vector<double> a(m * m), w(m), v(m * m);
    for (int i = 0; i < m; ++i) {
        a[i * m + i] = 2.0;
        if (i > 0) { a[i * m + i - 1] = a[(i - 1) * m + i] = -1.0; }
    }
    const auto copy = a;
    mf::kernel::gesvj(m, m, a.data(), w.data(), v.data());
    for (int j = 0; j < m; ++j) {
        for (int r = 0; r < m; ++r) {
            double sum = -a[j * m + r];
            for (int c = 0; c < m; ++c) { sum += copy[c * m + r] * v[j * m + c]; }
            expect(std::abs(sum) < 1e-13, "gesvj: A V");
        }
    }
    std::sort(w.begin(), w.end());
    for (int i = 0; i < m; ++i) {
        expect(std::abs(w[i] - (2.0 - 2.0 * std::cos((i + 1) * std::acos(-1.0) / (m + 1)))) < 1e-13, "gesvj: singular values");
    }
    double tiny[4] = {1.0, 1.0, 1e-20, -1e-20};
    mf::kernel::gesvj(2, 2, tiny, w.data(), v.data());
    expect(std::abs(std::min(w[0], w[1]) - std::sqrt(2.0) * 1e-20) < 1e-33, "gesvj: tiny singular value");
}
} // namespace

int main() {
    check_kernels();
    check_tall(1);
#ifdef _OPENMP
    check_tall(4);
#endif
    check("free body", free_body(5), 6);

    // Rounded entries, as in a matrix file with few digits
    auto rounded = free_body(5);
    for (double& value : rounded.value) { value = std::round(value * 1e12) * 1e-12; }
    check("rounded free body", rounded, 6);

    // Supported body: no null direction
    auto fixed = free_body(4);
    for (int c = 0; c < fixed.n; ++c) { fixed.value[fixed.ptr[c]] += 1.0; }
    check("supported body", fixed, 0);
    check_solve("supported body", fixed);

    // Indefinite with 1x1 and 2x2 pivots
    auto indefinite = free_body(4);
    for (int c = 0; c < indefinite.n; ++c) { indefinite.value[indefinite.ptr[c]] = c % 3 ? 0.0 : (c % 2 ? 0.5 : -0.7); }
    check_solve("indefinite", indefinite);

    // Large nullspace: 320 separate chains of springs, and 320 variables
    // without any entry
    const int n = 1600;
    std::vector<double> chains(n * n, 0.0);
    for (int i = 1; i < 1280; ++i) {
        if (i % 4 == 0) { continue; }
        chains[i * n + i] += 1.0;
        chains[(i - 1) * n + i - 1] += 1.0;
        chains[i * n + i - 1] = chains[(i - 1) * n + i] = -1.0;
    }
    check("many null directions", from_dense(n, chains), 640);
    check("zero matrix", from_dense(7, std::vector<double>(49, 0.0)), 7);

    // Small eigenvalues in pairs of both signs are not zero, although a mixture
    // of their vectors has x^T A x = 0. Three variables are really free.
    std::vector<double> pairs(103 * 103, 0.0);
    for (int i = 0; i < 50; ++i) {
        const double value = i < 30 ? 2e-9 * (1 + i) : 1.0;
        pairs[2 * i * 103 + 2 * i] = 1.0;
        pairs[(2 * i + 1) * 103 + 2 * i + 1] = i % 2 ? 1.0 - value : 1.0 + value;
        pairs[2 * i * 103 + 2 * i + 1] = pairs[(2 * i + 1) * 103 + 2 * i] = 1.0;
    }
    check("eigenvalues of both signs", from_dense(103, pairs), 3);

    // Only available for LDLT and with the option
    const auto matrix = free_body(2);
    const auto plan   = mf::Symbolic::analyze(matrix);
    const auto throws = [](const std::function<void()>& run) {
        try { run(); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    mf::Factor factor;
    factor.factorize(matrix, plan, mf::FactorOptions{});
    expect(throws([&] { factor.nullspace(); }), "nullspace without accurate_rank");
    mf::FactorOptions options;
    options.type = mf::Factorization::LU;
    options.accurate_rank = true;
    expect(throws([&] { factor.factorize(matrix, plan, options); }), "accurate_rank with LU");

    if (failures) { return 1; }
    std::cout << "PASS: accurate LDLT rank and nullspace\n";
    return 0;
}
