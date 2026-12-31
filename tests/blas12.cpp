/**
 * @file blas12.cpp
 * @brief Compares the kernels of blas1/ and blas2/ with plain loops.
 */
#include "kernel/blas1/amax.h"
#include "kernel/blas1/axpy.h"
#include "kernel/blas1/axpy_active.h"
#include "kernel/blas1/axpy_indexed.h"
#include "kernel/blas1/dot_indexed.h"
#include "kernel/blas2/gemv.h"
#include "kernel/blas2/ger.h"
#include "kernel/blas2/spr.h"
#include "kernel/blas2/trsv_panel.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace mf;

static void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

static void compare(const std::vector<double>& actual, const std::vector<double>& expected, const char* message) {
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require(std::abs(actual[i] - expected[i]) <= 1e-12 * std::max(1.0, std::abs(expected[i])), message);
    }
}

static std::vector<double> wave(std::size_t n, double step) {
    std::vector<double> result(n);
    for (std::size_t i = 0; i < n; ++i) { result[i] = std::sin(step * static_cast<double>(i) + 0.3); }
    return result;
}

// Sorted indices below n: dense, isolated holes, sparse and clustered runs
static std::vector<int> indices(int n, int layout) {
    std::vector<int> result;
    for (int i = 0; i < n; ++i) {
        if ((layout == 1 && i % 13 == 2) || (layout == 2 && i % 3 == 1) ||
            (layout == 3 && i % 5 != 2) || (layout == 4 && (i < 3 || i % 41 >= 17))) {
            continue;
        }
        result.push_back(i);
    }
    return result;
}

static void check_blas1(int n, int layout) {
    const auto active = indices(n, layout);
    const int  count  = static_cast<int>(active.size());
    const auto x      = wave(n, 0.7);
    const auto start  = wave(n, 0.2);

    auto actual = start, expected = start;
    kernel::axpy(n, -0.6, x.data(), actual.data());
    for (int i = 0; i < n; ++i) { expected[i] += -0.6 * x[i]; }
    compare(actual, expected, "axpy mismatch");

    actual = expected = start;
    require(kernel::axpy_active(active, 0.4, x.data(), actual.data()), "axpy_active rejected finite values");
    for (int i : active) { expected[i] += 0.4 * x[i]; }
    compare(actual, expected, "axpy_active mismatch");

    actual = expected = start;
    kernel::axpy_indexed(count, 0.4, x.data(), active.data(), actual.data());
    for (int i = 0; i < count; ++i) { expected[active[i]] += 0.4 * x[i]; }
    compare(actual, expected, "axpy_indexed mismatch");

    double sum = 0.0, largest = 0.0;
    for (int i = 0; i < count; ++i) {
        sum += x[i] * start[active[i]];
        largest = std::max(largest, std::abs(x[active[i]]));
    }
    require(std::abs(kernel::dot_indexed(count, x.data(), active.data(), start.data()) - sum) < 1e-12,
            "dot_indexed mismatch");
    require(kernel::amax(active, x.data()) == largest, "amax mismatch");
    if (count > 0) {
        auto special = x;
        // An ignored NaN must never hide an earlier/later finite maximum.
        special[active.front()] = std::numeric_limits<double>::quiet_NaN();
        if (count > 1) { special[active.back()] = -std::numeric_limits<double>::infinity(); }
        require(kernel::amax(active, special.data()) ==
                    (count > 1 ? std::numeric_limits<double>::infinity() : 0.0),
                "amax nonfinite mismatch");
        std::fill(special.begin(), special.end(), std::numeric_limits<double>::quiet_NaN());
        require(kernel::amax(active, special.data()) == 0.0, "amax all NaN mismatch");
    }

    for (int i : active) {
        actual    = start;
        actual[i] = std::numeric_limits<double>::quiet_NaN();
        require(!kernel::axpy_active(active, 0.4, x.data(), actual.data()), "axpy_active accepted NaN");
    }
}

static void check_gemv(int n, int k, int layout, int x_stride = 5) {
    const auto active   = indices(n, layout);
    const int  stride   = n + 3;
    const auto a        = wave(static_cast<std::size_t>(stride) * k, 0.31);
    const auto x        = wave(static_cast<std::size_t>(x_stride) * k, 0.9);
    const auto start    = wave(n, 0.2);

    const Panel<const double> panel{a.data(), n, k, stride};
    auto                      actual = start, expected = start;
    require(kernel::gemv(panel, x.data(), x_stride, active, actual.data()), "gemv rejected finite values");
    for (int i : active) {
        for (int p = 0; p < k; ++p) { expected[i] -= a[p * stride + i] * x[p * x_stride]; }
    }
    compare(actual, expected, "gemv mismatch");
    for (int i : active) {
        actual    = start;
        actual[i] = std::numeric_limits<double>::infinity();
        require(!kernel::gemv(panel, x.data(), x_stride, active, actual.data()), "gemv accepted infinity");
    }
}

static void check_ger(int n, int layout) {
    const auto rows    = indices(n, 2);
    const auto columns = indices(n, layout);
    const auto x       = wave(rows.size(), 0.4);
    const auto y       = wave(n, 0.8);
    const int stride = n + 3;
    const auto start   = wave(static_cast<std::size_t>(n) * stride, 0.05);

    auto actual = start, expected = start;
    require(kernel::ger(rows, x.data(), columns, y.data(), actual.data(), stride), "ger rejected finite values");
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (int c : columns) { expected[static_cast<std::size_t>(rows[i]) * stride + c] -= x[i] * y[c]; }
    }
    compare(actual, expected, "ger mismatch");
    if (!rows.empty() && !columns.empty()) {
        // Check an invalid output in each of the first four rows and columns
        // plus the last row/column, covering tile bodies, holes and tails.
        auto probe = [&](std::size_t r, std::size_t c, double invalid) {
            actual = start;
            actual[static_cast<std::size_t>(rows[r]) * stride + columns[c]] = invalid;
            require(!kernel::ger(rows, x.data(), columns, y.data(), actual.data(), stride),
                    "ger accepted nonfinite output");
        };
        for (std::size_t r = 0; r < std::min<std::size_t>(4, rows.size()); ++r) {
            for (std::size_t c = 0; c < std::min<std::size_t>(4, columns.size()); ++c) {
                probe(r, c, std::numeric_limits<double>::quiet_NaN());
            }
        }
        probe(rows.size() - 1, columns.size() - 1, std::numeric_limits<double>::infinity());
    }
}

static void check_spr(int n, int origin) {
    const auto x     = wave(n, 0.4);
    const auto start = wave(packed_size(origin + n), 0.05);

    auto actual = start, expected = start;
    kernel::spr(n, x.data(), {actual.data(), origin});
    const PackedLower lower{expected.data(), origin};
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c <= r; ++c) { lower(r, c) -= x[r] * x[c]; }
    }
    compare(actual, expected, "spr mismatch");
}

// Both ways to pass the diagonal must give the same result as single columns
static void check_trsv_panel(int size, int width, int layout) {
    auto rows = indices(3 * size, layout);
    rows.resize(size);
    std::vector<std::vector<double>> full(width), suffix(width);
    std::vector<const double*>       with_diagonal(width), without_diagonal(width);
    std::vector<double>              diagonal(width);
    for (int j = 0; j < width; ++j) {
        full[j] = wave(size - j, 0.17 + 0.01 * j);
        for (double& value : full[j]) { value *= 0.1; }
        full[j][0]          = 2.0 + 0.1 * j;
        diagonal[j]         = full[j][0];
        suffix[j]           = {full[j].begin() + 1, full[j].end()};
        with_diagonal[j]    = full[j].data();
        without_diagonal[j] = suffix[j].data();
    }
    const auto start    = wave(3 * size, 0.2);
    auto       expected = start;
    for (int j = 0; j < width; ++j) {
        expected[rows[j]] /= diagonal[j];
        for (int r = j + 1; r < size; ++r) { expected[rows[r]] -= full[j][r - j] * expected[rows[j]]; }
    }
    auto actual = start;
    kernel::trsv_panel({with_diagonal.data(), size, width}, rows.data(), actual.data(), nullptr);
    compare(actual, expected, "trsv_panel mismatch");
    actual = start;
    kernel::trsv_panel({without_diagonal.data(), size - 1, width}, diagonal.data(), rows[0], rows.data() + 1,
                       actual.data());
    compare(actual, expected, "trsv_panel with separate diagonal mismatch");
}

int main() {
    try {
        for (int layout : {0, 1, 2, 3, 4}) {
            for (int n : {0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 101, 257}) {
                check_blas1(n, layout);
                check_ger(n, layout);
                for (int k : {0, 1, 2, 7, 32}) { check_gemv(n, k, layout); }
            }
            check_gemv(129, 32, layout, 132);
            if (layout >= 3) { continue; } // the TRSV fixture requires at least one third of the rows
            for (int size : {1, 2, 8, 9, 16, 17, 40}) {
                for (int width = 1; width <= std::min(8, size); ++width) { check_trsv_panel(size, width, layout); }
            }
        }
        for (int n : {0, 1, 4, 9, 33, 1023, 1024, 1027}) {
            check_spr(n, 0);
            check_spr(n, 7);
        }
        std::cout << "PASS: blas1 and blas2 kernels\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
