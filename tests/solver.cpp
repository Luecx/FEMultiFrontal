/**
 * @file solver.cpp
 * @brief Checks Solver against the single steps, its views, its status and its allocations.
 */
#include "femf/solver.h"
#include "femf/ordering.h"
#include "support/openmp.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

// Count all allocations of the program, also the aligned ones of the solver
namespace { std::atomic<std::size_t> allocations{0}; }
void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) { return p; }
    throw std::bad_alloc();
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    ++allocations;
    return std::malloc(size ? size : 1);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#ifdef __GLIBC__
extern "C" int posix_memalign(void** pointer, std::size_t alignment, std::size_t size) noexcept {
    ++allocations;
    *pointer = aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
    return *pointer ? 0 : 12;
}
#endif

using namespace mf;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

// Five-point stencil on a grid. A diagonal of 4 is positive definite, a smaller
// one indefinite. Free edges reduce the diagonal to the number of neighbours,
// then the constant vector is in the nullspace.
Matrix grid(int size, double diagonal, bool free_edges = false) {
    Matrix a;
    a.n = size * size;
    a.ptr.push_back(0);
    for (int i = 0; i < a.n; ++i) {
        const int x = i % size, y = i / size;
        const int neighbours = (x > 0) + (x + 1 < size) + (y > 0) + (y + 1 < size);
        a.row.push_back(i);
        a.value.push_back(free_edges ? neighbours : diagonal + 0.01 * (i % 7));
        if (x + 1 < size) { a.row.push_back(i + 1); a.value.push_back(-1.0); }
        if (y + 1 < size) { a.row.push_back(i + size); a.value.push_back(-1.0); }
        a.ptr.push_back(a.row.size());
    }
    return a;
}

GeneralMatrix unsymmetric(int size) {
    auto a = GeneralMatrix::from_symmetric(grid(size, 4.0));
    for (int c = 0; c < a.n; ++c) {
        for (auto p = a.ptr[c]; p < a.ptr[c + 1]; ++p) { if (a.row[p] > c) { a.value[p] *= 0.5; } }
    }
    return a;
}

std::vector<double> wave(int n, double step = 0.17) {
    std::vector<double> x(n);
    for (int i = 0; i < n; ++i) { x[i] = std::sin(step * i) + 0.3; }
    return x;
}

double error(const std::vector<double>& x, const std::vector<double>& y) {
    require(x.size() == y.size(), "different sizes");
    double largest = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) { largest = std::max(largest, std::abs(x[i] - y[i])); }
    return largest;
}

void success(const Solver& solver, const std::string& what) {
    require(solver.info() == SolverStatus::Success, what + ": " + solver.message());
}

void status(const Solver& solver, SolverStatus expected, const std::string& what) {
    require(solver.info() == expected, "wrong status: " + what + ": " + solver.message());
    require(!solver.message().empty(), "no message: " + what);
}

template<class Scalar, class Index>
struct Arrays {
    std::size_t         rows, cols;
    std::vector<Index>  ptr, row;
    std::vector<Scalar> values;

    template<class M>
    explicit Arrays(const M& a, int rows) : rows(rows), cols(a.n), ptr(a.ptr.begin(), a.ptr.end()),
                                            row(a.row.begin(), a.row.end()), values(a.value.begin(), a.value.end()) {}
    CSCView<Scalar, Index> view() const { return {rows, cols, ptr.data(), row.data(), values.data()}; }
};

// The same numbers as ordering, permutation, analysis and factorization by hand
template<class M>
std::vector<double> by_hand(const M& a, const SolverOptions& o, const std::vector<double>& b) {
    std::vector<int> order;
    M permuted;
    Symbolic symbolic;
    if constexpr (std::is_same_v<M, Matrix>) {
        order    = nested_dissection(a, o.threads);
        permuted = a.permute(order);
        symbolic = Symbolic::analyze(permuted, o.threads);
    } else {
        order    = nested_dissection(a.ordering_graph(), o.threads);
        permuted = a.permute(order, order);
        symbolic = Symbolic::analyze(permuted.ordering_graph(), o.threads);
    }
    Factor factor;
    factor.factorize(permuted, symbolic, o);
    std::vector<double> rhs(b.size()), x(b.size());
    for (std::size_t i = 0; i < b.size(); ++i) { rhs[i] = b[order[i]]; }
    const auto y = factor.solve(rhs);
    for (std::size_t i = 0; i < b.size(); ++i) { x[order[i]] = y[i]; }
    return x;
}

template<class M>
void check_method(const M& a, Factorization type, const std::string& name) {
    for (int threads : {1, 4}) {
        SolverOptions o;
        o.type    = type;
        o.threads = threads;
        Solver solver;
        solver.set_options(o);
        solver.analyze(a);
        success(solver, name + " analyze");
        solver.factorize(a);
        success(solver, name + " factorize");
        require(solver.rank() == a.n, name + " rank");
        const auto exact = wave(a.n);
        const auto b = a.multiply(exact);
        const auto x = solver.solve(b);
        success(solver, name + " solve");
        require(error(x, exact) < 1e-9, name + " solution");
        if (type != Factorization::QR) {
            // Tasks of several threads may reach the same result with other rounding
            const double difference = error(x, by_hand(a, o, b));
            require(threads == 1 ? difference == 0.0 : difference < 1e-11, name + " differs from the single steps");
        }
        const auto inertia = solver.inertia();
        require(inertia.has_value() == (type == Factorization::LLT || type == Factorization::LDLT), name + " inertia");
        if (inertia) { require(inertia->positive + inertia->negative == a.n && inertia->zero == 0, name + " inertia"); }

        // New values, then solves into the memory of the caller
        auto scaled = a;
        for (double& v : scaled.value) { v *= 2.0; }
        solver.factorize(scaled);
        success(solver, name + " factorize again");
        std::vector<double> y(a.n);
#ifdef __GLIBC__
        const bool counted = type != Factorization::QR || threads == 1;
#else
        const bool counted = false;
#endif
        const std::size_t before = allocations;
        solver.solve(std::span<const double>(b), std::span<double>(y));
        const std::size_t used = allocations - before;
        success(solver, name + " solve again");
        require(!counted || used == 0, name + " allocates in solve: " + std::to_string(used));
        for (double& v : y) { v *= 2.0; }
        require(error(y, exact) < 1e-9, name + " second solution");

        // Three systems with gaps between the columns, also in place
        constexpr int nrhs = 3;
        const std::size_t ldb = a.n + 2, ldx = a.n + 5;
        std::vector<double> many(ldb * nrhs, -7.0), result(ldx * nrhs, -7.0);
        for (int j = 0; j < nrhs; ++j) {
            const auto column = scaled.multiply(wave(a.n, 0.1 * (j + 1)));
            std::copy(column.begin(), column.end(), many.begin() + j * ldb);
        }
        const std::size_t before_many = allocations;
        solver.solve(many.data(), result.data(), nrhs, ldb, ldx);
        const std::size_t used_many = allocations - before_many;
        success(solver, name + " several systems");
        require(!counted || used_many == 0, name + " allocates with several systems");
        solver.solve(many.data(), many.data(), nrhs, ldb, ldb);
        success(solver, name + " in place");
        for (int j = 0; j < nrhs; ++j) {
            const auto expected = wave(a.n, 0.1 * (j + 1));
            for (int i = 0; i < a.n; ++i) {
                require(std::abs(result[i + j * ldx] - expected[i]) < 1e-9, name + " column of several systems");
                require(many[i + j * ldb] == result[i + j * ldx], name + " in place differs");
            }
            for (std::size_t i = a.n; i < ldx; ++i) { require(result[i + j * ldx] == -7.0, name + " gap overwritten"); }
            for (std::size_t i = a.n; i < ldb; ++i) { require(many[i + j * ldb] == -7.0, name + " gap overwritten"); }
        }
    }
    std::cout << "PASS: " << name << '\n';
}

template<class Scalar, class Index>
void check_view() {
    const auto lower = grid(12, 2.5);
    const auto exact = wave(lower.n);
    const auto b     = lower.multiply(exact);
    SolverOptions o;
    const auto solve = [&](const auto& view, const std::string& name) {
        Solver solver;
        solver.set_options(o);
        solver.analyze(view);
        solver.factorize(view);
        const auto x = solver.solve(b);
        success(solver, name);
        require(error(x, exact) < (sizeof(Scalar) == 4 ? 1e-3 : 1e-9), name);
    };
    solve(Arrays<Scalar, Index>(lower, lower.n).view(), "lower view");

    // The other triangle is not read, here its entries are wrong
    auto full = GeneralMatrix::from_symmetric(lower);
    auto junk = full;
    for (int c = 0; c < junk.n; ++c) {
        for (auto p = junk.ptr[c]; p < junk.ptr[c + 1]; ++p) { if (junk.row[p] < c) { junk.value[p] = 99.0; } }
    }
    solve(Arrays<Scalar, Index>(junk, junk.n).view(), "full view, lower triangle");
    o.triangle = Triangle::Upper;
    solve(Arrays<Scalar, Index>(junk.transpose(), junk.n).view(), "full view, upper triangle");
    o.type = Factorization::LU;
    solve(Arrays<Scalar, Index>(full, full.n).view(), "general view");
    o.type = Factorization::QR;
    solve(Arrays<Scalar, Index>(full, full.n).view(), "QR view");
}

void check_singular() {
    const auto a = grid(9, 0.0, true);
    for (auto type : {Factorization::LDLT, Factorization::LU}) {
        SolverOptions o;
        o.type = type;
        Solver solver;
        solver.set_options(o);
        solver.analyze(a);
        solver.factorize(a);
        success(solver, "singular factorization");
        require(solver.rank() == a.n - 1, "rank of the singular matrix");
        if (type == Factorization::LDLT) {
            const auto i = solver.inertia();
            require(i && i->positive == a.n - 1 && i->negative == 0 && i->zero == 1, "inertia of the singular matrix");
        }
        const auto b = a.multiply(wave(a.n));
        const auto x = solver.solve(b);
        success(solver, "compatible right-hand side");
        require(error(a.multiply(x), b) < 1e-10, "residual of the singular system");

        // The first system does not fit, the second one does
        std::vector<double> rhs(2 * a.n, 1.0), result(2 * a.n);
        std::copy(b.begin(), b.end(), rhs.begin() + a.n);
        solver.solve(rhs.data(), result.data(), 2);
        status(solver, SolverStatus::NumericalIssue, "incompatible right-hand side");
        require(std::isnan(result[0]) && std::isfinite(result[a.n]), "columns after a failed one");
        require(solver.factorized() && solver.rank() == a.n - 1, "factor after a failed solve");
        require(solver.solve(std::vector<double>(a.n, 1.0)).empty(), "failed solve returns a vector");
        solver.solve(b);
        success(solver, "solve after a failed one");
    }

    // LLT cannot factorize an indefinite matrix, and the reason stays visible
    SolverOptions o;
    o.type = Factorization::LLT;
    Solver solver;
    solver.set_options(o);
    const auto indefinite = grid(9, 1.0);
    solver.analyze(indefinite);
    solver.factorize(indefinite);
    status(solver, SolverStatus::NumericalIssue, "LLT of an indefinite matrix");
    require(!solver.factorized() && solver.rank() == 0 && !solver.inertia(), "results of a failed factorization");
    require(solver.solve(wave(a.n)).empty(), "solve without a factor");
    status(solver, SolverStatus::NumericalIssue, "solve after a failed factorization");
    const auto definite = grid(9, 4.0);
    solver.factorize(definite);
    success(solver, "factorize after a failed one");
    std::cout << "PASS: singular and failed factorizations\n";
}

void check_least_squares() {
    // Rectangular: more rows than columns, and a column that is zero
    GeneralMatrix a;
    a.m = 4;
    a.n = 3;
    a.ptr   = {0, 3, 3, 5};
    a.row   = {0, 1, 3, 1, 2};
    a.value = {2, 1, 1, 3, 1};
    SolverOptions o;
    o.type = Factorization::QR;
    Solver solver;
    solver.set_options(o);
    solver.analyze(a);
    solver.factorize(a);
    success(solver, "QR");
    require(solver.rows() == 4 && solver.cols() == 3 && solver.rank() == 2, "QR size or rank");
    const std::vector<double> b = {1, 2, 3, 4};
    const auto x = solver.solve(b);
    auto r = a.multiply(x);
    for (int i = 0; i < 4; ++i) { r[i] -= b[i]; }
    for (double v : a.multiply_transpose(r)) { require(std::abs(v) < 1e-12, "QR normal equations"); }

    // Two equal columns: the small pivot is kept, but rank() sees it
    GeneralMatrix equal;
    equal.m = 3;
    equal.n = 2;
    equal.ptr   = {0, 3, 6};
    equal.row   = {0, 1, 2, 0, 1, 2};
    equal.value = {0.1, 0.7, 0.3, 0.1, 0.7, 0.3};
    solver.analyze(equal);
    solver.factorize(equal);
    success(solver, "QR with equal columns");
    require(solver.rank() == 1, "QR rank at the tolerance");
    std::cout << "PASS: least squares\n";
}

void check_invalid() {
    const auto a = grid(4, 4.0);
    Solver solver;
    status(solver, SolverStatus::NotInitialized, "new solver");
    solver.factorize(a);
    status(solver, SolverStatus::NotInitialized, "factorize without analyze");
    solver.analyze(a);
    success(solver, "analyze");
    solver.solve(wave(a.n));
    status(solver, SolverStatus::NotInitialized, "solve without factorize");
    solver.factorize(grid(5, 4.0));
    status(solver, SolverStatus::InvalidInput, "another pattern");
    auto bad = a;
    bad.value[3] = std::numeric_limits<double>::quiet_NaN();
    solver.factorize(bad);
    status(solver, SolverStatus::InvalidInput, "NaN in the matrix");
    solver.factorize(a);
    success(solver, "factorize after invalid input");
    solver.solve(wave(a.n + 1));
    status(solver, SolverStatus::InvalidInput, "size of the right-hand side");
    auto b = wave(a.n);
    std::vector<double> x(a.n, 5.0);
    b[2] = std::numeric_limits<double>::infinity();
    solver.solve(std::span<const double>(b), std::span<double>(x));
    status(solver, SolverStatus::InvalidInput, "infinite right-hand side");
    require(x[0] == 5.0, "invalid input changes the result");
    solver.solve(b.data(), x.data(), 1, a.n - 1);
    status(solver, SolverStatus::InvalidInput, "small leading dimension");
    solver.solve(wave(a.n));
    success(solver, "solve after invalid input");

    auto o = solver.options();
    o.pivot_tolerance = 0.1;
    solver.set_options(o);
    solver.factorize(a);
    success(solver, "new tolerance keeps the analysis");
    o.pivot_tolerance = 2.0;
    solver.set_options(o);
    solver.factorize(a);
    status(solver, SolverStatus::InvalidInput, "pivot tolerance");
    o = {};
    o.type = Factorization::LU;
    solver.set_options(o);
    solver.factorize(a);
    status(solver, SolverStatus::NotInitialized, "a new method drops the analysis");
    solver.analyze(a);
    solver.factorize(a);
    success(solver, "LU of a lower triangle");
    solver.factorize(Arrays<double, int>(a, a.n).view());
    status(solver, SolverStatus::InvalidInput, "lower triangle as a general matrix");

    solver.set_options({});
    solver.analyze(unsymmetric(4));
    status(solver, SolverStatus::InvalidInput, "LDLT of an unsymmetric matrix");
    solver.analyze(GeneralMatrix::from_symmetric(a));
    success(solver, "LDLT of a full matrix");
    solver.factorize(unsymmetric(4));
    status(solver, SolverStatus::InvalidInput, "LDLT with unsymmetric values");

    const std::vector<double> values(3, 1.0);
    const auto analyze = [&](std::size_t rows, std::vector<int> ptr, std::vector<int> row, const char* what) {
        solver.analyze(CSCView<double, int>{rows, 2, ptr.data(), row.data(), values.data()});
        status(solver, SolverStatus::InvalidInput, what);
    };
    analyze(2, {0, 2, 3}, {1, 0, 1}, "unsorted rows");
    analyze(2, {0, 2, 3}, {0, 0, 1}, "duplicate rows");
    analyze(2, {0, 2, 3}, {0, 2, 1}, "row out of range");
    analyze(2, {0, 2, 3}, {-1, 1, 1}, "negative row");
    analyze(2, {0, 3, 2}, {0, 1, 1}, "decreasing pointers");
    analyze(3, {0, 1, 2}, {0, 1}, "rectangular LDLT");
    solver.analyze(CSCView<double, int>{});
    status(solver, SolverStatus::InvalidInput, "empty view without pointers");
    std::cout << "PASS: status of invalid calls\n";
}

} // namespace

int main() {
    try {
        // Large enough for parallel substitution
        const auto spd = grid(90, 4.0);
        if (omp_get_thread_limit() >= 4) {
            SolverOptions o;
            o.threads = 4;
            Solver solver;
            solver.set_options(o);
            solver.analyze(spd);
            solver.factorize(spd);
            require(solver.statistics().solve_tasks > 1, "the matrix is too small for a parallel solve");
        }
        check_method(spd, Factorization::LLT, "LLT");
        check_method(spd, Factorization::LDLT, "LDLT");
        check_method(grid(60, 2.3), Factorization::LDLT, "LDLT, indefinite");
        check_method(unsymmetric(30), Factorization::LU, "LU");
        check_method(unsymmetric(30), Factorization::QR, "QR");
        check_view<double, int>();
        check_view<double, std::int64_t>();
        check_view<double, std::size_t>();
        check_view<float, short>();
        std::cout << "PASS: views\n";
        check_singular();
        check_least_squares();
        check_invalid();
        for (auto type : {Factorization::LLT, Factorization::LDLT, Factorization::LU, Factorization::QR}) {
            SolverOptions o;
            o.type = type;
            Solver solver;
            solver.set_options(o);
            const int ptr = 0;
            const CSCView<double, int> empty{0, 0, &ptr, nullptr, nullptr};
            solver.analyze(empty);
            solver.factorize(empty);
            solver.solve(std::vector<double>{});
            success(solver, "empty matrix");
        }
        std::cout << "PASS: empty matrix\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
