/**
 * @file main.cpp
 * @brief mfsolve: factorize one matrix, solve one system and report the result.
 */
#include "cli/options.h"
#include "cli/report.h"
#include "femf/factor.h"
#include "femf/general_matrix.h"
#include "femf/matrix.h"
#include "femf/ordering.h"
#include "femf/profile.h"
#include "femf/symbolic.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf::cli {
namespace {

const char* name(Factorization method) {
    switch (method) {
        case Factorization::LLT:  return "LLT";
        case Factorization::LDLT: return "LDLT";
        case Factorization::LU:   return "LU";
        case Factorization::QR:   return "QR";
    }
    return "";
}

bool is_symmetric(Factorization method) { return method == Factorization::LLT || method == Factorization::LDLT; }

void convert(const Options& options) {
    namespace fs = std::filesystem;
    if (options.matrix == options.convert_to ||
        (fs::exists(options.convert_to) && fs::equivalent(options.matrix, options.convert_to))) {
        throw std::runtime_error("Conversion input and output must differ");
    }
    if (is_symmetric(options.method)) { Matrix::read(options.matrix).write_binary(options.convert_to); }
    else { GeneralMatrix::read(options.matrix).write_binary(options.convert_to); }
    std::cout << "Converted " << options.matrix << " to " << options.convert_to << '\n';
}

// A symmetric matrix is stored as its lower triangle, a general one completely
int rows(const Matrix& a) { return a.n; }
int rows(const GeneralMatrix& a) { return a.rows(); }
Matrix permute(const Matrix& a, const std::vector<int>& order) { return a.permute(order); }
GeneralMatrix permute(const GeneralMatrix& a, const std::vector<int>& order) { return a.permute(order, order); }
const Matrix& graph(const Matrix& a) { return a; }
Matrix graph(const GeneralMatrix& a) { return a.ordering_graph(); }

// LLT, LDLT and LU with an ordering and a symbolic plan for square matrices
template<class SparseMatrix>
struct SquareSystem {
    const SparseMatrix& a;
    std::vector<int>    order;
    SparseMatrix        permuted;
    Symbolic            symbolic;

    void analyze(const Options& options, Profile& steps, Profile* detail) {
        Stopwatch watch(&steps);
        order.resize(a.n);
        if (options.natural) { std::iota(order.begin(), order.end(), 0); }
        else { order = nested_dissection(graph(a), options.threads, detail); }
        watch.lap(Phase::Order);
        permuted = permute(a, order);
        watch.lap(Phase::Permute);
        symbolic = Symbolic::analyze(graph(permuted), options.threads);
        watch.lap(Phase::Analyze);
    }

    std::size_t factor_nonzeros() const { return symbolic.row.size(); }
    std::size_t largest_front() const { return symbolic.max_front; }
    double      operations() const { return symbolic.factor_flops; }

    void factorize(Factor& factor, const Options& options, Profile* detail) const {
        FactorOptions o;
        o.type           = options.method;
        o.threads        = options.threads;
        o.block_size     = options.block_size;
        o.supernode_size = options.supernode_size;
        o.profile        = detail;
        if (options.rank_tolerance > 0.0) { o.rank_tolerance = options.rank_tolerance; }
        if (options.pivot_tolerance > 0.0) { o.pivot_tolerance = options.pivot_tolerance; }
        factor.factorize(permuted, symbolic, o);
    }

    std::vector<double> solve(Factor& factor, const std::vector<double>& rhs) const {
        std::vector<double> b(rhs.size()), x(rhs.size());
        for (std::size_t i = 0; i < b.size(); ++i) { b[i] = rhs[order[i]]; }
        const auto y = factor.solve(b);
        for (std::size_t i = 0; i < x.size(); ++i) { x[order[i]] = y[i]; }
        return x;
    }
};

// QR orders the columns itself
struct QRSystem {
    const GeneralMatrix& a;
    QRSymbolic           symbolic;
    QROptions            qr;
    bool                 minimum_norm = false;

    void analyze(const Options& options, Profile& steps, Profile* detail) {
        Stopwatch watch(&steps);
        qr.ordering = options.natural ? QROrdering::Natural : QROrdering::NestedDissection;
        qr.threads  = options.threads;
        qr.profile  = detail;
        qr.rank_tolerance = options.rank_tolerance;
        if (options.block_size > 0) { qr.block_size = options.block_size; }
        if (options.supernode_size > 0) { qr.supernode_size = options.supernode_size; }
        minimum_norm = options.minimum_norm;
        symbolic = QRSymbolic::analyze(a, qr);
        watch.lap(Phase::Analyze);
    }

    std::size_t factor_nonzeros() const { return symbolic.r_ptr.back(); }
    std::size_t largest_front() const { return symbolic.max_columns; }
    double      operations() const { return symbolic.factor_flops; }

    void factorize(Factor& factor, const Options&, Profile*) const {
        factor.factorize(a, symbolic, qr);
        if (minimum_norm) { factor.qr().prepare_minimum_norm(); }
    }

    std::vector<double> solve(Factor& factor, const std::vector<double>& rhs) const {
        return minimum_norm ? factor.qr().solve_minimum_norm(rhs) : factor.solve(rhs);
    }
};

double norm(const std::vector<double>& x) {
    long double sum = 0.0L;
    for (double value : x) { sum += static_cast<long double>(value) * value; }
    return static_cast<double>(std::sqrt(sum));
}

template<class SparseMatrix>
double relative_residual(const SparseMatrix& a, const std::vector<double>& x, const std::vector<double>& rhs) {
    auto difference = a.multiply(x);
    for (std::size_t i = 0; i < difference.size(); ++i) { difference[i] -= rhs[i]; }
    const double scale = norm(rhs);
    return scale > 0.0 ? norm(difference) / scale : norm(difference);
}

template<class System>
void run(System system, const Options& options, Profile& steps) {
    Report report(std::cout, options.output);
    Profile detail;
    Profile* const measure = options.profile ? &detail : nullptr;
    const auto& a = system.a;
    const auto method = options.method;

    report.title(std::string("FEMultiFrontal: ") + name(method) + " factorization");
    report.section("Matrix");
    report.text("File", "file", options.matrix);
    report.text("Size", nullptr, Report::format_count(rows(a)) + " x " + Report::format_count(a.n));
    report.count(nullptr, "rows", rows(a));
    report.count(nullptr, "columns", a.n);
    report.count("Nonzeros", "nonzeros", a.row.size(), is_symmetric(method) ? "lower triangle" : "");
    report.seconds("Read", "read_s", steps.seconds(Phase::Read));

    report.section("Analysis");
    system.analyze(options, steps, measure);
    const double order   = steps.seconds(Phase::Order);
    const double analyze = order + steps.seconds(Phase::Permute) + steps.seconds(Phase::Analyze);
    report.text("Ordering", "ordering", options.natural ? "natural" : "nested dissection");
    report.count("Factor nonzeros", "factor_nonzeros", system.factor_nonzeros(), "estimate without pivoting");
    report.count("Largest front", "largest_front", system.largest_front(), "estimate without pivoting");
    report.operations("Operations", "operations", system.operations());
    report.seconds("Time", "analyze_s", analyze, order > 0.0 ? "ordering " + Report::format_seconds(order) : "");
    if (options.analyze_only) {
        if (measure) { report.profile(detail); }
        return;
    }

    // Right-hand side of a known, not constant solution
    std::vector<double> exact(a.n);
    for (int i = 0; i < a.n; ++i) { exact[i] = std::sin(0.17 * i) + 0.5 * std::cos(0.031 * i); }
    const auto rhs = a.multiply(exact);

    report.section("Factorization and solve");
    report.text(nullptr, "method", name(method));
    report.count("Threads", "threads", options.threads);
    Factor factor;
    Stopwatch factor_watch(&steps);
    system.factorize(factor, options, measure);
    factor_watch.lap(Phase::Factor);
    report.seconds("Factor", "factor_s", steps.seconds(Phase::Factor));

    Stopwatch solve_watch(&steps);
    const auto x = system.solve(factor, rhs);
    solve_watch.lap(Phase::Solve);
    report.seconds("Solve", "solve_s", steps.seconds(Phase::Solve));
    const double residual = relative_residual(a, x, rhs);
    report.scientific("Relative residual", "residual", residual);

    const auto stats = factor.statistics();
    const int  full  = std::min(rows(a), a.n);
    report.section("Factor");
    report.count("Rank", "rank", stats.rank, "of " + Report::format_count(full));
    if (method == Factorization::QR) { report.count("Rank estimate", "rank_estimate", stats.estimated_rank, "with the rank tolerance"); }
    report.scientific("Smallest pivot", "smallest_pivot", stats.minimum_pivot);
    if (method == Factorization::LDLT) {
        report.count("Positive pivots", "positive_pivots", stats.positive_directions);
        report.count("Negative pivots", "negative_pivots", stats.negative_directions);
        report.count("2x2 pivots", "two_by_two_pivots", stats.two_by_two_pivots);
    }
    if (method == Factorization::LDLT || method == Factorization::LU) {
        report.count("Delayed pivots", "delayed_pivots", stats.delayed_candidates);
        report.count("Largest front", "largest_numeric_front", stats.maximum_front, "with delayed pivots");
    }
    if (measure) { report.profile(detail); }

    const double limit = std::max(1e-8, 100.0 * options.rank_tolerance);
    if (!std::isfinite(residual) || residual > limit) { throw std::runtime_error("The residual is too large"); }
}

template<class SparseMatrix>
SparseMatrix read(const Options& options, Profile& steps) {
    const PhaseScope scope(&steps, Phase::Read);
    return SparseMatrix::read(options.matrix);
}

void solve(const Options& options) {
    Profile steps;
    if (is_symmetric(options.method)) {
        const auto a = read<Matrix>(options, steps);
        run(SquareSystem<Matrix>{a, {}, {}, {}}, options, steps);
        return;
    }
    const auto a = read<GeneralMatrix>(options, steps);
    if (options.method == Factorization::QR) { run(QRSystem{a, {}, {}}, options, steps); }
    else { run(SquareSystem<GeneralMatrix>{a, {}, {}, {}}, options, steps); }
}

} // namespace
} // namespace mf::cli

int main(int argc, char** argv) {
    using namespace mf::cli;
    if (argc < 2) {
        std::cerr << usage;
        return 2;
    }
    try {
        const Options options = parse_options(argc, argv);
        if (options.help) { std::cout << usage; }
        else if (!options.convert_to.empty()) { convert(options); }
        else { solve(options); }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
