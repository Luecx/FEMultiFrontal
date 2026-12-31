/**
 * @file pivot_driver.cpp
 * @brief Runs the rank-aware LDLT/LU modes without changing the SPD benchmark.
 *
 * Manufactured loads exercise general multiplication and numerical permutation
 * bookkeeping. Rank-deficient solutions are verified by residual rather than
 * compared to a nonunique manufactured vector. General input values are never
 * passed through the symmetric importer.
 */
#include "pivot_driver.h"
#include "factor.h"
#include "ordering.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <cstdint>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

namespace mf {
namespace {
// CPU time consumed by the process (user + kernel, across all threads).
// Unlike steady_clock, this excludes time when the process is descheduled.
double process_cpu_seconds() {
#if defined(_WIN32)
    FILETIME creation, exit, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user)) {
        throw std::runtime_error("GetProcessTimes failed");
    }
    const auto ticks = [](const FILETIME& t) {
        return (static_cast<unsigned long long>(t.dwHighDateTime) << 32) | t.dwLowDateTime;
    };
    return (ticks(kernel) + ticks(user)) * 1e-7;
#elif defined(CLOCK_PROCESS_CPUTIME_ID)
    timespec t{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t) != 0) {
        throw std::runtime_error("CLOCK_PROCESS_CPUTIME_ID failed");
    }
    return static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_nsec) * 1e-9;
#else
    const auto ticks = std::clock();
    if (ticks == static_cast<std::clock_t>(-1)) {
        throw std::runtime_error("Process CPU clock unavailable");
    }
    return static_cast<double>(ticks) / CLOCKS_PER_SEC;
#endif
}
} // namespace

/**
 * Execute explicit pivoted modes and report their declared numerical policy.
 *
 * PSD is an assertion checked against the computed symmetric inertia estimate.
 * General includes every nonsymmetric sign pattern; positivity of its symmetric
 * part is not used to choose Cholesky. The input and matrix graph are distinct.
 */
int run_pivot_driver(int argc, char** argv, OutputFormat output) {
    const bool text = output == OutputFormat::Text;
    // Parse robust-mode settings independently of SPD-only kernel experiments
    std::string matrix_type = "symmetric";
    std::string ordering = "nd";
    int repeat = 1;
    int threads = 1;
    double rank_tolerance = default_rank_tolerance;
    double pivot_tolerance = default_pivot_tolerance;
    int ldlt_block_size = 64;
    int ldlt_supernode_size = 96;
    bool analyze_only = false;
    bool accurate_rank = false;
    for (int i = 2; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--matrix-type" && i + 1 < argc) { matrix_type = argv[++i]; }
        else if (option == "--ordering" && i + 1 < argc) { ordering = argv[++i]; }
        else if (option == "--repeat" && i + 1 < argc) { repeat = std::stoi(argv[++i]); }
        else if (option == "--threads" && i + 1 < argc) { threads = std::stoi(argv[++i]); }
        else if (option == "--rank-tolerance" && i + 1 < argc) { rank_tolerance = std::stod(argv[++i]); }
        else if (option == "--pivot-tolerance" && i + 1 < argc) { pivot_tolerance = std::stod(argv[++i]); }
        else if ((option == "--ldlt-block-size" || option == "--block-size") && i + 1 < argc) { ldlt_block_size = std::stoi(argv[++i]); }
        else if ((option == "--ldlt-supernode-size" || option == "--supernode-size") && i + 1 < argc) { ldlt_supernode_size = std::stoi(argv[++i]); }
        else if (option == "--analyze-only") { analyze_only = true; }
        else if (option == "--accurate-rank") { accurate_rank = true; }
        else { throw std::runtime_error("Unsupported or incomplete pivoted-mode option: " + option); }
    }
    const bool symmetric = matrix_type == "symmetric" || matrix_type == "psd";
    if ((!symmetric && matrix_type != "general") || repeat < 1 || threads < 1) {
        throw std::runtime_error("Expected matrix-type spd/symmetric/psd/general and positive repeat/threads");
    }
    if (accurate_rank && !symmetric) { throw std::runtime_error("--accurate-rank needs matrix-type symmetric or psd"); }
    if (ldlt_block_size < 2 || ldlt_block_size > 256) {
        throw std::runtime_error("--ldlt-block-size must be in [2,256]");
    }
    if (ldlt_supernode_size < 0 || ldlt_supernode_size > 256) {
        throw std::runtime_error("--ldlt-supernode-size must be 0 or in [1,256]");
    }
    if (ordering != "natural" && ordering != "nd") {
        throw std::runtime_error("Invalid ordering; expected nd or natural");
    }

    // Select storage before import: a GENERAL numerical operator is never folded
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    // The symmetric importer has already validated and canonicalized
    // the lower triangle. Reuse that exact structural graph rather than
    // expanding it and globally sorting both halves again.
    Matrix graph;
    const auto matrix = [&]() {
        if (symmetric) {
            graph=Matrix::read(argv[1]);
            auto full=GeneralMatrix::from_symmetric(graph);
            return full;
        }
        return GeneralMatrix::read(argv[1]);
    }();
    const auto loaded = Clock::now();
    if (!symmetric) { graph=matrix.ordering_graph(); }
    const auto graph_built = Clock::now();
    std::vector<int> order(matrix.n);
    if (ordering == "nd") { order = nested_dissection(graph, threads); }
    else { std::iota(order.begin(), order.end(), 0); }
    const auto ordered = Clock::now();
    const auto permuted = symmetric ? matrix.permute_symmetric(order) : matrix.permute(order, order);
    const auto permuted_at = Clock::now();
    const auto symbolic_graph = [&]() {
        if (!symmetric) { return permuted.ordering_graph(); }
        // P A P^T remains symmetric, with sorted full CSC columns.
        // Its lower triangle is exactly the structural union. Symbolic
        // analysis reads only ptr/row, never numerical values.
        Matrix lower;
        lower.n=permuted.n;
        lower.ptr.reserve(static_cast<std::size_t>(lower.n)+1);
        lower.row.reserve(graph.row.size());
        lower.ptr.push_back(0);
        for (int c=0;c<lower.n;++c) {
            const auto begin=permuted.row.begin()+permuted.ptr[c];
            const auto end=permuted.row.begin()+permuted.ptr[c+1];
            const auto first=std::lower_bound(begin,end,c);
            lower.row.insert(lower.row.end(),first,end);
            lower.ptr.push_back(lower.row.size());
        }
        return lower;
    }();
    const auto symbolic_graph_at = Clock::now();
    const auto symbolic = Symbolic::analyze(symbolic_graph, threads);
    const auto analyzed = Clock::now();
    auto elapsed = [](Clock::time_point begin, Clock::time_point end) {
        return std::chrono::duration<double>(end - begin).count();
    };
    std::cout << std::unitbuf << std::setprecision(9);
    Report report(std::cout);
    if (text) {
        report.title(symmetric ? "FEMultiFrontal: LDLT factorization" : "FEMultiFrontal: LU factorization");
        report.section("Matrix");
        report.field("File", argv[1]);
        report.field("Size", Report::dimensions(matrix.n, matrix.n));
        report.field("Nonzeros", Report::count(matrix.row.size()));
        report.section("Analysis");
        report.field("Ordering", ordering == "nd" ? "nested dissection" : "natural");
        report.field("Factor nonzeros", Report::count(symbolic.row.size()), "before pivoting");
        report.field("Largest front", Report::count(symbolic.max_front), "before pivoting");
        report.field("Operations", Report::operations(symbolic.factor_flops));
        report.field("Time", Report::seconds(elapsed(loaded, analyzed)),
                     "ordering " + Report::seconds(elapsed(graph_built, ordered)) +
                     ", reading the file " + Report::seconds(elapsed(start, loaded)));
    } else {
        std::cout << "solver=pivoted_multifrontal matrix_type=" << matrix_type << " threads=" << threads << '\n'
                  << "matrix_n=" << matrix.n << " full_nnz=" << matrix.row.size() << " ordering=" << ordering << '\n'
                  << "load_s=" << elapsed(start, loaded) << " graph_ordering_s=" << elapsed(loaded, ordered)
                  << " permutation_symbolic_s=" << elapsed(ordered, analyzed) << '\n'
                  << "graph_build_s=" << elapsed(loaded, graph_built)
                  << " ordering_s=" << elapsed(graph_built, ordered)
                  << " matrix_permute_s=" << elapsed(ordered, permuted_at)
                  << " permuted_graph_s=" << elapsed(permuted_at, symbolic_graph_at)
                  << " symbolic_s=" << elapsed(symbolic_graph_at, analyzed)
                  << " preparation_s=" << elapsed(loaded, analyzed) << '\n'
                  << "symbolic_nnz=" << symbolic.row.size()
                  << " symbolic_max_front=" << symbolic.max_front
                  << " symbolic_flops=" << symbolic.factor_flops << '\n'
                  << "scaling=sqrt_row_column_max rank_tolerance=" << rank_tolerance
                  << " pivot_tolerance=" << pivot_tolerance << " rank_method=threshold_front_pivots\n";
    }
    if (analyze_only) {
        // Hash structural output outside preparation timing, so equal fill
        // counts alone cannot conceal changed permutations or frontal rows.
        std::uint64_t hash=14695981039346656037ull;
        auto mix_range=[&](const auto& range) {
            for (const auto x : range) {
                hash^=static_cast<std::uint64_t>(x);
                hash*=1099511628211ull;
            }
        };
        mix_range(order);
        mix_range(permuted.ptr);
        mix_range(permuted.row);
        mix_range(symbolic.ptr);
        mix_range(symbolic.row);
        mix_range(symbolic.parent);
        mix_range(symbolic.reuse_child);
        mix_range(symbolic.postorder);
        if (text) { report.field("Structure hash", std::to_string(hash)); }
        else { std::cout << "preparation_hash=" << hash << '\n'; }
        return 0;
    }

    // Build the same nonconstant manufactured load in original matrix coordinates
    std::vector<double> exact(matrix.n);
    for (int i = 0; i < matrix.n; ++i) { exact[i] = std::sin(0.17 * i) + 0.5 * std::cos(0.031 * i); }
    const auto rhs = matrix.multiply(exact);
    std::vector<double> permuted_rhs(matrix.n);
    for (int i = 0; i < matrix.n; ++i) { permuted_rhs[i] = rhs[order[i]]; }
    Factor factor;
    FactorOptions options;
    options.type=symmetric ? Factorization::LDLT : Factorization::LU;
    options.rank_tolerance=rank_tolerance;
    options.pivot_tolerance=pivot_tolerance;
    options.threads=threads;
    options.block_size=ldlt_block_size;
    options.supernode_size=ldlt_supernode_size;
    options.accurate_rank=accurate_rank;
    FactorStatistics stats;
    std::vector<double> totals;
    if (text) {
        report.section("Factorization and solve, " + std::to_string(threads) + (threads == 1 ? " thread" : " threads"));
        if (repeat > 1) { report.header({"Run", "Factor", "Solve", "Total", "Residual"}); }
    }
    for (int trial = 0; trial < repeat; ++trial) {
        const auto begin = Clock::now();
        const double cpu_begin = process_cpu_seconds();
        factor.factorize(permuted, symbolic,options);
        const double cpu_factored = process_cpu_seconds();
        const auto factored = Clock::now();
        stats=factor.statistics();
        if (matrix_type == "psd" && stats.negative_directions != 0) {
            throw std::runtime_error("The declared PSD matrix has negative pivot directions");
        }
        // A single run reports each step as soon as it is done
        if (text && repeat == 1) {
            report.field("Factor", Report::seconds(elapsed(begin, factored)),
                         accurate_rank ? "accurate rank " + Report::seconds(factor.nullspace().seconds) : "");
        }
        const auto solve_begin = Clock::now();
        const double cpu_solve_begin = process_cpu_seconds();
        const auto solution = factor.solve(permuted_rhs);
        const double cpu_solved = process_cpu_seconds();
        const auto solved = Clock::now();
        totals.push_back(elapsed(begin, solved));

        // Verify the complete original operator; singular solutions need not equal exact
        std::vector<double> x(matrix.n);
        for (int i = 0; i < matrix.n; ++i) { x[order[i]] = solution[i]; }
        const auto product = matrix.multiply(x);
        long double residual = 0.0L;
        long double norm = 0.0L;
        for (int i = 0; i < matrix.n; ++i) {
            const long double difference = static_cast<long double>(product[i]) - rhs[i];
            residual += difference * difference;
            norm += static_cast<long double>(rhs[i]) * rhs[i];
        }
        const long double relative = norm > 0.0L ? std::sqrt(residual / norm) : std::sqrt(residual);
        if (text && repeat == 1) {
            report.field("Solve", Report::seconds(elapsed(solve_begin, solved)));
            report.field("Residual", Report::scientific(static_cast<double>(relative)), "relative");
        } else if (text) {
            report.row({std::to_string(trial + 1), Report::seconds(elapsed(begin, factored)),
                        Report::seconds(elapsed(factored, solved)), Report::seconds(totals.back()),
                        Report::scientific(static_cast<double>(relative))});
        } else {
            std::cout << "trial=" << trial + 1 << " factor_s=" << elapsed(begin, factored)
                      << " solve_s=" << elapsed(factored, solved) << " numeric_total_s=" << totals.back()
                      << " factor_cpu_s=" << cpu_factored-cpu_begin
                      << " solve_cpu_s=" << cpu_solved-cpu_solve_begin
                      << " numeric_cpu_s=" << (cpu_factored-cpu_begin)+(cpu_solved-cpu_solve_begin)
                      << " rank_estimate=" << stats.rank << " nullity_estimate=" << matrix.n - stats.rank
                      << " solution_unique=" << int(stats.rank == matrix.n) << " max_front=" << stats.maximum_front
                      << " delayed_candidates=" << stats.delayed_candidates << " pivots_2x2=" << stats.two_by_two_pivots
                      << " relative_residual=" << relative;
            if (accurate_rank) {
                const auto& nullspace = factor.nullspace();
                std::cout << " first_rank_estimate=" << stats.estimated_rank
                          << " nullspace_s=" << nullspace.seconds
                          << " nullspace_iterations=" << nullspace.iterations
                          << " largest_zero_eigenvalue=" << nullspace.largest_zero
                          << " smallest_nonzero_eigenvalue=" << nullspace.smallest_nonzero;
            }
            if (symmetric) {
                std::cout << " inertia_positive=" << stats.positive_directions << " inertia_negative=" << stats.negative_directions
                          << " inertia_zero=" << matrix.n - stats.rank;
            }
            std::cout << '\n';
        }
        if (!std::isfinite(relative) || relative > std::max(1e-8, 100.0 * rank_tolerance)) {
            throw std::runtime_error("Pivoted benchmark residual failed");
        }
    }
    std::sort(totals.begin(), totals.end());
    const std::size_t middle = totals.size() / 2;
    const double median = totals.size() % 2 ? totals[middle] : 0.5 * (totals[middle - 1] + totals[middle]);
    if (text) {
        if (repeat > 1) { report.row({"Median", "", "", Report::seconds(median)}); }
        report.section("Rank");
        report.field("Rank", Report::count(stats.rank) + " of " + Report::count(matrix.n),
                     accurate_rank ? "first estimate " + Report::count(stats.estimated_rank) : "estimated from the pivots");
        report.field("Nullspace", Report::count(matrix.n - stats.rank));
        if (accurate_rank) {
            report.field("Time", Report::seconds(factor.nullspace().seconds), "part of the factor time");
            report.field("Iterations", std::to_string(factor.nullspace().iterations));
            // The gap shows whether the rank depends on the tolerance
            const auto& nullspace = factor.nullspace();
            if (nullspace.dimension > 0) {
                report.field("Largest zero", Report::scientific(nullspace.largest_zero), "upper bound, for the scaled matrix");
            }
            if (nullspace.smallest_nonzero > 0.0) {
                report.field("Next eigenvalue", Report::scientific(nullspace.smallest_nonzero), "upper bound");
            }
        }
        report.field("Rank tolerance", Report::scientific(rank_tolerance));
        report.section("Pivots");
        if (symmetric) {
            report.field("Positive", Report::count(stats.positive_directions));
            report.field("Negative", Report::count(stats.negative_directions));
            report.field("2x2 pivots", Report::count(stats.two_by_two_pivots));
        }
        report.field("Delayed", Report::count(stats.delayed_candidates));
        report.field("Largest front", Report::count(stats.maximum_front));
        return 0;
    }
    if (symmetric) {
        std::cout << "ldlt_block_size=" << ldlt_block_size
                  << " ldlt_supernode_size="
                  << (ldlt_supernode_size == 0 ? 96 : ldlt_supernode_size)
                  << " solve_tasks=" << stats.solve_tasks
                  << " normalized_pivots=" << stats.normalized_panel_pivots
                  << " blocked_panels=" << stats.blocked_panels
                  << " supernodes=" << stats.fronts
                  << " relaxed_groups=" << stats.relaxed_groups
                  << " fast_pivots=" << stats.fast_path_pivots
                  << " fallback_searches=" << stats.fallback_searches << '\n';
    }
    std::cout << "median_numeric_s=" << median << '\n';
    return 0;
}

} // namespace mf
