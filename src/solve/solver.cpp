/**
 * @file solver.cpp
 * @brief Connects ordering, analysis and factorization for Solver.
 */
#include "femf/solver.h"
#include "femf/ordering.h"
#include "femf/profile.h"
#include "solve/matrix/permuted_pattern.h"

#include <algorithm>
#include <stdexcept>

namespace mf {

namespace {

bool complete(const Matrix& a) {
    return a.n >= 0 && a.ptr.size() == static_cast<std::size_t>(a.n) + 1 && a.row.size() == a.value.size() &&
           a.ptr.back() == a.row.size();
}

bool complete(const GeneralMatrix& a) {
    return a.n >= 0 && a.rows() >= 0 && a.ptr.size() == static_cast<std::size_t>(a.n) + 1 &&
           a.row.size() == a.value.size() && a.ptr.back() == a.row.size();
}

bool lower_triangle(const Matrix& a) {
    for (int c = 0; c < a.n; ++c) {
        // The rows are sorted, analyze checks that
        if (a.ptr[c] < a.ptr[c + 1] && a.row[a.ptr[c]] < c) { return false; }
    }
    return true;
}

// The columns are visited in ascending order. So the entries of a row are found
// one after the other in the column with the same number. The pattern is valid.
bool exactly_symmetric(const GeneralMatrix& a) {
    if (!a.square()) { return false; }
    auto next = a.ptr;
    for (int c = 0; c < a.n; ++c) {
        for (auto p = a.ptr[c]; p < a.ptr[c + 1]; ++p) {
            const int r = a.row[p];
            if (next[r] >= a.ptr[r + 1] || a.row[next[r]] != c || a.value[next[r]] != a.value[p]) { return false; }
            ++next[r];
        }
    }
    return true;
}

bool all_finite(const double* x, std::size_t count) {
    return std::all_of(x, x + count, [](double value) { return std::isfinite(value); });
}

} // namespace

void Solver::set_options(const SolverOptions& options) {
    const bool same = options.type == options_.type && options.ordering == options_.ordering &&
                      options.triangle == options_.triangle &&
                      (options.type != Factorization::QR || options.supernode_size == options_.supernode_size);
    if (options.type != options_.type) { factor_.reset(); }
    options_ = options;
    if (!same) {
        factorized_ = analyzed_ = false;
        fail(SolverStatus::NotInitialized, "The options need a new analysis");
    }
}

Solver::Entries Solver::view_entries() const {
    if (!symmetric_method()) { return Entries::All; }
    return options_.triangle == Triangle::Lower ? Entries::Lower : Entries::Upper;
}

void Solver::fail(SolverStatus status, const char* message) const {
    status_  = status;
    message_ = message;
}

bool Solver::valid_options() {
    const auto& o = options_;
    const bool  pivoted = o.type == Factorization::LDLT || o.type == Factorization::LU;
    const bool  valid = o.threads >= 1 && o.block_size >= 0 && o.block_size <= 256 &&
                       !(o.type == Factorization::LDLT && o.block_size == 1) &&
                       o.supernode_size >= 0 && o.supernode_size <= 256 &&
                       std::isfinite(o.rank_tolerance) && o.rank_tolerance >= 0.0 &&
                       (!pivoted || (o.rank_tolerance > 0.0 && o.pivot_tolerance > 0.0 && o.pivot_tolerance <= 0.5));
    if (!valid) { fail(SolverStatus::InvalidInput, "Invalid solver options"); }
    return valid;
}

void Solver::analyze(const Matrix& matrix) {
    analyzed_ = factorized_ = false;
    if (!complete(matrix)) { return fail(SolverStatus::InvalidInput, "The arrays of the matrix do not fit together"); }
    analyze(matrix.n, matrix.n, matrix.ptr.data(), matrix.row.data(), Entries::Lower);
    if (analyzed_ && !lower_triangle(matrix)) {
        analyzed_ = false;
        fail(SolverStatus::InvalidInput, "Matrix must contain only the lower triangle");
    }
}

void Solver::analyze(const GeneralMatrix& matrix) {
    analyzed_ = factorized_ = false;
    if (!complete(matrix)) { return fail(SolverStatus::InvalidInput, "The arrays of the matrix do not fit together"); }
    analyze(matrix.rows(), matrix.n, matrix.ptr.data(), matrix.row.data(), symmetric_method() ? Entries::Lower : Entries::All);
    if (analyzed_ && symmetric_method() && !exactly_symmetric(matrix)) {
        analyzed_ = false;
        fail(SolverStatus::InvalidInput, "LLT and LDLT need a symmetric matrix");
    }
}

void Solver::factorize(const Matrix& matrix) {
    factorized_ = false;
    if (!complete(matrix)) { return fail(SolverStatus::InvalidInput, "The arrays of the matrix do not fit together"); }
    factorize(matrix.n, matrix.n, matrix.ptr.data(), matrix.row.data(), matrix.value.data(), Entries::Lower);
}

void Solver::factorize(const GeneralMatrix& matrix) {
    factorized_ = false;
    if (!complete(matrix)) { return fail(SolverStatus::InvalidInput, "The arrays of the matrix do not fit together"); }
    if (analyzed_ && symmetric_method() && matrix.ptr == input_ptr_ && matrix.row == input_row_ && !exactly_symmetric(matrix)) {
        return fail(SolverStatus::InvalidInput, "LLT and LDLT need a symmetric matrix");
    }
    factorize(matrix.rows(), matrix.n, matrix.ptr.data(), matrix.row.data(), matrix.value.data(),
              symmetric_method() ? Entries::Lower : Entries::All);
}

/**
 * Order the checked input pattern and build the plan of the method.
 *
 * The permuted matrix gets its pattern here and its values in factorize. LLT
 * uses the lower triangle, the other methods use both halves.
 */
void Solver::analyze_pattern(Entries entries) {
    if (!valid_options()) { return; }
    const bool qr = options_.type == Factorization::QR;
    if (rows_ != cols_ && (!qr || entries != Entries::All)) {
        return fail(SolverStatus::InvalidInput, "LLT, LDLT and LU need a square matrix");
    }
    fail(SolverStatus::NotInitialized, "The analysis was interrupted");
    entries_ = entries;
    order_.clear();
    lower_       = {};
    general_     = {};
    symbolic_    = {};
    qr_symbolic_ = {};
    Profile* const profile = options_.profile;
    Stopwatch watch(profile);

    // Used input entries in new coordinates, in both halves if mirror is set
    std::vector<int> inverse(std::max(rows_, cols_));
    std::iota(inverse.begin(), inverse.end(), 0);
    const auto each = [&](bool mirror, bool fold) {
        return [&, mirror, fold](auto visit) {
            for (int c = 0; c < cols_; ++c) {
                for (auto p = input_ptr_[c]; p < input_ptr_[c + 1]; ++p) {
                    const int r = input_row_[p];
                    if ((entries == Entries::Lower && r < c) || (entries == Entries::Upper && r > c)) { continue; }
                    const int i = inverse[r];
                    const int j = inverse[c];
                    if (fold) { visit(std::max(i, j), std::min(i, j), p); }
                    else { visit(i, j, p); }
                    if (mirror && r != c) { visit(j, i, p); }
                }
            }
        };
    };
    const auto build = [&](auto& matrix, bool mirror, bool fold) {
        matrix.n = cols_;
        build_pattern(rows_, cols_, matrix.ptr, matrix.row, source_, each(mirror, fold));
        matrix.value.assign(matrix.row.size(), 0.0);
    };
    const bool mirror = entries != Entries::All;
    general_.m = rows_;

    if (qr) {
        // QR orders the columns itself
        build(general_, mirror, false);
        QROptions o;
        o.ordering = options_.ordering == Ordering::Natural ? QROrdering::Natural : QROrdering::NestedDissection;
        o.threads  = options_.threads;
        o.profile  = profile;
        if (options_.supernode_size > 0) { o.supernode_size = options_.supernode_size; }
        qr_symbolic_ = QRSymbolic::analyze(general_, o);
        watch.lap(Phase::Analyze);
    } else {
        // Lower triangle of the pattern in the current coordinates
        const auto graph = [&]() -> Matrix {
            if (!mirror) {
                build(general_, false, false);
                return general_.ordering_graph();
            }
            Matrix lower;
            build(lower, false, true);
            return lower;
        };
        order_.resize(cols_);
        if (options_.ordering == Ordering::Natural) { std::iota(order_.begin(), order_.end(), 0); }
        else { order_ = nested_dissection(graph(), options_.threads, profile); }
        for (int i = 0; i < cols_; ++i) { inverse[order_[i]] = i; }
        watch.lap(Phase::Order);
        lower_ = graph();
        watch.lap(Phase::Permute);
        symbolic_ = Symbolic::analyze(lower_, options_.threads);
        watch.lap(Phase::Analyze);
        if (options_.type != Factorization::LLT) {
            lower_ = {};
            if (mirror) { build(general_, true, false); }
            watch.lap(Phase::Permute);
        }
    }
    analyzed_ = true;
    status_   = SolverStatus::Success;
    message_.clear();
}

void Solver::factorize_values() {
    fail(SolverStatus::NotInitialized, "The factorization was interrupted");
    if (!factor_) { factor_.emplace(); }
    try {
        const PhaseScope scope(options_.profile, Phase::Factor);
        if (options_.type == Factorization::QR) {
            QROptions o;
            o.threads        = options_.threads;
            o.rank_tolerance = options_.rank_tolerance;
            o.profile        = options_.profile;
            if (options_.block_size > 0) { o.block_size = options_.block_size; }
            factor_->factorize(general_, qr_symbolic_, o);
        } else if (options_.type == Factorization::LLT) {
            factor_->factorize(lower_, symbolic_, options_);
        } else {
            factor_->factorize(general_, symbolic_, options_);
        }
    } catch (const std::runtime_error& error) {
        // The input has been checked, so only the numbers can be the reason
        return fail(SolverStatus::NumericalIssue, error.what());
    }
    factor_->reserve(workspace_);
    rhs_.resize(rows_);
    solution_.resize(cols_);
    factorized_ = true;
    status_     = SolverStatus::Success;
    message_.clear();
}

std::vector<double> Solver::solve(const std::vector<double>& rhs) const {
    std::vector<double> result(cols_);
    solve(std::span<const double>(rhs), std::span<double>(result));
    if (status_ != SolverStatus::Success) { result.clear(); }
    return result;
}

void Solver::solve(std::span<const double> rhs, std::span<double> result) const {
    if (factorized_ && (rhs.size() != static_cast<std::size_t>(rows_) || result.size() != static_cast<std::size_t>(cols_))) {
        return fail(SolverStatus::InvalidInput, "The vectors do not fit the matrix");
    }
    solve(rhs.data(), result.data(), 1);
}

void Solver::solve(const double* rhs, double* result, int nrhs, std::size_t ldb, std::size_t ldx) const {
    if (!factorized_) {
        // Keep the reason if the factorization failed
        if (status_ == SolverStatus::Success) { fail(SolverStatus::NotInitialized, "Call factorize before solve"); }
        return;
    }
    const auto rows = static_cast<std::size_t>(rows_);
    const auto cols = static_cast<std::size_t>(cols_);
    if (ldb == 0) { ldb = rows; }
    if (ldx == 0) { ldx = cols; }
    if (nrhs < 0 || ldb < rows || ldx < cols || (nrhs > 0 && ((rows > 0 && !rhs) || (cols > 0 && !result)))) {
        return fail(SolverStatus::InvalidInput, "Invalid right-hand sides or leading dimensions");
    }
    // Checked first, so invalid input changes no column
    for (int j = 0; j < nrhs; ++j) {
        if (!all_finite(rhs + static_cast<std::size_t>(j) * ldb, rows)) {
            return fail(SolverStatus::InvalidInput, "A right-hand side has a value that is not finite");
        }
    }
    const PhaseScope scope(options_.profile, Phase::Solve);
    status_ = SolverStatus::Success;
    message_.clear();
    for (int j = 0; j < nrhs; ++j) {
        solve_column(rhs + static_cast<std::size_t>(j) * ldb, result + static_cast<std::size_t>(j) * ldx);
    }
}

// Solve in permuted coordinates. The input is copied first, so it may be the result.
void Solver::solve_column(const double* rhs, double* result) const {
    const bool permuted = !order_.empty();
    for (int i = 0; i < rows_; ++i) { rhs_[i] = rhs[permuted ? order_[i] : i]; }
    try {
        factor_->solve(rhs_, solution_, workspace_);
        if (!all_finite(solution_.data(), solution_.size())) { throw std::runtime_error("The solution is not finite"); }
    } catch (const std::runtime_error& error) {
        if (status_ == SolverStatus::Success) { fail(SolverStatus::NumericalIssue, error.what()); }
        std::fill_n(result, cols_, std::numeric_limits<double>::quiet_NaN());
        return;
    }
    for (int i = 0; i < cols_; ++i) { result[permuted ? order_[i] : i] = solution_[i]; }
}

int Solver::rank() const {
    if (!factorized_) { return 0; }
    const auto s = factor_->statistics();
    return options_.type == Factorization::QR ? s.estimated_rank : s.rank;
}

FactorStatistics Solver::statistics() const { return factorized_ ? factor_->statistics() : FactorStatistics{}; }

std::optional<Inertia> Solver::inertia() const {
    if (!factorized_ || !symmetric_method()) { return std::nullopt; }
    const auto s = factor_->statistics();
    return Inertia{s.positive_directions, s.negative_directions, cols_ - s.rank};
}

} // namespace mf
