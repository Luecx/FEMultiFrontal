/**
 * @file solver.h
 * @brief Solve sparse systems without handling orderings and plans.
 */
#pragma once

#include "femf/csc_view.h"
#include "femf/factor.h"
#include "femf/solve_workspace.h"
#include "femf/solver_options.h"
#include "femf/solver_status.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace mf {

/**
 * @brief Ordering, symbolic analysis, factorization and solve in one object.
 *
 *     mf::Solver solver;
 *     solver.set_options(options);
 *     solver.analyze(matrix);
 *     solver.factorize(matrix);
 *     auto x = solver.solve(b);
 *     if (solver.info() != mf::SolverStatus::Success) { ... solver.message() ... }
 *
 * All vectors are in the coordinates of the matrix. The matrix is only read
 * during analyze and factorize. New values in the same pattern need only another
 * factorize, which reuses the analysis and the memory.
 *
 * Invalid input and numerical failures do not throw, info() and message() report
 * them. Exceptions are left for missing memory and errors in the solver itself.
 *
 * A successful factorization can have rank() < cols(). Its solve sets the free
 * variables to zero and fails if the right-hand side does not fit.
 *
 * The solves share one workspace and one status. One object must therefore not
 * be used by several threads at the same time.
 */
class Solver {
public:
    Solver() = default;
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;

    // A new method, ordering or triangle drops the analysis. Everything else is
    // used from the next factorize on.
    void set_options(const SolverOptions& options);
    const SolverOptions& options() const { return options_; }

    // Matrix is the lower triangle of a symmetric matrix, for every method.
    // LLT and LDLT need a GeneralMatrix that is exactly symmetric.
    void analyze(const Matrix& matrix);
    void analyze(const GeneralMatrix& matrix);
    template<class Scalar, class StorageIndex>
    void analyze(const CSCView<Scalar, StorageIndex>& matrix);

    // The pattern must be the one of analyze
    void factorize(const Matrix& matrix);
    void factorize(const GeneralMatrix& matrix);
    template<class Scalar, class StorageIndex>
    void factorize(const CSCView<Scalar, StorageIndex>& matrix);

    // QR gives a least-squares solution. Empty if the solve failed.
    std::vector<double> solve(const std::vector<double>& rhs) const;

    // Without allocations, except for the scheduler of QR with several threads.
    // Both may be the same memory. The result is NaN after a numerical issue and
    // unchanged after invalid input.
    void solve(std::span<const double> rhs, std::span<double> result) const;

    // Several right-hand sides, column by column: entry i of system j is
    // rhs[i + j * ldb] and result[i + j * ldx], with ldb >= rows() and
    // ldx >= cols(). Zero stands for rows() and cols(). Both may be the same
    // memory if ldb and ldx are equal. All columns are solved, and info()
    // reports the first one that failed.
    void solve(const double* rhs, double* result, int nrhs, std::size_t ldb = 0, std::size_t ldx = 0) const;

    // Status of the last call, and the reason if it is not Success
    SolverStatus       info() const { return status_; }
    const std::string& message() const { return message_; }

    // Size of the analyzed matrix
    int rows() const { return rows_; }
    int cols() const { return cols_; }

    // Results of the factorization, zero or empty without one.
    // The rank is an estimate at the rank tolerance. QR does not drop small
    // pivots, its solve uses statistics().rank.
    bool                   factorized() const { return factorized_; }
    int                    rank() const;
    FactorStatistics       statistics() const;
    std::optional<Inertia> inertia() const; // only for LLT and LDLT

private:
    // Entries of the input that are used
    enum class Entries { All, Lower, Upper };

    bool symmetric_method() const { return options_.type == Factorization::LLT || options_.type == Factorization::LDLT; }
    Entries view_entries() const;
    void fail(SolverStatus status, const char* message) const;
    bool valid_options();
    void analyze_pattern(Entries entries);
    void factorize_values();
    void solve_column(const double* rhs, double* result) const;

    template<class Pointer, class Index>
    void analyze(std::size_t rows, std::size_t cols, const Pointer* ptr, const Index* row, Entries entries);
    template<class Scalar, class Pointer, class Index>
    void factorize(std::size_t rows, std::size_t cols, const Pointer* ptr, const Index* row, const Scalar* values,
                   Entries entries);

    SolverOptions options_;

    // Pattern of the input, to recognize it in factorize
    int                      rows_ = 0;
    int                      cols_ = 0;
    std::vector<std::size_t> input_ptr_;
    std::vector<int>         input_row_;
    Entries                  entries_ = Entries::All;

    // Plan. The values of the permuted matrix come from input entry source_[p].
    std::vector<int>         order_;  // new to original, empty for QR
    std::vector<std::size_t> source_;
    Matrix                   lower_;   // LLT
    GeneralMatrix            general_; // LDLT, LU and QR
    Symbolic                 symbolic_;
    QRSymbolic               qr_symbolic_;
    bool                     analyzed_ = false;

    std::optional<Factor> factor_;
    bool                  factorized_ = false;

    mutable std::vector<double> rhs_;      // permuted
    mutable std::vector<double> solution_; // permuted
    mutable SolveWorkspace      workspace_;
    mutable SolverStatus        status_ = SolverStatus::NotInitialized;
    mutable std::string         message_ = "No matrix has been analyzed";
};

template<class Scalar, class StorageIndex>
void Solver::analyze(const CSCView<Scalar, StorageIndex>& matrix) {
    analyze(matrix.rows, matrix.cols, matrix.ptr, matrix.row, view_entries());
}

template<class Scalar, class StorageIndex>
void Solver::factorize(const CSCView<Scalar, StorageIndex>& matrix) {
    factorize(matrix.rows, matrix.cols, matrix.ptr, matrix.row, matrix.values, view_entries());
}

template<class Pointer, class Index>
void Solver::analyze(std::size_t rows, std::size_t cols, const Pointer* ptr, const Index* row, Entries entries) {
    static_assert(std::is_integral_v<Pointer> && std::is_integral_v<Index>);
    analyzed_ = factorized_ = false;
    constexpr auto largest = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (rows > largest || cols > largest) { return fail(SolverStatus::InvalidInput, "The matrix is too large"); }
    if (!ptr || ptr[0] != 0) { return fail(SolverStatus::InvalidInput, "The column pointers must start with zero"); }
    for (std::size_t c = 0; c < cols; ++c) {
        if (ptr[c + 1] < ptr[c]) { return fail(SolverStatus::InvalidInput, "The column pointers must not decrease"); }
    }
    const auto count = static_cast<std::size_t>(ptr[cols]);
    if (count > 0 && !row) { return fail(SolverStatus::InvalidInput, "The row indices are missing"); }
    for (std::size_t c = 0; c < cols; ++c) {
        for (auto p = static_cast<std::size_t>(ptr[c]); p < static_cast<std::size_t>(ptr[c + 1]); ++p) {
            if (std::cmp_less(row[p], 0) || std::cmp_greater_equal(row[p], rows)) {
                return fail(SolverStatus::InvalidInput, "A row index is out of range");
            }
            if (p > static_cast<std::size_t>(ptr[c]) && row[p] <= row[p - 1]) {
                return fail(SolverStatus::InvalidInput, "The rows of a column must be sorted without duplicates");
            }
        }
    }
    rows_ = static_cast<int>(rows);
    cols_ = static_cast<int>(cols);
    input_ptr_.resize(cols + 1);
    input_row_.resize(count);
    for (std::size_t c = 0; c <= cols; ++c) { input_ptr_[c] = static_cast<std::size_t>(ptr[c]); }
    for (std::size_t p = 0; p < count; ++p) { input_row_[p] = static_cast<int>(row[p]); }
    analyze_pattern(entries);
}

template<class Scalar, class Pointer, class Index>
void Solver::factorize(std::size_t rows, std::size_t cols, const Pointer* ptr, const Index* row, const Scalar* values,
                       Entries entries) {
    static_assert(std::is_arithmetic_v<Scalar>, "Only real matrices are supported");
    factorized_ = false;
    if (!analyzed_) { return fail(SolverStatus::NotInitialized, "Call analyze before factorize"); }
    if (!valid_options()) { return; }

    bool same = entries == entries_ && ptr && std::cmp_equal(rows, rows_) && std::cmp_equal(cols, cols_);
    for (std::size_t c = 0; same && c <= cols; ++c) { same = std::cmp_equal(ptr[c], input_ptr_[c]); }
    const std::size_t count = input_row_.size();
    same = same && (count == 0 || row);
    for (std::size_t p = 0; same && p < count; ++p) { same = std::cmp_equal(row[p], input_row_[p]); }
    if (!same) { return fail(SolverStatus::InvalidInput, "The matrix has another pattern than the analyzed one"); }
    if (count > 0 && !values) { return fail(SolverStatus::InvalidInput, "The values are missing"); }

    double* const target = options_.type == Factorization::LLT ? lower_.value.data() : general_.value.data();
    bool finite = true;
    for (std::size_t p = 0; p < source_.size(); ++p) {
        target[p] = static_cast<double>(values[source_[p]]);
        finite = finite && std::isfinite(target[p]);
    }
    if (!finite) { return fail(SolverStatus::InvalidInput, "The matrix has a value that is not finite"); }
    factorize_values();
}

} // namespace mf
