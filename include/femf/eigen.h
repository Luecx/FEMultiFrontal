/**
 * @file eigen.h
 * @brief Use Solver with the sparse matrices of Eigen.
 *
 * Nothing else in FEMultiFrontal includes Eigen. In CMake the target
 * FEMultiFrontal::eigen brings both, with -DFEMULTIFRONTAL_EIGEN=ON.
 */
#pragma once

#include "femf/solver.h"

#include <Eigen/SparseCore>

#include <stdexcept>

namespace mf::eigen {

// View of a compressed matrix. It must not be changed while the view is used.
template<class Scalar, class StorageIndex>
CSCView<Scalar, StorageIndex> view(const Eigen::SparseMatrix<Scalar, Eigen::ColMajor, StorageIndex>& matrix) {
    if (!matrix.isCompressed()) { throw std::invalid_argument("Call makeCompressed before the view"); }
    return {static_cast<std::size_t>(matrix.rows()), static_cast<std::size_t>(matrix.cols()),
            matrix.outerIndexPtr(), matrix.innerIndexPtr(), matrix.valuePtr()};
}

inline Eigen::ComputationInfo info(SolverStatus status) {
    switch (status) {
        case SolverStatus::Success:        return Eigen::Success;
        case SolverStatus::NumericalIssue: return Eigen::NumericalIssue;
        default:                           return Eigen::InvalidInput;
    }
}

/**
 * @brief Solver with the interface of the direct solvers of Eigen.
 *
 *     mf::eigen::DirectSolver<> solver;
 *     solver.compute(a);
 *     x = solver.solve(b);
 *
 * Row-major and uncompressed matrices are copied for the call. Options, rank and
 * inertia are in solver().
 */
template<class Scalar_ = double, class StorageIndex_ = int>
class DirectSolver : public Eigen::SparseSolverBase<DirectSolver<Scalar_, StorageIndex_>> {
    using Base = Eigen::SparseSolverBase<DirectSolver>;

public:
    using Scalar       = Scalar_;
    using RealScalar   = Scalar_;
    using StorageIndex = StorageIndex_;
    using MatrixType   = Eigen::SparseMatrix<Scalar, Eigen::ColMajor, StorageIndex>;
    enum { ColsAtCompileTime = Eigen::Dynamic, MaxColsAtCompileTime = Eigen::Dynamic };

    DirectSolver() = default;
    explicit DirectSolver(const MatrixType& matrix) { compute(matrix); }

    DirectSolver& analyzePattern(const MatrixType& matrix) {
        with_view(matrix, [&](const auto& a) { solver_.analyze(a); });
        this->m_isInitialized = true;
        return *this;
    }
    DirectSolver& factorize(const MatrixType& matrix) {
        with_view(matrix, [&](const auto& a) { solver_.factorize(a); });
        return *this;
    }
    DirectSolver& compute(const MatrixType& matrix) {
        analyzePattern(matrix);
        if (solver_.info() == SolverStatus::Success) { factorize(matrix); }
        return *this;
    }

    Eigen::Index rows() const { return solver_.rows(); }
    Eigen::Index cols() const { return solver_.cols(); }
    Eigen::ComputationInfo info() const { return eigen::info(solver_.info()); }

    Solver&       solver() { return solver_; }
    const Solver& solver() const { return solver_; }

    // Called by Eigen for solve(b), where b is a vector or a dense matrix.
    // The result is NaN without a successful factorization.
    template<class Rhs, class Dest>
    void _solve_impl(const Eigen::MatrixBase<Rhs>& b, Eigen::MatrixBase<Dest>& x) const {
        const Eigen::MatrixXd rhs = b.template cast<double>();
        Eigen::MatrixXd result = Eigen::MatrixXd::Constant(cols(), rhs.cols(), std::numeric_limits<double>::quiet_NaN());
        solver_.solve(rhs.data(), result.data(), static_cast<int>(rhs.cols()));
        x = result.template cast<Scalar>();
    }
    using Base::_solve_impl;

private:
    template<class Call>
    static void with_view(const MatrixType& matrix, Call call) {
        if (matrix.isCompressed()) { return call(view(matrix)); }
        MatrixType compressed = matrix;
        compressed.makeCompressed();
        call(view(compressed));
    }

    Solver solver_;
};

} // namespace mf::eigen
