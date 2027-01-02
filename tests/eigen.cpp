#include "femf/eigen.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok, const char* what) {
    if (!ok) { throw std::runtime_error(what); }
}
} // namespace

int main() {
    try {
        constexpr int n = 50;
        std::vector<Eigen::Triplet<double>> entries;
        for (int i = 0; i < n; ++i) {
            entries.emplace_back(i, i, i % 2 ? 4.0 : -4.0);
            if (i + 1 < n) { entries.emplace_back(i, i + 1, 1.0); entries.emplace_back(i + 1, i, 1.0); }
        }
        Eigen::SparseMatrix<double> a(n, n);
        a.setFromTriplets(entries.begin(), entries.end());
        const Eigen::MatrixXd exact = Eigen::MatrixXd::Random(n, 3);
        const Eigen::MatrixXd b = a * exact;

        mf::eigen::DirectSolver<> solver(a);
        require(solver.info() == Eigen::Success, "compute");
        Eigen::MatrixXd x = solver.solve(b);
        require(solver.info() == Eigen::Success && (x - exact).norm() < 1e-12, "several right-hand sides");
        Eigen::VectorXd y = b.col(1);
        y = solver.solve(y);
        require((y - exact.col(1)).norm() < 1e-12, "vector in place");
        y = solver.solve(2.0 * b.col(0));
        require((y - 2.0 * exact.col(0)).norm() < 1e-12, "expression");
        require(solver.solver().inertia()->negative == n / 2, "inertia");

        // Row-major with another index type, and a matrix with gaps
        const Eigen::SparseMatrix<double, Eigen::RowMajor, std::ptrdiff_t> rows = a;
        mf::eigen::DirectSolver<double, std::ptrdiff_t> wide;
        wide.compute(rows);
        y = wide.solve(b.col(2));
        require(wide.info() == Eigen::Success && (y - exact.col(2)).norm() < 1e-12, "row-major");
        auto gaps = a;
        gaps.reserve(Eigen::VectorXi::Constant(n, 9));
        require(!gaps.isCompressed(), "matrix has gaps");
        y = solver.compute(gaps).solve(b.col(0));
        require((y - exact.col(0)).norm() < 1e-12, "uncompressed");

        mf::eigen::DirectSolver<float> single;
        single.compute(a.cast<float>());
        const Eigen::VectorXf z = single.solve(b.col(0).cast<float>());
        require((z.cast<double>() - exact.col(0)).norm() < 1e-4, "float");

        mf::SolverOptions options;
        options.type = mf::Factorization::LLT;
        solver.solver().set_options(options);
        solver.compute(a);
        require(solver.info() == Eigen::NumericalIssue, "LLT of an indefinite matrix");
        y = solver.solve(b.col(0));
        require(std::isnan(y[0]) && solver.info() == Eigen::NumericalIssue, "solve after a failure");
        std::cout << "PASS: Eigen interface\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
