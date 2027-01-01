#include <femf/solver.h>
#ifdef WITH_EIGEN
#include <femf/eigen.h>
#endif

#include <cmath>
#include <cstdio>
#include <vector>

// 4 1 0
// 1 3 1
// 0 1 2
int main() {
    const std::vector<int>    ptr = {0, 2, 4, 5};
    const std::vector<int>    row = {0, 1, 1, 2, 2};
    const std::vector<double> values = {4, 1, 3, 1, 2};
    const mf::CSCView<double, int> matrix{3, 3, ptr.data(), row.data(), values.data()};
    mf::Solver solver;
    solver.analyze(matrix);
    solver.factorize(matrix);
    const auto x = solver.solve(std::vector<double>{2, -2, 4});
    const bool ok = solver.info() == mf::SolverStatus::Success && std::abs(x[0] - 1) < 1e-14 &&
                    std::abs(x[1] + 2) < 1e-14 && std::abs(x[2] - 3) < 1e-14;
    std::puts(ok ? "PASS: installed package" : "FAIL: installed package");
    return ok ? 0 : 1;
}
