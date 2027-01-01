#pragma once

#include <span>
#include <vector>

namespace mf {
struct GeneralMatrix;
struct SolveWorkspace;
}

namespace mf::engine {

// Right-hand side of the scaled equations. Nonfinite entries are an error.
void scale_rhs(std::span<const double> rhs, const std::vector<double>& scale, std::vector<double>& result);

// Check x with the original matrix. A large residual means that the right-hand
// side does not fit a singular matrix, or that the factors are inaccurate.
void check_solution(const GeneralMatrix& matrix, std::span<const double> x, std::span<const double> rhs,
                    int rank, double rank_tolerance, SolveWorkspace& workspace);

} // namespace mf::engine
