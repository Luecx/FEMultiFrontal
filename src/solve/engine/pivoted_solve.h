#pragma once

#include <vector>

namespace mf {
struct GeneralMatrix;
}

namespace mf::engine {

// Right-hand side of the scaled equations. Nonfinite entries are an error.
std::vector<double> scale_rhs(const std::vector<double>& rhs, const std::vector<double>& scale);

// Check x with the original matrix. A large residual means that the right-hand
// side does not fit a singular matrix, or that the factors are inaccurate.
void check_solution(const GeneralMatrix& matrix, const std::vector<double>& x, const std::vector<double>& rhs,
                    int rank, double rank_tolerance);

} // namespace mf::engine
