#include "solve/engine/pivoted_solve.h"
#include "femf/general_matrix.h"
#include "femf/solve_workspace.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace mf::engine {

void scale_rhs(std::span<const double> rhs, const std::vector<double>& scale, std::vector<double>& result) {
    result.resize(rhs.size());
    for (std::size_t i = 0; i < rhs.size(); ++i) {
        if (!std::isfinite(rhs[i])) { throw std::runtime_error("Nonfinite RHS"); }
        result[i] = rhs[i] * scale[i];
    }
}

void check_solution(const GeneralMatrix& matrix, std::span<const double> x, std::span<const double> rhs,
                    int rank, double rank_tolerance, SolveWorkspace& workspace) {
    // Verify against A itself, retaining the distinction between singular and inconsistent
    auto& product = workspace.product;
    product.resize(rhs.size());
    matrix.multiply(x, product);
    long double error = 0.0L;
    long double norm = 0.0L;
    for (int i = 0; i < matrix.n; ++i) {
        const long double difference = static_cast<long double>(product[i]) - rhs[i];
        error += difference * difference;
        norm += static_cast<long double>(rhs[i]) * rhs[i];
    }
    const long double residual = norm > 0.0L ? std::sqrt(error / norm) : std::sqrt(error);
    if (!std::isfinite(residual) || residual > std::max(1e-8, 100.0 * rank_tolerance)) {
        throw std::runtime_error(rank < matrix.n ? "Singular system has an incompatible RHS at the declared tolerance" :
                                                    "Pivoted solution failed the original-system residual check");
    }
}

} // namespace mf::engine
