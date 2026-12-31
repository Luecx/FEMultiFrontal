#include "solve/engine/pivoted_solve.h"
#include "femf/general_matrix.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace mf::engine {

std::vector<double> scale_rhs(const std::vector<double>& rhs, const std::vector<double>& scale) {
    auto y = rhs;
    for (std::size_t i = 0; i < rhs.size(); ++i) {
        if (!std::isfinite(rhs[i])) { throw std::runtime_error("Nonfinite RHS"); }
        y[i] *= scale[i];
    }
    return y;
}

void check_solution(const GeneralMatrix& matrix, const std::vector<double>& x, const std::vector<double>& rhs,
                    int rank, double rank_tolerance) {
    // Verify against A itself, retaining the distinction between singular and inconsistent
    const auto product = matrix.multiply(x);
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
