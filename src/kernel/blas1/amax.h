#pragma once

#include <algorithm>
#include <cmath>
#include <span>

namespace mf::kernel {

// Largest |x[i]| of all i in active, zero if there is none
inline double amax(std::span<const int> active, const double* x) {
    double result = 0.0;
    for (int i : active) { result = std::max(result, std::abs(x[i])); }
    return result;
}

} // namespace mf::kernel
