#pragma once

#include "math/finite.h"

namespace mf {

/**
 * Matrix2: 2x2 matrix
 *
 *    ┌         ┐
 *    │ m00 m01 │
 *    │ m10 m11 │
 *    └         ┘
 */
struct Matrix2 {
    double m00 = 0.0, m01 = 0.0;
    double m10 = 0.0, m11 = 0.0;

    bool finite() const { return all_finite(m00, m01, m10, m11); }
};

} // namespace mf
