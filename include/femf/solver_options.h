#pragma once

#include "femf/factor_options.h"

namespace mf {

enum class Ordering { Natural, NestedDissection };
enum class Triangle { Lower, Upper };

// The options of the factorization and everything that Solver adds to them
struct SolverOptions : FactorOptions {
    Ordering ordering = Ordering::NestedDissection;

    // LLT and LDLT read only this triangle of a CSCView and ignore the other one
    Triangle triangle = Triangle::Lower;
};

} // namespace mf
