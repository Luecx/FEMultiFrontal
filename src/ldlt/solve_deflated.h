#pragma once

#include <vector>

namespace mf {

struct PivotFactor;

// Number of right-hand sides that solve_deflated handles together
inline constexpr int solve_lanes = 8;

// Solve with an LDLT factor in scaled coordinates, with this pivot for the
// deflated variables and without a residual check. This makes the factor of a
// singular matrix usable for inverse iteration.
//
// work holds solve_lanes right-hand sides side by side, entry i of number l is
// work[i * solve_lanes + l], and is overwritten by the solutions. The factor is
// read only once for all of them. Serial.
void solve_deflated(const PivotFactor& factor, const std::vector<int>& deflated, double pivot, double* work);

} // namespace mf
