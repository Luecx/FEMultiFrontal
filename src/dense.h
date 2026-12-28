/**
 * @file dense.h
 * @brief Rank-one update of a packed triangle and scalar column substitution.
 */
#pragma once

namespace mf::dense {

// Compute C -= x x^T in row-packed lower storage, including the diagonal
void rank_one_subtract(int n, const double* x, double* packed, int origin = 0);

} // namespace mf::dense
