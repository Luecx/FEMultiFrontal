/**
 * @file dense.h
 * @brief Rank-one update of a packed triangle and scalar column substitution.
 */
#pragma once

namespace mf::dense {

// Compute C -= x x^T in row-packed lower storage, including the diagonal
void rank_one_subtract(int n, const double* x, double* packed, int origin = 0);

// Dot product against indirectly addressed vector entries for transpose substitution
double indexed_dot(int n, const int* indices, const double* values, const double* x);

// Shared scalar-column substitution for LLT and signed normalized LDLT.
// The diagonal belongs to the triangular factor, not to the signature.
inline void forward_column(int pivot,int entries,const int* rows,const double* values,
                           double diagonal,double* work) {
    work[pivot]/=diagonal;
    const double a=work[pivot];
    for (int p=0;p<entries;++p) { work[rows[p]]-=values[p]*a; }
}
inline double backward_column(int entries,const int* rows,const double* values,
                              double diagonal,double rhs,const double* work) {
    return (rhs-indexed_dot(entries,rows,values,work))/diagonal;
}

} // namespace mf::dense
