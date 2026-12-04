/**
 * @file dense_panel.h
 * @brief Dense panel assembly and POTRF/TRSM for multifrontal SPD fronts.
 *
 * Scalar CSC columns persist as the factor representation. These helpers read
 * the packed contribution panel once, factor its leading dense block and solve
 * the rectangular suffix. Front ownership and Schur updates remain the caller's
 * responsibility. No BLAS, physical block metadata or supernodal storage is used.
 */
#pragma once

namespace mf::dense {

// Add packed contribution columns 1..width-1 to initialized CSC front columns.
// Column zero has already been assembled. origin locates the subtriangle that
// begins at local front index one; each column j contains size-j valid values.
void add_packed_panel(int size, int width, double* const* columns, const double* packed, int origin);

// Factor the leading width-by-width SPD block. Width lies in [1,256]. Large
// blocks use blocked updates and the existing OpenMP team when available. inverse
// receives width reciprocal diagonal values. Return -1 on success, otherwise
// the local nonpositive/nonfinite pivot index; minimum tracks tested pivots.
int factor_pivot_block(int width, double* const* columns, double* inverse, double& minimum);

// Solve F21*inv(L11^T) for rows width..size-1, using the completed leading block
// and its reciprocal diagonals. Columns retain their scalar CSC representation.
void solve_panel(int size, int width, double* const* columns, const double* inverse);

// Extract contiguous packed frontal columns to CSC suffixes.
void extract_packed_panel(int size,int width,double* const* columns,const double* packed,int origin);

// Normalize scalar signed pivots, retaining W and signs in F=W J W^T.
// Returns false on an unusable pivot; caller owns speculative storage.
bool factor_normalized_panel(int size,int width,double* const* columns,double* inverse,
                             double* diagonal,double* signs,double rank_tolerance);

// As above, but return the fully computed prefix length even if a later
// diagonal pivot fails. Each returned column still needs threshold validation.
int factor_normalized_panel_prefix(int size,int width,double* const* columns,double* inverse,
                                   double* diagonal,double* signs,double rank_tolerance);

// Forward substitution on up to eight consecutive columns with one common row
// list. Column j stores rows[j..size); rows are sorted and distinct. If rhs is
// non-null, add rhs[rows[j]] immediately before solving pivot j in private work;
// otherwise work already contains the RHS. Factor columns remain read-only.
void forward_panel(int size, int width, const int* rows, const double* const* columns,
                   double* work, const double* rhs);

// Same grouped substitution with separately stored pivot diagonals and
// off-diagonal CSC suffixes. rows excludes first_pivot.
void forward_normalized_panel(int size,int width,int first_pivot,const int* rows,
                              const double* const* columns,const double* diagonal,double* work);

} // namespace mf::dense
