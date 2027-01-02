/**
 * @file general_matrix.h
 * @brief Stores the complete numerical operator for general sparse systems.
 *
 * Unlike Matrix's symmetric lower triangle, this CSC representation preserves
 * both halves independently. It supplies general multiplication and independent
 * row/column permutations for LU, plus a structural graph for ordering only.
 */
#pragma once

#include "femf/matrix.h"
#include "femf/detail/memory.h"

#include <span>

namespace mf {

/**
 * @brief Owns a real rectangular sparse matrix without a symmetry assumption.
 *
 * Columns are sorted and duplicate-free; exact zeros are omitted. GENERAL
 * Matrix Market values are never averaged or mirrored. SYMMETRIC input is
 * explicitly expanded, and conversion from Matrix preserves its canonical
 * symmetric values. Numerical values use cache-line-aligned owned storage.
 */
struct GeneralMatrix {
    int                      n = 0;
    std::vector<std::size_t> ptr;
    std::vector<int>         row;
    memory::Values          value;
    // -1 preserves the historical square-matrix construction API (n only).
    int m = -1;
    int rows() const { return m == -1 ? n : m; }
    bool square() const { return rows() == n; }
    void validate() const;
    GeneralMatrix transpose() const;
    std::vector<double> multiply_transpose(const std::vector<double>& x) const;

    // Full numerical import or explicit expansion of a canonical symmetric matrix
    static GeneralMatrix read_market(const std::string& path);
    // Auto-detect MatrixMarket or FEMF binary CSC. Binary files retain exact values.
    static GeneralMatrix read(const std::string& path);
    static GeneralMatrix read_binary(const std::string& path);
    void write_binary(const std::string& path) const;
    static GeneralMatrix from_symmetric(const Matrix& matrix);

    // Apply A, without mirroring off-diagonal entries
    std::vector<double> multiply(const std::vector<double>& x) const;
    void multiply(std::span<const double> x, std::span<double> result) const;

    // Row and column orders both use new-to-original indexing
    GeneralMatrix permute(const std::vector<int>& rows, const std::vector<int>& columns) const;

    // Linear-time symmetric permutation. Requires exactly symmetric full CSC
    // storage, as produced by from_symmetric; never use for general LU input.
    GeneralMatrix permute_symmetric(const std::vector<int>& order) const;

    // Undirected union of structural A and A^T. Unit values are graph metadata,
    // not a symmetrization of the numerical operator used by LU.
    Matrix ordering_graph() const;
};

} // namespace mf
