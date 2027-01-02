/**
 * @file general_matrix.cpp
 * @brief Imports and transforms full sparse operators for the pivoted solver.
 *
 * General numerical values remain independent across the diagonal. Graph
 * construction alone uses a symmetric structural union. Duplicate input
 * coordinates are summed before compression; normal equations are never formed.
 */
#include "femf/general_matrix.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace mf {

/**
 * Read a complete real coordinate operator, preserving GENERAL asymmetry.
 *
 * SYMMETRIC files must supply one consistently oriented triangle, which is
 * expanded explicitly. Bounds and finite values are checked before duplicate
 * summation; cancellation zeros are then omitted from the full CSC matrix.
 */
GeneralMatrix GeneralMatrix::read_market(const std::string& path) {
    // Read the text once and validate its declared storage convention
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("Cannot open matrix: " + path); }
    const std::string input((std::istreambuf_iterator<char>(file)), {});
    const auto newline = input.find('\n');
    std::string header = input.substr(0, newline);
    if (!header.empty() && header.back() == '\r') { header.pop_back(); }
    const bool symmetric = header == "%%MatrixMarket matrix coordinate real symmetric";
    if (newline == std::string::npos || (!symmetric && header != "%%MatrixMarket matrix coordinate real general")) {
        throw std::runtime_error("Expected real coordinate GENERAL or SYMMETRIC Matrix Market input");
    }
    const char* cursor = input.data() + newline + 1;
    const char* end    = input.data() + input.size();
    auto skip = [&]() {
        while (cursor < end) {
            if (*cursor == '%') {
                while (cursor < end && *cursor != '\n') { ++cursor; }
            } else if (*cursor == ' ' || *cursor == '\r' || *cursor == '\n' || *cursor == '\t') {
                ++cursor;
            } else { break; }
        }
    };
    auto number = [&](auto& value) {
        skip();
        const auto result = std::from_chars(cursor, end, value);
        if (result.ec != std::errc{} || result.ptr == cursor) {
            throw std::runtime_error("Invalid or truncated Matrix Market numeric field");
        }
        cursor = result.ptr;
    };

    // Preserve orientation in full coordinates; mirror only explicitly symmetric input
    int rows = 0;
    int columns = 0;
    std::size_t count = 0;
    number(rows); number(columns); number(count);
    if (rows < 0 || columns < 0 || (symmetric && (rows <= 0 || rows != columns)) || count > input.size() / 5) {
        throw std::runtime_error("Invalid matrix dimensions or entry count");
    }
    std::vector<std::tuple<int, int, double>> entries;
    entries.reserve(count * (symmetric ? 2 : 1));
    int triangle = 0;
    for (std::size_t p = 0; p < count; ++p) {
        int r = 0;
        int c = 0;
        double value = 0.0;
        number(r); number(c); number(value);
        if (r < 1 || r > rows || c < 1 || c > columns || !std::isfinite(value)) {
            throw std::runtime_error("Invalid matrix coordinate or nonfinite value");
        }
        --r; --c;
        entries.emplace_back(c, r, value);
        if (symmetric && r != c) {
            const int side = r > c ? 1 : -1;
            if (triangle && triangle != side) {
                throw std::runtime_error("SYMMETRIC input must supply one consistently oriented triangle");
            }
            triangle = side;
            entries.emplace_back(r, c, value);
        }
    }
    skip();
    if (cursor != end) { throw std::runtime_error("Unexpected trailing Matrix Market entries"); }
    std::sort(entries.begin(), entries.end());

    // Sum duplicates in each actual coordinate, without comparing opposite entries
    GeneralMatrix matrix;
    matrix.m = rows;
    matrix.n = columns;
    matrix.ptr.assign(static_cast<std::size_t>(columns) + 1, 0);
    matrix.row.reserve(entries.size());
    matrix.value.reserve(entries.size());
    for (std::size_t p = 0; p < entries.size();) {
        const int c = std::get<0>(entries[p]);
        const int r = std::get<1>(entries[p]);
        double value = 0.0;
        do { value += std::get<2>(entries[p++]); }
        while (p < entries.size() && std::get<0>(entries[p]) == c && std::get<1>(entries[p]) == r);
        if (!std::isfinite(value)) { throw std::runtime_error("Nonfinite duplicate-entry sum"); }
        if (value != 0.0) {
            ++matrix.ptr[c + 1];
            matrix.row.push_back(r);
            matrix.value.push_back(value);
        }
    }
    std::partial_sum(matrix.ptr.begin(), matrix.ptr.end(), matrix.ptr.begin());
    return matrix;
}

/**
 * Expand one canonical lower triangle into both halves without changing values.
 *
 * Column counts allocate exact storage. The source's sorted lower rows and
 * ascending source-column traversal produce sorted complete output columns.
 */
GeneralMatrix GeneralMatrix::from_symmetric(const Matrix& matrix) {
    // Count every original entry and the transpose of each off-diagonal entry
    GeneralMatrix result;
    result.n = matrix.n;
    result.m = matrix.n;
    result.ptr.assign(static_cast<std::size_t>(matrix.n) + 1, 0);
    for (int c = 0; c < matrix.n; ++c) {
        for (std::size_t p = matrix.ptr[c]; p < matrix.ptr[c + 1]; ++p) {
            ++result.ptr[c + 1];
            if (matrix.row[p] != c) { ++result.ptr[matrix.row[p] + 1]; }
        }
    }
    std::partial_sum(result.ptr.begin(), result.ptr.end(), result.ptr.begin());
    result.row.resize(result.ptr.back());
    result.value.resize(result.ptr.back());
    auto next = result.ptr;

    // Insert both actual coordinates, including the diagonal only once
    for (int c = 0; c < matrix.n; ++c) {
        for (std::size_t p = matrix.ptr[c]; p < matrix.ptr[c + 1]; ++p) {
            const int r = matrix.row[p];
            const auto q = next[c]++;
            result.row[q] = r;
            result.value[q] = matrix.value[p];
            if (r != c) {
                const auto t = next[r]++;
                result.row[t] = c;
                result.value[t] = matrix.value[p];
            }
        }
    }
    return result;
}

/** Apply each stored full entry exactly once to its equation row. */
std::vector<double> GeneralMatrix::multiply(const std::vector<double>& x) const {
    std::vector<double> result(rows());
    multiply(x, result);
    return result;
}

void GeneralMatrix::multiply(std::span<const double> x, std::span<double> result) const {
    // Check dimensions before applying the full nonsymmetric operator
    if (x.size() != static_cast<std::size_t>(n) || result.size() != static_cast<std::size_t>(rows())) {
        throw std::runtime_error("Matrix-vector dimension mismatch");
    }
    std::fill(result.begin(), result.end(), 0.0);
    for (int c = 0; c < n; ++c) {
        for (std::size_t p = ptr[c]; p < ptr[c + 1]; ++p) { result[row[p]] += value[p] * x[c]; }
    }
}

/**
 * Form an independently row- and column-permuted full operator.
 *
 * Both supplied vectors map new coordinates to original coordinates. The
 * inverse row map remaps entries; each resulting column is sorted afterward.
 */
GeneralMatrix GeneralMatrix::permute(const std::vector<int>& rows, const std::vector<int>& columns) const {
    if (rows.size() != static_cast<std::size_t>(this->rows()) || columns.size() != static_cast<std::size_t>(n)) {
        throw std::runtime_error("General permutation dimension mismatch");
    }
    std::vector<int> inverse_rows(this->rows(), -1), inverse_columns(n, -1);
    auto invert = [](const std::vector<int>& order, std::vector<int>& inverse) {
        for (int i=0; i<static_cast<int>(order.size()); ++i) {
            if (order[i]<0 || order[i]>=static_cast<int>(order.size()) || inverse[order[i]]!=-1)
                throw std::runtime_error("Invalid general matrix permutation");
            inverse[order[i]]=i;
        }
    };
    invert(rows,inverse_rows); invert(columns,inverse_columns);

    // Rebuild columns without folding or mirroring numerical coordinates
    GeneralMatrix result;
    result.n = n;
    result.m = this->rows();
    result.ptr.push_back(0);
    std::vector<std::pair<int, double>> column;
    for (int c = 0; c < n; ++c) {
        column.clear();
        for (std::size_t p = ptr[columns[c]]; p < ptr[columns[c] + 1]; ++p) {
            column.emplace_back(inverse_rows[row[p]], value[p]);
        }
        std::sort(column.begin(), column.end());
        for (const auto& [r, v] : column) { result.row.push_back(r); result.value.push_back(v); }
        result.ptr.push_back(result.row.size());
    }
    return result;
}

/**
 * Permute an exactly symmetric full CSC matrix without sorting any column.
 * Traverse old rows in new row order using symmetry to read them as columns.
 * Each destination column then receives strictly increasing new row IDs.
 * Column lengths are invariant under the simultaneous row/column permutation.
 */
GeneralMatrix GeneralMatrix::permute_symmetric(const std::vector<int>& order) const {
    if (!square() || order.size()!=static_cast<std::size_t>(n)) {
        throw std::runtime_error("Symmetric permutation dimension mismatch");
    }
    std::vector<int> inverse(n,-1);
    GeneralMatrix result;
    result.n=n;
    result.ptr.resize(static_cast<std::size_t>(n)+1,0);
    for (int i=0;i<n;++i) {
        const int old=order[i];
        if (old<0 || old>=n || inverse[old]!=-1) {
            throw std::runtime_error("Invalid symmetric permutation");
        }
        inverse[old]=i;
        result.ptr[i+1]=result.ptr[i]+ptr[old+1]-ptr[old];
    }
    result.row.resize(row.size());
    result.value.resize(value.size());
    auto next=result.ptr;
    for (int r=0;r<n;++r) {
        const int old=order[r];
        for (std::size_t p=ptr[old];p<ptr[old+1];++p) {
            const int c=inverse[row[p]];
            const auto q=next[c]++;
            result.row[q]=r;
            result.value[q]=value[p];
        }
    }
    return result;
}

/**
 * Construct the symmetric structural union for ordering and a frontal tree.
 *
 * Unit-valued graph entries describe adjacency only. The numerical A remains
 * unchanged; neither A+A^T values nor normal equations are used in a solve.
 */
Matrix GeneralMatrix::ordering_graph() const {
    if (!square()) throw std::runtime_error("A+A^T ordering requires a square matrix");
    // Fold coordinates structurally, deduplicating opposite numerical entries
    std::vector<std::pair<int, int>> edges;
    edges.reserve(row.size());
    for (int c = 0; c < n; ++c) {
        for (std::size_t p = ptr[c]; p < ptr[c + 1]; ++p) {
            edges.emplace_back(std::min(c, row[p]), std::max(c, row[p]));
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    Matrix result;
    result.n = n;
    result.ptr.assign(static_cast<std::size_t>(n) + 1, 0);
    for (const auto& [c, r] : edges) { ++result.ptr[c + 1]; result.row.push_back(r); }
    std::partial_sum(result.ptr.begin(), result.ptr.end(), result.ptr.begin());
    result.value.assign(result.row.size(), 1.0);
    return result;
}

void GeneralMatrix::validate() const {
    if (n<0 || rows()<0 || ptr.size()!=static_cast<std::size_t>(n)+1 || ptr.front()!=0 ||
        ptr.back()!=row.size() || row.size()!=value.size()) throw std::runtime_error("Invalid general CSC shape");
    for (int c=0;c<n;++c) {
        if(ptr[c]>ptr[c+1] || ptr[c+1]>row.size()) throw std::runtime_error("Invalid CSC pointers");
        int previous=-1;
        for(auto p=ptr[c];p<ptr[c+1];++p) {
            if(row[p]<=previous || row[p]>=rows() || !std::isfinite(value[p]))
                throw std::runtime_error("Invalid CSC row or value");
            previous=row[p];
        }
    }
}

GeneralMatrix GeneralMatrix::transpose() const {
    validate();
    GeneralMatrix out;
    out.m=n; out.n=rows();
    out.ptr.assign(static_cast<std::size_t>(out.n)+1,0);
    for(int r:row) ++out.ptr[r+1];
    std::partial_sum(out.ptr.begin(),out.ptr.end(),out.ptr.begin());
    out.row.resize(row.size()); out.value.resize(value.size());
    auto next=out.ptr;
    for(int c=0;c<n;++c) for(auto p=ptr[c];p<ptr[c+1];++p) {
        auto q=next[row[p]]++; out.row[q]=c; out.value[q]=value[p];
    }
    return out;
}

std::vector<double> GeneralMatrix::multiply_transpose(const std::vector<double>& x) const {
    if(x.size()!=static_cast<std::size_t>(rows())) throw std::runtime_error("Transpose multiply dimension mismatch");
    std::vector<double> out(n,0.);
    for(int c=0;c<n;++c) for(auto p=ptr[c];p<ptr[c+1];++p) out[c]+=value[p]*x[row[p]];
    return out;
}

} // namespace mf
