#include "ldlt/solve_deflated.h"

#include "math/pivot_root.h"
#include "pivot_factor.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace mf {
namespace {
constexpr int lanes = solve_lanes;
constexpr int max_width = 4; // scalar pivots eliminated together
using Lanes = std::array<double, lanes>;

class Solver {
public:
    Solver(const PivotFactor& factor, double* work)
        : pivots_(factor.packed_blocks), rows_(factor.packed_lower_rows.data()),
          values_(factor.packed_lower_values.data()), work_(work) {}

    void forward() const {
        for (std::size_t i = 0; i < pivots_.size();) {
            const auto& pivot = pivots_[i];
            if (pivot.d.size == 2) { forward_pair(pivot); ++i; continue; }
            const int width = panel_width(i);
            switch (width) {
                case 1: forward_panel<1>(i); break;
                case 2: forward_panel<2>(i); break;
                case 3: forward_panel<3>(i); break;
                default: forward_panel<4>(i); break;
            }
            i += width;
        }
    }

    void backward() const {
        for (std::size_t end = pivots_.size(); end > 0;) {
            const auto& pivot = pivots_[end - 1];
            if (pivot.d.size == 2) { backward_pair(pivot); --end; continue; }
            int width = 1;
            while (width < max_width && end > static_cast<std::size_t>(width) && continues(end - 1 - width)) { ++width; }
            switch (width) {
                case 1: backward_panel<1>(end - 1); break;
                case 2: backward_panel<2>(end - 2); break;
                case 3: backward_panel<3>(end - 3); break;
                default: backward_panel<4>(end - 4); break;
            }
            end -= width;
        }
    }

private:
    const std::vector<PackedSymmetricPivot>& pivots_;
    const int*    rows_;
    const double* values_;
    double*       work_;

    double* row(int r) const { return work_ + static_cast<std::size_t>(r) * lanes; }

    // Whether the rows of pivot i are the pivot i + 1 followed by its rows
    bool continues(std::size_t i) const {
        const auto& a = pivots_[i];
        const auto& b = pivots_[i + 1];
        return a.d.size == 1 && b.d.size == 1 && a.normalized == b.normalized && a.lower_count == b.lower_count + 1 &&
               b.lower_begin == a.lower_begin + 1 && b.rows[0] == rows_[a.lower_begin];
    }

    int panel_width(std::size_t i) const {
        int width = 1;
        while (width < max_width && i + width < pivots_.size() && continues(i + width - 1)) { ++width; }
        return width;
    }

    // Diagonal entry of the stored column: the root of D if it is normalized
    static double diagonal(const PackedSymmetricPivot& p) {
        return p.normalized ? std::sqrt(std::abs(p.d(0, 0))) : 1.0;
    }

    // Column j of the panel has the later pivots first and then the common rows
    template<int Width>
    void forward_panel(std::size_t first) const {
        const double* l[Width];
        Lanes a[Width];
        for (int j = 0; j < Width; ++j) {
            const auto& p = pivots_[first + j];
            double* target = row(p.rows[0]);
            for (int c = 0; c < j; ++c) {
                const double factor = l[c][j - c - 1];
                for (int v = 0; v < lanes; ++v) { target[v] -= factor * a[c][v]; }
            }
            const double scale = 1.0 / diagonal(p);
            for (int v = 0; v < lanes; ++v) { a[j][v] = target[v] *= scale; }
            l[j] = values_ + p.value_begin;
        }
        const auto& last = pivots_[first + Width - 1];
        const int* index = rows_ + last.lower_begin;
        for (int j = 0; j < Width; ++j) { l[j] += Width - 1 - j; }
        std::size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
        __m256d low[Width], high[Width];
        for (int j = 0; j < Width; ++j) {
            low[j]  = _mm256_loadu_pd(a[j].data());
            high[j] = _mm256_loadu_pd(a[j].data() + 4);
        }
        for (; i < last.lower_count; ++i) {
            double* target = row(index[i]);
            __m256d x = _mm256_loadu_pd(target);
            __m256d y = _mm256_loadu_pd(target + 4);
            for (int j = 0; j < Width; ++j) {
                const __m256d factor = _mm256_broadcast_sd(l[j] + i);
                x = _mm256_fnmadd_pd(factor, low[j], x);
                y = _mm256_fnmadd_pd(factor, high[j], y);
            }
            _mm256_storeu_pd(target, x);
            _mm256_storeu_pd(target + 4, y);
        }
#endif
        for (; i < last.lower_count; ++i) {
            double* target = row(index[i]);
            for (int j = 0; j < Width; ++j) {
                const double factor = l[j][i];
                for (int v = 0; v < lanes; ++v) { target[v] -= factor * a[j][v]; }
            }
        }
    }

    template<int Width>
    void backward_panel(std::size_t first) const {
        const auto& last = pivots_[first + Width - 1];
        const int* index = rows_ + last.lower_begin;
        const double* l[Width];
        Lanes sum[Width] = {};
        for (int j = 0; j < Width; ++j) { l[j] = values_ + pivots_[first + j].value_begin + Width - 1 - j; }
        std::size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
        __m256d low[Width], high[Width];
        for (int j = 0; j < Width; ++j) { low[j] = high[j] = _mm256_setzero_pd(); }
        for (; i < last.lower_count; ++i) {
            const __m256d x = _mm256_loadu_pd(row(index[i]));
            const __m256d y = _mm256_loadu_pd(row(index[i]) + 4);
            for (int j = 0; j < Width; ++j) {
                const __m256d factor = _mm256_broadcast_sd(l[j] + i);
                low[j]  = _mm256_fmadd_pd(factor, x, low[j]);
                high[j] = _mm256_fmadd_pd(factor, y, high[j]);
            }
        }
        for (int j = 0; j < Width; ++j) {
            _mm256_storeu_pd(sum[j].data(), low[j]);
            _mm256_storeu_pd(sum[j].data() + 4, high[j]);
        }
#endif
        for (; i < last.lower_count; ++i) {
            const double* source = row(index[i]);
            for (int j = 0; j < Width; ++j) {
                const double factor = l[j][i];
                for (int v = 0; v < lanes; ++v) { sum[j][v] += factor * source[v]; }
            }
        }
        for (int j = Width - 1; j >= 0; --j) {
            const auto& p = pivots_[first + j];
            const double* column = values_ + p.value_begin;
            for (int c = j + 1; c < Width; ++c) {
                const double* source = row(pivots_[first + c].rows[0]);
                for (int v = 0; v < lanes; ++v) { sum[j][v] += column[c - j - 1] * source[v]; }
            }
            double* target = row(p.rows[0]);
            const double scale = 1.0 / diagonal(p);
            const double d = p.normalized ? (p.d(0, 0) > 0.0 ? 1.0 : -1.0) : 1.0 / p.d(0, 0);
            for (int v = 0; v < lanes; ++v) { target[v] = (d * target[v] - sum[j][v]) * scale; }
        }
    }

    static PivotRoot root_of(const PackedSymmetricPivot& p) {
        const auto root = pivot_root(p.d);
        if (!root) { throw std::runtime_error("Invalid normalized pivot block"); }
        return *root;
    }

    void forward_pair(const PackedSymmetricPivot& p) const {
        double* x = row(p.rows[0]);
        double* y = row(p.rows[1]);
        if (p.normalized) {
            const auto root = root_of(p);
            for (int v = 0; v < lanes; ++v) {
                const auto [a, b] = root.solve(x[v], y[v]);
                x[v] = a;
                y[v] = b;
            }
        }
        const double* l = values_ + p.value_begin;
        for (std::size_t i = 0; i < p.lower_count; ++i) {
            double* target = row(rows_[p.lower_begin + i]);
            for (int v = 0; v < lanes; ++v) { target[v] -= l[2 * i] * x[v] + l[2 * i + 1] * y[v]; }
        }
    }

    void backward_pair(const PackedSymmetricPivot& p) const {
        double* x = row(p.rows[0]);
        double* y = row(p.rows[1]);
        Lanes a{};
        Lanes b{};
        const double* l = values_ + p.value_begin;
        for (std::size_t i = 0; i < p.lower_count; ++i) {
            const double* source = row(rows_[p.lower_begin + i]);
            for (int v = 0; v < lanes; ++v) {
                a[v] += l[2 * i] * source[v];
                b[v] += l[2 * i + 1] * source[v];
            }
        }
        if (p.normalized) {
            const auto root = root_of(p);
            for (int v = 0; v < lanes; ++v) {
                const auto [s, t] = root.solve_transposed(root.signs[0] * x[v] - a[v], root.signs[1] * y[v] - b[v]);
                x[v] = s;
                y[v] = t;
            }
        } else {
            const auto inverse = p.d.inverse();
            for (int v = 0; v < lanes; ++v) {
                const auto [s, t] = inverse.solve(x[v], y[v]);
                x[v] = s - a[v];
                y[v] = t - b[v];
            }
        }
    }
};
} // namespace

void solve_deflated(const PivotFactor& factor, const std::vector<int>& deflated, double pivot, double* work) {
    const Solver solver(factor, work);
    solver.forward();
    for (int i : deflated) {
        for (int l = 0; l < lanes; ++l) { work[static_cast<std::size_t>(i) * lanes + l] /= pivot; }
    }
    solver.backward();
}

} // namespace mf
