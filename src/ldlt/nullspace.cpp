#include "ldlt/nullspace.h"

#include "kernel/blas3/gemm.h"
#include "kernel/lapack/geqr.h"
#include "kernel/lapack/gesvj.h"
#include "kernel/lapack/householder.h"
#include "kernel/lapack/orthonormalize.h"
#include "kernel/parallel_for.h"
#include "ldlt/solve_deflated.h"
#include "pivot_factor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <new>
#include <random>
#include <stdexcept>
#include <string>

namespace mf {
namespace {
constexpr int extra_vectors   = 10;  // beyond the expected dimension
constexpr int minimum_spare   = 5;   // vectors that must not be null directions
constexpr int max_iterations  = 30;
constexpr int max_undecided   = 500; // preferred columns of the dense SVD
constexpr int lock_iterations = 3;  // to get there

// Pivot of the deflated variables, relative to the rank tolerance. Small, so that
// one iteration already separates the null directions from all others.
constexpr double deflated_pivot = 1e-6;

// Dense block of column vectors
struct Block {
    int n;
    int k = 0;
    memory::UninitializedValues value = {};

    double*       col(int j)       { return value.data() + static_cast<std::size_t>(j) * n; }
    const double* col(int j) const { return value.data() + static_cast<std::size_t>(j) * n; }
    void resize(int columns) {
        k = columns;
        value.resize(static_cast<std::size_t>(n) * k);
    }
};

// Rows that one thread works on at a time
constexpr int row_tile = 4096;

class InverseIteration {
public:
    explicit InverseIteration(const PivotFactor& factor)
        : factor_(factor), n_(factor.matrix->n), tolerance_(factor.rank_tolerance),
          deflated_(factor.deflated_variables()), x_{n_}, ax_{n_} {}

    Nullspace run() {
        Nullspace result;
        result.size = n_;
        append_random(std::min(n_, static_cast<int>(deflated_.size()) + extra_vectors));
        int previous = -1;
        while (x_.k > 0) {
            if (result.iterations == max_iterations) {
                throw std::runtime_error("Inverse iteration for the accurate rank did not converge");
            }
            ++result.iterations;
            step();

            // Large nullspace: finish most columns before the dense SVD
            if (undecided() > max_undecided) { lock(); }
            if (undecided() > max_undecided && result.iterations < lock_iterations) { continue; }
            project();

            // Without spare vectors there may be more null directions
            const int dimension = locked_ + static_cast<int>(zero_.size());
            if (x_.k < n_ && x_.k - dimension < minimum_spare) {
                append_random(std::min(n_ - x_.k, std::max(extra_vectors, x_.k / 2)));
                previous = -1;
                continue;
            }
            if (dimension == previous || clear_gap()) {
                result.dimension = dimension;
                break;
            }
            previous = dimension;
        }
        extract(result);
        return result;
    }

private:
    const PivotFactor& factor_;
    int                n_;
    double             tolerance_;
    std::vector<int>   deflated_;
    Block              x_;  // orthonormal iterates
    Block              ax_; // S A S * x

    // The first columns of x are null directions on their own and do not take
    // part in further iterations. The rest is undecided. Only used for a large
    // nullspace, where it saves most of the work.
    int    locked_          = 0;
    double locked_residual_ = 0.0; // sum of squares
    double locked_value_    = 0.0; // largest residual

    std::vector<double> values_;  // singular values and vectors in the undecided span
    std::vector<double> vectors_;
    std::vector<int>    zero_;    // singular values at most the tolerance

    int undecided() const { return x_.k - locked_; }

    void append_random(int count) {
        const int first = x_.k;
        x_.resize(first + count);
        ax_.resize(first + count);
        kernel::parallel_for(count, factor_.threads, [&](int c) {
            std::mt19937_64 random(first + c + 1);
            double* column = x_.col(first + c);
            for (int i = 0; i < n_; ++i) { column[i] = static_cast<double>(random() >> 11) * 0x1.0p-52 - 1.0; }
        });
    }

    // One inverse iteration for the undecided columns
    void step() {
        solve();
        if (locked_ > 0) { remove_locked(); }
        // Remove the locked directions again from the orthonormal columns. The
        // inverse amplifies them so much that once is not enough.
        kernel::orthonormalize(n_, undecided(), x_.col(locked_), factor_.threads);
        if (locked_ > 0) {
            remove_locked();
            kernel::orthonormalize(n_, undecided(), x_.col(locked_), factor_.threads);
        }
        multiply();
    }

    int groups() const { return (undecided() + solve_lanes - 1) / solve_lanes; }

    // Column l of a group of undecided columns. The last group may be smaller.
    int column(int group, int l) const {
        const int j = locked_ + group * solve_lanes + l;
        return j < x_.k ? j : -1;
    }

    // Apply the inverse to groups of columns, with their entries side by side
    void solve() {
        kernel::parallel_for(groups(), factor_.threads, [&](int group) {
            memory::UninitializedValues work(static_cast<std::size_t>(n_) * solve_lanes);
            for (int i = 0; i < n_; i += row_tile) {
                const int end = std::min(n_, i + row_tile);
                for (int l = 0; l < solve_lanes; ++l) {
                    const int j = column(group, l);
                    for (int r = i; r < end; ++r) {
                        work[static_cast<std::size_t>(r) * solve_lanes + l] = j < 0 ? 0.0 : x_.col(j)[r];
                    }
                }
            }
            solve_deflated(factor_, deflated_, deflated_pivot * tolerance_, work.data());
            for (int i = 0; i < n_; i += row_tile) {
                const int end = std::min(n_, i + row_tile);
                for (int l = 0; l < solve_lanes; ++l) {
                    const int j = column(group, l);
                    if (j < 0) { break; }
                    for (int r = i; r < end; ++r) { x_.col(j)[r] = work[static_cast<std::size_t>(r) * solve_lanes + l]; }
                }
            }
        });
    }

    // ax = S A S x. The matrix is symmetric, so its columns are also its rows
    // and the threads can share the rows.
    void multiply() {
        const auto& a = *factor_.matrix;
        const int tiles = (n_ + row_tile - 1) / row_tile;
        memory::UninitializedValues scaled(static_cast<std::size_t>(n_) * solve_lanes);
        for (int group = 0; group < groups(); ++group) {
            kernel::parallel_for(tiles, factor_.threads, [&](int tile) {
                const int end = std::min(n_, (tile + 1) * row_tile);
                for (int l = 0; l < solve_lanes; ++l) {
                    const int j = column(group, l);
                    for (int r = tile * row_tile; r < end; ++r) {
                        scaled[static_cast<std::size_t>(r) * solve_lanes + l] =
                            j < 0 ? 0.0 : factor_.column_scale[r] * x_.col(j)[r];
                    }
                }
            });
            kernel::parallel_for(tiles, factor_.threads, [&](int tile) {
                const int end = std::min(n_, (tile + 1) * row_tile);
                for (int r = tile * row_tile; r < end; ++r) {
                    double sum[solve_lanes] = {};
                    for (std::size_t p = a.ptr[r]; p < a.ptr[r + 1]; ++p) {
                        const double* source = scaled.data() + static_cast<std::size_t>(a.row[p]) * solve_lanes;
                        for (int l = 0; l < solve_lanes; ++l) { sum[l] += a.value[p] * source[l]; }
                    }
                    for (int l = 0; l < solve_lanes; ++l) {
                        const int j = column(group, l);
                        if (j >= 0) { ax_.col(j)[r] = factor_.row_scale[r] * sum[l]; }
                    }
                }
            });
        }
    }

    // Whether a further iteration is unnecessary: the next singular values are too
    // far away from the tolerance to fall below it. A direction counted as zero
    // is certain anyway, but should be accurate enough to show the gap.
    //
    // After one iteration from random vectors, a singular value s appears as about
    // s * sqrt(n / spare vectors), so the distance has to grow with the size. With
    // ten spare vectors this leaves a factor of 30 or more for unlucky ones.
    bool clear_gap() const {
        const double distance = std::max(1e3, 10.0 * std::sqrt(static_cast<double>(n_)));
        return locked_value_ <= 0.1 * tolerance_ &&
               std::none_of(values_.begin(), values_.end(), [&](double value) {
                   return value > 0.1 * tolerance_ && value < distance * tolerance_;
               });
    }

    // Subtract the projection on the locked columns, twice for accuracy
    void remove_locked() {
        kernel::parallel_for(undecided(), factor_.threads, [&](int c) {
            double* y = x_.col(locked_ + c);
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j < locked_; ++j) {
                    const double* q = x_.col(j);
                    kernel::qr_axpy(n_, -kernel::qr_dot(n_, q, y), q, y);
                }
            }
        });
    }

    // Move columns with a tiny residual to the locked ones. All of them together
    // stay below a tenth of the tolerance, so they cannot change the count.
    void lock() {
        for (int j = locked_; j < x_.k; ++j) {
            const double square = kernel::qr_dot(n_, ax_.col(j), ax_.col(j));
            if (locked_residual_ + square > 0.01 * tolerance_ * tolerance_) { continue; }
            locked_residual_ += square;
            locked_value_ = std::max(locked_value_, std::sqrt(square));
            if (j != locked_) {
                std::swap_ranges(x_.col(j), x_.col(j) + n_, x_.col(locked_));
                std::swap_ranges(ax_.col(j), ax_.col(j) + n_, ax_.col(locked_));
            }
            ++locked_;
        }
    }

    // Singular values of S A S on the span of the undecided columns, computed
    // from the small triangular factor of ax. They are
    // never smaller than those of the whole matrix, so no direction is counted
    // that is not there. Eigenvalues of the projected matrix do not have this
    // property: a positive and a negative one can cancel to zero.
    void project() {
        const int size = undecided();
        std::vector<double> r(static_cast<std::size_t>(size) * size);
        values_.resize(size);
        vectors_.resize(r.size());
        kernel::geqr(n_, size, ax_.col(locked_), r.data(), factor_.threads);
        kernel::gesvj(size, size, r.data(), values_.data(), vectors_.data());
        zero_.clear();
        for (int j = 0; j < size; ++j) {
            if (values_[j] <= tolerance_) { zero_.push_back(j); }
        }
    }

    // Undo the scaling: S x is a null vector of A if x is one of S A S
    void extract(Nullspace& result) const {
        result.largest_zero = locked_value_;
        for (double magnitude : values_) {
            if (magnitude <= tolerance_) {
                result.largest_zero = std::max(result.largest_zero, magnitude);
            } else if (result.smallest_nonzero == 0.0 || magnitude < result.smallest_nonzero) {
                result.smallest_nonzero = magnitude;
            }
        }
        const int size = undecided();
        const int found = static_cast<int>(zero_.size());
        std::vector<double> weights(static_cast<std::size_t>(size) * found);
        for (int j = 0; j < found; ++j) {
            std::copy_n(vectors_.data() + static_cast<std::size_t>(zero_[j]) * size, size,
                        weights.data() + static_cast<std::size_t>(j) * size);
        }
        result.basis.resize(static_cast<std::size_t>(n_) * result.dimension);
        kernel::parallel_for((n_ + row_tile - 1) / row_tile, factor_.threads, [&](int tile) {
            const int first = tile * row_tile;
            const int rows  = std::min(row_tile, n_ - first);
            for (int j = 0; j < locked_; ++j) {
                std::copy_n(x_.col(j) + first, rows, result.basis.data() + static_cast<std::size_t>(j) * n_ + first);
            }
            if (found > 0) {
                kernel::gemm(rows, found, size, x_.col(locked_) + first, n_, weights.data(), size,
                             result.basis.data() + static_cast<std::size_t>(locked_) * n_ + first, n_);
            }
            for (int j = 0; j < result.dimension; ++j) {
                double* out = result.basis.data() + static_cast<std::size_t>(j) * n_;
                for (int i = first; i < first + rows; ++i) { out[i] *= factor_.column_scale[i]; }
            }
        });
        kernel::orthonormalize(n_, result.dimension, result.basis.data(), factor_.threads);
    }
};
} // namespace

Nullspace find_nullspace(const PivotFactor& factor) {
    if (!factor.ready || factor.kind != PivotFactor::Kind::Symmetric) {
        throw std::runtime_error("The accurate rank needs an LDLT factor");
    }
    try {
        const auto begin = std::chrono::steady_clock::now();
        auto result = InverseIteration(factor).run();
        result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        return result;
    } catch (const std::bad_alloc&) {
        throw std::runtime_error("Not enough memory for the accurate rank: the first estimate has " +
                                 std::to_string(factor.matrix->n - factor.rank) + " null directions of length " +
                                 std::to_string(factor.matrix->n));
    }
}

} // namespace mf
